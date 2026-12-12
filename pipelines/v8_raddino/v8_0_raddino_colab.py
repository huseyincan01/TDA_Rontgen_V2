"""V8.0 — RAD-DINO (ViT-B/14) + Dinamik (w, h) Kutu Colab G4 Eğitim & OOF Aday Üretim Betiği.

Tamamen bağımsızdır (lokal .mha dosyalarına veya pipelines/v6_two_stage/ modüllerine ihtiyaç duymaz).
Kör Kasa: Yalnızca `v8_colab_dev_518.npz` (`0-JSRT 3.246 train + 693 val`) üzerinde çalışır.

Özellikler:
  * Google Colab G4 (Blackwell 96 GB) için `bf16` (desteklenmezse `fp16 + GradScaler`) otomatik seçimi.
  * `self.backbone.use_kernels = False` + `interpolate_pos_encoding=True`.
  * `Y[iy, ix] = 1.0` tam Gauss tepe garantisi.
  * Kaldığı yerden otomatik devam (`raddino_fold{f}.pt` varsa yeniden eğitmez; `--retrain` ile zorlanır).
  * Her fold bitiminde Drive'a checkpoint (`raddino_fold{f}.pt`) ve OOF+Val aday/harita dosyası
    (`cands_fold{f}.npz`) kaydeder; tüm seçili foldlar bitince çoklu-fold piksel ortalamalı
    `val693` ensemble skorunu ve kompakt `v8_oof_val_cands.npz` (~5 MB) çıktısını üretir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from transformers import AutoImageProcessor, AutoModel  # noqa: E402

MODEL_ID = "microsoft/rad-dino"
IMG_SIZE = 518
HMP = 256
SEED = 42
WIN, NMS_PX, TOPK = 3, 8, 50
BOX_HALF_FIXED = 28.0
SCALES_TTA = (0.9, 1.0, 1.1)
FROC_THRESHOLDS = (0.125, 0.25, 0.5)

V7_VAL693_REF = {
    "fold0_resnet50": {"rank_metric": 0.9001, "note": "Single-fold reference"},
    "ens5_resnet50": {"rank_metric": 0.9137, "auc": 0.9730, "s25": 0.7356},
}


# --------------------------------------------------------------------------- #
# Çekirdek Kayıp / IoU / Resmî NODE21 Dikdörtgen Metrikleri (Bağımsız)
# --------------------------------------------------------------------------- #
def center_focal_loss(pred_heat: torch.Tensor, gt_heat: torch.Tensor,
                      alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    pred = torch.sigmoid(pred_heat)
    pos = gt_heat.eq(1.0)
    neg = gt_heat.lt(1.0)
    pos_loss = -((1.0 - pred) ** alpha) * torch.log(pred.clamp_min(1e-6)) * pos.float()
    neg_loss = -((1.0 - gt_heat) ** beta) * (pred ** alpha) * torch.log((1.0 - pred).clamp_min(1e-6)) * neg.float()
    n = pos.sum().clamp_min(1)
    return (pos_loss.sum() + neg_loss.sum()) / n


def iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


def official_metric_boxes(pids: list[str], boxes_map: dict, gt_boxes_map: dict) -> dict:
    flat = []
    n_lesions = 0
    for p in pids:
        n_lesions += len(gt_boxes_map[p])
        for x1, y1, x2, y2, s in boxes_map[p]:
            flat.append((s, p, (x1, y1, x2, y2)))

    flat.sort(key=lambda t: -t[0])
    matched = {p: set() for p in pids}
    fps, n_tp = 0, 0
    pts, img_score = [], {}
    n_images = len(pids)

    for s, pid, box in flat:
        img_score[pid] = max(img_score.get(pid, 0.0), s)
        best, hit = 0.0, None
        for gi, gb in enumerate(gt_boxes_map[pid]):
            v = iou(box, gb)
            if v > best:
                best, hit = v, gi
        if hit is not None and best > 0.2:
            if hit in matched[pid]:
                continue
            matched[pid].add(hit)
            n_tp += 1
        else:
            fps += 1
        pts.append((fps / max(1, n_images), n_tp / max(1, n_lesions)))

    sens = {}
    for t in FROC_THRESHOLDS:
        cand = [sn for fp, sn in pts if fp <= t + 1e-9]
        sens[f"{t:g}"] = round(max(cand) if cand else 0.0, 4)

    y = np.array([1.0 if len(gt_boxes_map[p]) > 0 else 0.0 for p in pids], dtype=float)
    sc = np.array([img_score.get(p, 0.0) for p in pids], dtype=float)
    order = np.argsort(-sc)
    yy = y[order]
    P, N = float(yy.sum()), float(len(yy) - yy.sum())
    auc = 0.0
    if P > 0 and N > 0:
        tpr = np.concatenate([[0.0], np.cumsum(yy) / P])
        fpr = np.concatenate([[0.0], np.cumsum(1.0 - yy) / N])
        auc = round(float(np.trapezoid(tpr, fpr)), 4)

    s25 = sens["0.25"]
    return {"auc": auc, "s25": s25, "sens": sens, "rank_metric": round(0.75 * auc + 0.25 * s25, 4)}


def eval_preds(pids: list[str], preds: dict, gt_boxes_map: dict) -> dict:
    res = {}
    for mode in ("dynamic_wh", "fixed_56"):
        boxes_map = {}
        for p in pids:
            cs = preds[p]
            if mode == "dynamic_wh":
                boxes_map[p] = [(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, s)
                                for cx, cy, s, bw, bh in cs]
            else:
                boxes_map[p] = [(cx - BOX_HALF_FIXED, cy - BOX_HALF_FIXED,
                                 cx + BOX_HALF_FIXED, cy + BOX_HALF_FIXED, s)
                                for cx, cy, s, _bw, _bh in cs]
        m = official_metric_boxes(pids, boxes_map, gt_boxes_map)
        tot_les, hit20, hit50 = 0, 0, 0
        for p in pids:
            bs = boxes_map[p]
            for gb in gt_boxes_map[p]:
                tot_les += 1
                if any(iou(b[:4], gb) >= 0.20 for b in bs[:20]):
                    hit20 += 1
                if any(iou(b[:4], gb) >= 0.20 for b in bs[:50]):
                    hit50 += 1
        m["recall_k20_iou20"] = round(hit20 / max(1, tot_les), 4)
        m["recall_k50_iou20"] = round(hit50 / max(1, tot_les), 4)
        res[mode] = m
    return res


# --------------------------------------------------------------------------- #
# Model: RAD-DINO + Çok-Katmanlı DPT-Tarzı Boyun + CenterNet + Dinamik (w, h)
# --------------------------------------------------------------------------- #
class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, groups: int = 16):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RadDinoCenterNet(nn.Module):
    def __init__(self, model_id: str = MODEL_ID, unfreeze_last_n: int = 4, local_only: bool = False):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_id, local_files_only=local_only)
        self.backbone.use_kernels = False
        self.unfreeze_last_n = unfreeze_last_n
        cfg = self.backbone.config
        self.dim = int(cfg.hidden_size)
        self.patch_size = int(cfg.patch_size)
        self.n_prefix = 1 + int(getattr(cfg, "num_register_tokens", 0))
        self.tap_layers = (3, 6, 9, 12)

        self.proj = nn.ModuleList([ConvGNAct(self.dim, 128, k=1) for _ in self.tap_layers])
        self.fuse = ConvGNAct(128 * len(self.tap_layers), 256, k=3)

        self.up1 = ConvGNAct(256, 256, k=3)
        self.up2 = ConvGNAct(256, 128, k=3)
        self.up3 = ConvGNAct(128, 64, k=3)

        self.heat_head = nn.Sequential(ConvGNAct(64, 64, k=3), nn.Conv2d(64, 1, kernel_size=1))
        nn.init.constant_(self.heat_head[-1].bias, -2.19)

        self.wh_head = nn.Sequential(ConvGNAct(64, 64, k=3), nn.Conv2d(64, 2, kernel_size=1))
        nn.init.constant_(self.wh_head[-1].bias, 14.0)

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_top(self) -> None:
        self.freeze_backbone()
        for blk in self.backbone.encoder.layer[-self.unfreeze_last_n:]:
            for p in blk.parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "layernorm"):
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True

    def param_groups(self, lr_backbone: float, lr_head: float) -> list[dict]:
        bb_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for n, p in self.named_parameters()
                       if not n.startswith("backbone.") and p.requires_grad]
        groups = [{"params": head_params, "lr": lr_head, "weight_decay": 1e-4}]
        if bb_params and lr_backbone > 0:
            groups.append({"params": bb_params, "lr": lr_backbone, "weight_decay": 0.05})
        return groups

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _C, H, W = x.shape
        out = self.backbone(
            pixel_values=x,
            output_hidden_states=True,
            interpolate_pos_encoding=True,
        )
        hs = out.hidden_states
        gh, gw = H // self.patch_size, W // self.patch_size
        feats = []
        for idx, proj in zip(self.tap_layers, self.proj):
            tok = hs[idx][:, self.n_prefix:, :]
            fmap = tok.transpose(1, 2).reshape(B, self.dim, gh, gw)
            feats.append(proj(fmap))
        f = self.fuse(torch.cat(feats, dim=1))
        f = self.up1(F.interpolate(f, size=(64, 64), mode="bilinear", align_corners=False))
        f = self.up2(F.interpolate(f, size=(128, 128), mode="bilinear", align_corners=False))
        f = self.up3(F.interpolate(f, size=(HMP, HMP), mode="bilinear", align_corners=False))
        heat = self.heat_head(f)
        wh = F.softplus(self.wh_head(f)) + 2.0
        return heat, wh


# --------------------------------------------------------------------------- #
# Girdi / Augmentasyon / Hedefler
# --------------------------------------------------------------------------- #
def aug_518(img_u8: np.ndarray, boxes_norm: list[tuple], rng: np.random.RandomState):
    gamma = float(rng.uniform(0.8, 1.25))
    scale = float(rng.uniform(0.8, 1.2))
    flip = bool(rng.rand() < 0.5)

    a = np.asarray(img_u8, dtype=np.float32)
    if gamma != 1.0:
        a = np.clip((a / 255.0) ** gamma * 255.0, 0, 255)

    if abs(scale - 1.0) > 1e-3:
        s = int(round(IMG_SIZE * scale))
        arr = np.asarray(Image.fromarray(a.astype(np.uint8)).resize((s, s), Image.Resampling.BILINEAR),
                         dtype=np.float32)
        out = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        if s >= IMG_SIZE:
            o = (s - IMG_SIZE) // 2
            out = arr[o:o + IMG_SIZE, o:o + IMG_SIZE]
        else:
            o = (IMG_SIZE - s) // 2
            out[o:o + s, o:o + s] = arr
        a = out

    new_boxes = []
    for cx, cy, w, h in boxes_norm:
        nx = (cx - 0.5) * scale + 0.5
        ny = (cy - 0.5) * scale + 0.5
        nw = w * scale
        nh = h * scale
        if 0.01 < nx < 0.99 and 0.01 < ny < 0.99:
            new_boxes.append((nx, ny, nw, nh))

    if flip:
        a = np.ascontiguousarray(a[:, ::-1])
        new_boxes = [(1.0 - cx, cy, w, h) for cx, cy, w, h in new_boxes]

    return np.clip(a, 0, 255).astype(np.uint8), new_boxes


def to_tensor_raddino(img_u8: np.ndarray, mean: float, std: float) -> torch.Tensor:
    a = (np.asarray(img_u8, dtype=np.float32) / 255.0 - mean) / std
    return torch.from_numpy(a).unsqueeze(0).repeat(3, 1, 1)


def build_targets_256(boxes_norm: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Y = np.zeros((HMP, HMP), dtype=np.float32)
    WH = np.zeros((2, HMP, HMP), dtype=np.float32)
    M = np.zeros((HMP, HMP), dtype=np.float32)
    if not boxes_norm:
        return Y, WH, M

    yy, xx = np.ogrid[:HMP, :HMP]
    for cx, cy, w, h in boxes_norm:
        ix = int(np.clip(round(cx * HMP), 0, HMP - 1))
        iy = int(np.clip(round(cy * HMP), 0, HMP - 1))
        gw = float(np.clip(w * HMP, 4.0, 64.0))
        gh = float(np.clip(h * HMP, 4.0, 64.0))
        sig = max(2.0, min(gw, gh) / 4.0)
        g = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2.0 * sig * sig))
        Y = np.maximum(Y, g.astype(np.float32))
        Y[iy, ix] = 1.0
        y0, y1 = max(0, iy - 1), min(HMP, iy + 2)
        x0, x1 = max(0, ix - 1), min(HMP, ix + 2)
        WH[0, y0:y1, x0:x1] = gw
        WH[1, y0:y1, x0:x1] = gh
        M[y0:y1, x0:x1] = 1.0
    return Y, WH, M


def make_batch(indices: list[int], imgs: np.ndarray, boxes_norm_list: list,
               rng: np.random.RandomState, mean: float, std: float, device: torch.device):
    xs, ys, whs, ms = [], [], [], []
    for idx in indices:
        img, b = aug_518(imgs[idx], boxes_norm_list[idx], rng)
        Y, WH, M = build_targets_256(b)
        xs.append(to_tensor_raddino(img, mean, std))
        ys.append(torch.from_numpy(Y))
        whs.append(torch.from_numpy(WH))
        ms.append(torch.from_numpy(M))
    return (
        torch.stack(xs).to(device, non_blocking=True),
        torch.stack(ys).unsqueeze(1).to(device, non_blocking=True),
        torch.stack(whs).to(device, non_blocking=True),
        torch.stack(ms).unsqueeze(1).to(device, non_blocking=True),
    )


def compute_loss(heat: torch.Tensor, wh: torch.Tensor,
                 Y: torch.Tensor, WH: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    l_heat = center_focal_loss(heat, Y)
    pos_cnt = M.sum().clamp_min(1.0)
    l_wh = (F.smooth_l1_loss(wh, WH, reduction="none") * M).sum() / (2.0 * pos_cnt)
    return l_heat + 0.1 * l_wh


# --------------------------------------------------------------------------- #
# Çıkarım (Multi-Scale + Flip TTA) ve Tepe Seçimi
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_raddino_tta(model: RadDinoCenterNet, c518: np.ndarray, mean: float, std: float,
                        device: torch.device, amp_dtype: torch.dtype,
                        scales=SCALES_TTA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    heat_sum = np.zeros((HMP, HMP), dtype=np.float32)
    w_sum = np.zeros((HMP, HMP), dtype=np.float32)
    h_sum = np.zeros((HMP, HMP), dtype=np.float32)
    n = 0
    for s in scales:
        sz = max(280, int(round(IMG_SIZE * s / 14.0)) * 14)
        img = c518 if sz == IMG_SIZE else np.asarray(
            Image.fromarray(c518).resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8
        )
        for flip in (False, True):
            arr = np.ascontiguousarray(img[:, ::-1]) if flip else img
            x = to_tensor_raddino(arr, mean, std).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                hp, wh = model(x)
            hh = torch.sigmoid(hp)[0, 0].float().cpu().numpy()
            ww = wh[0, 0].float().cpu().numpy()
            he = wh[0, 1].float().cpu().numpy()
            if flip:
                hh, ww, he = hh[:, ::-1], ww[:, ::-1], he[:, ::-1]
            heat_sum += hh
            w_sum += ww
            h_sum += he
            n += 1
    return heat_sum / n, (w_sum / n) * 4.0, (h_sum / n) * 4.0


def pick_peaks_wh(heat: np.ndarray, w1024: np.ndarray, h1024: np.ndarray,
                  window: int = WIN, thr: float = 0.01, top: int = 400):
    maxf = ndi.maximum_filter(heat, size=window)
    ys, xs = np.where((heat >= maxf) & (heat > thr))
    if len(ys) == 0:
        return []
    sc = heat[ys, xs]
    order = np.argsort(-sc)[:top]
    out = []
    for k in order:
        y, x = int(ys[k]), int(xs[k])
        cx, cy = float(x * 4 + 2), float(y * 4 + 2)
        bw = float(np.clip(w1024[y, x], 24.0, 160.0))
        bh = float(np.clip(h1024[y, x], 24.0, 160.0))
        out.append((cx, cy, float(sc[k]), bw, bh))
    return out


def dist_nms_wh(cands: list[tuple], dd: float = NMS_PX, top: int = TOPK) -> list[tuple]:
    grid, out = {}, []
    for cx, cy, s, bw, bh in cands:
        gx, gy = int(cx // dd), int(cy // dd)
        dup = False
        for dx in (-1, 0, 1):
            if dup:
                break
            for dy in (-1, 0, 1):
                for ox, oy in grid.get((gx + dx, gy + dy), ()):
                    if (cx - ox) ** 2 + (cy - oy) ** 2 < dd * dd:
                        dup = True
                        break
                if dup:
                    break
        if not dup:
            grid.setdefault((gx, gy), []).append((cx, cy))
            out.append((cx, cy, s, bw, bh))
            if len(out) >= top:
                break
    return out


@torch.no_grad()
def infer_split(model, indices: list[int], pids_arr: np.ndarray, imgs: np.ndarray,
                mean: float, std: float, device: torch.device, amp_dtype: torch.dtype,
                scales=SCALES_TTA, save_maps: bool = False, tag: str = "split"):
    model.eval()
    preds = {}
    maps_h = np.zeros((len(indices), HMP, HMP), dtype=np.float16) if save_maps else None
    maps_w = np.zeros((len(indices), HMP, HMP), dtype=np.float16) if save_maps else None
    maps_he = np.zeros((len(indices), HMP, HMP), dtype=np.float16) if save_maps else None

    t0 = time.perf_counter()
    for j, idx in enumerate(indices):
        pid = str(pids_arr[idx])
        h, w1024, h1024 = predict_raddino_tta(model, imgs[idx], mean, std, device, amp_dtype, scales=scales)
        preds[pid] = dist_nms_wh(pick_peaks_wh(h, w1024, h1024))
        if save_maps:
            maps_h[j] = h.astype(np.float16)
            maps_w[j] = w1024.astype(np.float16)
            maps_he[j] = h1024.astype(np.float16)
        if (j + 1) % 200 == 0:
            print(f"    Infer {tag} {j + 1}/{len(indices)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(indices))
    return preds, (maps_h, maps_w, maps_he), round(ms, 1)


def pack_cands(pids: list[str], preds: dict):
    off = np.zeros(len(pids) + 1, dtype=np.int32)
    rows = []
    for i, p in enumerate(pids):
        cs = preds[p]
        rows.extend(cs)
        off[i + 1] = len(rows)
    arr = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)
    return off, arr


def unpack_cands(pids: list[str], off: np.ndarray, arr: np.ndarray) -> dict:
    out = {}
    for i, p in enumerate(pids):
        lo, hi = int(off[i]), int(off[i + 1])
        out[p] = [tuple(map(float, arr[j])) for j in range(lo, hi)]
    return out


# --------------------------------------------------------------------------- #
# Ana Akış
# --------------------------------------------------------------------------- #
def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="v8_colab_dev_518.npz yolu")
    ap.add_argument("--out-dir", required=True, help="Checkpoint ve çıktı klasörü (Drive veya lokal)")
    ap.add_argument("--folds", default="0", help="Örn: '0' veya '0,1,2,3,4'")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-head-ft", type=float, default=5e-4)
    ap.add_argument("--lr-bb", type=float, default=3e-5)
    ap.add_argument("--unfreeze-n", type=int, default=4)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_req = [int(x.strip()) for x in args.folds.split(",") if x.strip() != ""]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = (device.type == "cuda") and (not use_bf16)

    print("=== V8.0 RAD-DINO Colab G4 Eğitim & OOF Aday Üretimi ===", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | AMP: {amp_dtype} | Batch={args.batch}×{args.accum}", flush=True)
    else:
        print("Cihaz: CPU", flush=True)

    d = np.load(args.npz, allow_pickle=False)
    pids_arr = d["pids"]
    is_val = d["is_val"]
    is_pos = d["is_pos"]
    fold_arr = d["fold"]
    imgs = d["imgs"]
    box_off = d["box_off"]
    boxes_raw = d["boxes"]

    boxes_norm_list = []
    gt_boxes_map = {}
    for i in range(len(pids_arr)):
        p = str(pids_arr[i])
        lo, hi = int(box_off[i]), int(box_off[i + 1])
        b_norm, b_xyxy = [], []
        for j in range(lo, hi):
            x, y, w, h = map(float, boxes_raw[j])
            b_norm.append(((x + w / 2.0) / 1024.0, (y + h / 2.0) / 1024.0, w / 1024.0, h / 1024.0))
            b_xyxy.append((x, y, x + w, y + h))
        boxes_norm_list.append(b_norm)
        gt_boxes_map[p] = b_xyxy

    val_idx = [int(i) for i in np.where(is_val)[0]]
    if args.smoke:
        val_pos = [i for i in val_idx if is_pos[i]][:10]
        val_neg = [i for i in val_idx if not is_pos[i]][:10]
        val_idx = val_pos + val_neg
        args.epochs = 2
        args.warm = 1
    val_pids = [str(pids_arr[i]) for i in val_idx]

    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    proc = AutoImageProcessor.from_pretrained(MODEL_ID, local_files_only=local_only)
    mean = float(proc.image_mean[0]) if isinstance(proc.image_mean, (list, tuple)) else float(proc.image_mean)
    std = float(proc.image_std[0]) if isinstance(proc.image_std, (list, tuple)) else float(proc.image_std)
    print(f"Veri yüklendi: {len(pids_arr)} hasta | val={len(val_idx)} | norm=({mean:.4f}, {std:.4f})", flush=True)

    fold_reports = {}
    for f in folds_req:
        ckpt_path = out_dir / f"raddino_fold{f}.pt"
        cands_path = out_dir / f"cands_fold{f}.npz"
        oof_idx = [int(i) for i in np.where((~is_val) & (fold_arr == f))[0]]
        tr_pos_idx = [int(i) for i in np.where((~is_val) & (fold_arr != f) & is_pos)[0]]
        tr_neg_idx = [int(i) for i in np.where((~is_val) & (fold_arr != f) & (~is_pos))[0]]

        if args.smoke:
            oof_idx = ([i for i in oof_idx if is_pos[i]][:10] +
                       [i for i in oof_idx if not is_pos[i]][:10])
            tr_pos_idx = tr_pos_idx[:16]
            tr_neg_idx = tr_neg_idx[:16]
        oof_pids = [str(pids_arr[i]) for i in oof_idx]

        if cands_path.exists() and ckpt_path.exists() and not args.retrain and not args.smoke:
            print(f"\n[Fold {f}] Checkpoint + adaylar zaten mevcut → atlanıyor ({cands_path.name})", flush=True)
            cf = np.load(cands_path, allow_pickle=False)
            val_preds = unpack_cands(val_pids, cf["val_off"], cf["val_cands"])
            oof_preds = unpack_cands(oof_pids, cf["oof_off"], cf["oof_cands"])
            fold_reports[f"fold{f}"] = {
                "skipped_existing": True,
                "val693_6tta": eval_preds(val_pids, val_preds, gt_boxes_map),
                "oof_6tta": eval_preds(oof_pids, oof_preds, gt_boxes_map),
            }
            continue

        torch.manual_seed(SEED + f * 100)
        np.random.seed(SEED + f * 100)
        model = RadDinoCenterNet(MODEL_ID, unfreeze_last_n=args.unfreeze_n, local_only=local_only).to(device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        if ckpt_path.exists() and not args.retrain and not args.smoke:
            print(f"\n[Fold {f}] Checkpoint mevcut, yalnız 6-TTA çıkarım yapılıyor...", flush=True)
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            history = []
        else:
            print(f"\n[Fold {f}] Eğitim başlıyor: {len(tr_pos_idx)} pos + dinamik 1:1 ({len(tr_neg_idx)} neg) | "
                  f"OOF={len(oof_idx)}", flush=True)
            opt = None
            sched = None
            best_rank = -1.0
            history = []
            t_fold = time.time()

            for ep in range(1, args.epochs + 1):
                if ep == 1:
                    model.freeze_backbone()
                    opt = torch.optim.AdamW(model.param_groups(0.0, args.lr_head))
                elif ep == args.warm + 1:
                    model.unfreeze_top()
                    opt = torch.optim.AdamW(model.param_groups(args.lr_bb, args.lr_head_ft))
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                        opt, T_max=max(1, args.epochs - args.warm), eta_min=1e-6
                    )

                model.train()
                if ep <= args.warm:
                    model.backbone.eval()

                rng = np.random.RandomState(SEED + f * 1000 + ep)
                neg_pick = list(rng.choice(tr_neg_idx, size=min(len(tr_pos_idx), len(tr_neg_idx)), replace=False))
                items = tr_pos_idx + neg_pick
                rng.shuffle(items)

                opt.zero_grad(set_to_none=True)
                tot_loss, nb, t0 = 0.0, 0, time.time()
                for step, s in enumerate(range(0, len(items), args.batch), 1):
                    sel = items[s:s + args.batch]
                    if len(sel) < 2:
                        continue
                    x, Y, WH, M = make_batch(sel, imgs, boxes_norm_list, rng, mean, std, device)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        hp, wh = model(x)
                        loss = compute_loss(hp, wh, Y, WH, M) / args.accum
                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if step % args.accum == 0 or (s + args.batch) >= len(items):
                        if use_scaler:
                            scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], 5.0
                        )
                        if use_scaler:
                            scaler.step(opt)
                            scaler.update()
                        else:
                            opt.step()
                        opt.zero_grad(set_to_none=True)
                    tot_loss += float(loss.item()) * args.accum
                    nb += 1

                if ep > args.warm and sched is not None:
                    sched.step()

                avg_loss = tot_loss / max(1, nb)
                vram = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
                rec = {"epoch": ep, "loss": round(avg_loss, 4), "sec": round(time.time() - t0, 1),
                       "vram_gb": round(vram, 2)}

                if args.smoke or ep == args.warm or (ep > args.warm and (ep % 2 == 0 or ep == args.epochs)):
                    vp, _, _ = infer_split(model, val_idx, pids_arr, imgs, mean, std, device,
                                           amp_dtype, scales=(1.0,), save_maps=False, tag=f"f{f}_ep{ep}")
                    vm = eval_preds(val_pids, vp, gt_boxes_map)
                    rk = max(vm["dynamic_wh"]["rank_metric"], vm["fixed_56"]["rank_metric"])
                    rec["val_fast"] = vm
                    print(f"    F{f} ep {ep:2d}/{args.epochs} | loss {avg_loss:.4f} | {rec['sec']:4.0f}s | "
                          f"VRAM {vram:.2f}GB | val(1x) dyn={vm['dynamic_wh']['rank_metric']:.4f} "
                          f"(AUC={vm['dynamic_wh']['auc']:.4f}, S25={vm['dynamic_wh']['s25']:.4f}) | "
                          f"fix56={vm['fixed_56']['rank_metric']:.4f}", flush=True)
                    if rk > best_rank:
                        best_rank = rk
                        torch.save(model.state_dict(), ckpt_path)
                else:
                    print(f"    F{f} ep {ep:2d}/{args.epochs} | loss {avg_loss:.4f} | {rec['sec']:4.0f}s | VRAM {vram:.2f}GB",
                          flush=True)
                history.append(rec)
            print(f"  [Fold {f}] Eğitim bitti ({(time.time() - t_fold)/60:.1f} dk) → {ckpt_path.name}", flush=True)
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

        # 6-TTA çıkarım (OOF + Val693 haritalarıyla)
        oof_preds, _, oof_ms = infer_split(model, oof_idx, pids_arr, imgs, mean, std, device,
                                           amp_dtype, scales=SCALES_TTA, save_maps=False, tag=f"oof_f{f}")
        val_preds, (vh, vw, vhe), val_ms = infer_split(model, val_idx, pids_arr, imgs, mean, std, device,
                                                       amp_dtype, scales=SCALES_TTA, save_maps=True, tag=f"val_f{f}")

        oof_off, oof_c = pack_cands(oof_pids, oof_preds)
        val_off, val_c = pack_cands(val_pids, val_preds)
        np.savez_compressed(
            cands_path,
            oof_pids=np.asarray(oof_pids), oof_off=oof_off, oof_cands=oof_c,
            val_pids=np.asarray(val_pids), val_off=val_off, val_cands=val_c,
            val_heat=vh, val_w=vw, val_h=vhe,
        )
        fold_reports[f"fold{f}"] = {
            "val693_6tta": eval_preds(val_pids, val_preds, gt_boxes_map),
            "oof_6tta": eval_preds(oof_pids, oof_preds, gt_boxes_map),
            "val_ms_per_patient": val_ms,
            "oof_ms_per_patient": oof_ms,
            "history": history,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Mevcut tüm cands_fold*.npz dosyalarını toplayıp OOF + Çoklu-Fold Ensemble üret
    avail_folds = [k for k in range(5) if (out_dir / f"cands_fold{k}.npz").exists()]
    ens_val_metrics = None
    if len(avail_folds) >= 1:
        oof_all_pids, oof_all_off, oof_all_cands = [], [0], []
        h_sum = np.zeros((len(val_idx), HMP, HMP), dtype=np.float32)
        w_sum = np.zeros((len(val_idx), HMP, HMP), dtype=np.float32)
        he_sum = np.zeros((len(val_idx), HMP, HMP), dtype=np.float32)

        for k in avail_folds:
            cf = np.load(out_dir / f"cands_fold{k}.npz", allow_pickle=False)
            h_sum += cf["val_heat"].astype(np.float32)
            w_sum += cf["val_w"].astype(np.float32)
            he_sum += cf["val_h"].astype(np.float32)
            cur = oof_all_off[-1]
            oof_all_pids.extend([str(p) for p in cf["oof_pids"]])
            oof_all_off.extend([int(x) + cur for x in cf["oof_off"][1:]])
            if len(cf["oof_cands"]) > 0:
                oof_all_cands.append(cf["oof_cands"])

        nf = float(len(avail_folds))
        h_ens, w_ens, he_ens = h_sum / nf, w_sum / nf, he_sum / nf
        ens_val_preds = {}
        for j, pid in enumerate(val_pids):
            ens_val_preds[pid] = dist_nms_wh(pick_peaks_wh(h_ens[j], w_ens[j], he_ens[j]))
        ens_val_metrics = eval_preds(val_pids, ens_val_preds, gt_boxes_map)

        val_off_e, val_c_e = pack_cands(val_pids, ens_val_preds)
        oof_c_all = np.vstack(oof_all_cands) if oof_all_cands else np.zeros((0, 5), np.float32)
        pack_path = out_dir / "v8_oof_val_cands.npz"
        np.savez_compressed(
            pack_path,
            avail_folds=np.asarray(avail_folds, dtype=np.int32),
            oof_pids=np.asarray(oof_all_pids),
            oof_off=np.asarray(oof_all_off, dtype=np.int32),
            oof_cands=oof_c_all,
            val_pids=np.asarray(val_pids),
            val_off=val_off_e,
            val_cands=val_c_e,
        )
        print(f"\nKompakt aday paketi kaydedildi ({pack_path.stat().st_size / 1e6:.2f} MB): {pack_path}", flush=True)

    rep = {
        "experiment": "V8.0_raddino_colab",
        "blind_vault_status": {"test734_touched": False, "jsrt242_touched": False},
        "v7_val693_reference": V7_VAL693_REF,
        "avail_folds": avail_folds,
        "val693_ensemble": ens_val_metrics,
        "folds": fold_reports,
        "total_minutes": round((time.time() - t_all) / 60.0, 2),
    }
    rep_path = out_dir / "v8_0_raddino_colab_report.json"
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("\n================ ÖZET (Yalnız val693 — KÖR KASA) ================", flush=True)
    if ens_val_metrics:
        d_m = ens_val_metrics["dynamic_wh"]
        f_m = ens_val_metrics["fixed_56"]
        print(f"RAD-DINO ({len(avail_folds)}-Fold Ens) dynamic_wh: rank={d_m['rank_metric']:.4f} | "
              f"AUC={d_m['auc']:.4f} | S@25={d_m['s25']:.4f} | R@K50={d_m['recall_k50_iou20']:.4f}", flush=True)
        print(f"RAD-DINO ({len(avail_folds)}-Fold Ens) fixed_56:   rank={f_m['rank_metric']:.4f} | "
              f"AUC={f_m['auc']:.4f} | S@25={f_m['s25']:.4f} | R@K50={f_m['recall_k50_iou20']:.4f}", flush=True)
    print(f"V7.0 5-Fold ResNet50 val693 referansı:     rank=0.9137 | AUC=0.9730 | S@25=0.7356", flush=True)
    print(f"Rapor: {rep_path} (toplam {rep['total_minutes']} dk)", flush=True)


if __name__ == "__main__":
    main()
