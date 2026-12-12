"""V8.0 — RAD-DINO (Microsoft CXR ViT-B/14) + Dinamik (w, h) Kutu Pilotu (Tek Fold, Kör Kasa).

KÖR KASA PROTOKOLÜ (STRICT BLIND VAULT)
---------------------------------------
* Bu geliştirme betiği `test734` ve `jsrt242` kümelerini HİÇBİR ŞEKİLDE yüklemez ve değerlendirmez.
* Yalnızca `0-JSRT` 5-fold OOF bölünmesinin Fold-0 eğitim dilimi (`%80` = ~2.596 hasta, dinamik 1:1
  kontrol örneklemesi) üzerinde eğitilir ve `oof_fold0` (~650 hasta) + `val693` (693 JSRT-dışı hasta)
  üzerinde değerlendirilir.
* Birebir aynı `val693` üzerinde kayıtlı `V7.0 Fold-0 ResNet50` (`s1_oof_fold0.pt`) ile kafa kafaya
  kıyaslanır (sabit 56×56 kutu vs. dinamik `(w, h)` kutu).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE_ROOT = PROJECT_ROOT / "artifacts" / "hf_cache"
os.environ.setdefault("HF_HOME", str(HF_CACHE_ROOT))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
_LOCAL_MODEL_CACHED = (HF_CACHE_ROOT / "hub" / "models--microsoft--rad-dino").exists()
if _LOCAL_MODEL_CACHED:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from transformers import AutoImageProcessor, AutoModel  # noqa: E402

import benchmark_v6_0_phase2 as p2  # noqa: E402
import common  # noqa: E402
import v6_9r_true_jsrt_external as r69  # noqa: E402
from detector_models import center_focal_loss  # noqa: E402
from detector_models_foundation import FoundationCenterNet, canon_to_512  # noqa: E402
from v6_6_optimization_audit import dist_nms, heat_maps, iou, pick_peaks  # noqa: E402

OUT_DIR = PROJECT_ROOT / "artifacts" / "v8_raddino"
CKPT_DIR = OUT_DIR / "checkpoints"
V7_CKPT_FOLD0 = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt" / "checkpoints" / "s1_oof_fold0.pt"

MODEL_ID = "microsoft/rad-dino"
IMG_SIZE = 518          # RAD-DINO native (37 x 14 = 518)
HMP = 256               # 1024 uzayına stride-4 (V7 ile aynı)
SEED = 42
WIN, NMS_PX, TOPK = 3, 8, 50
BOX_HALF_FIXED = 28.0   # 56x56 px (V7 referansı)
SCALES_TTA = (0.9, 1.0, 1.1)
FROC_THRESHOLDS = (0.125, 0.25, 0.5)


# --------------------------------------------------------------------------- #
# RAD-DINO Çok-Katmanlı DPT-Tarzı Boyun + CenterNet + Dinamik (w, h) Başlığı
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
    """microsoft/rad-dino (ViT-B/14) + 4-katmanlı FPN/Upsample + Heat & Dinamik (w, h) kafaları."""

    def __init__(self, model_id: str = MODEL_ID, unfreeze_last_n: int = 4):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_id, local_files_only=_LOCAL_MODEL_CACHED)
        self.backbone.use_kernels = False
        self.unfreeze_last_n = unfreeze_last_n
        cfg = self.backbone.config
        self.dim = int(cfg.hidden_size)
        self.patch_size = int(cfg.patch_size)
        self.n_prefix = 1 + int(getattr(cfg, "num_register_tokens", 0))
        self.tap_layers = (3, 6, 9, 12)  # hidden_states indeksleri (1..12)

        self.proj = nn.ModuleList([ConvGNAct(self.dim, 128, k=1) for _ in self.tap_layers])
        self.fuse = ConvGNAct(128 * len(self.tap_layers), 256, k=3)

        self.up1 = ConvGNAct(256, 256, k=3)  # -> 64x64
        self.up2 = ConvGNAct(256, 128, k=3)  # -> 128x128
        self.up3 = ConvGNAct(128, 64, k=3)   # -> 256x256

        self.heat_head = nn.Sequential(
            ConvGNAct(64, 64, k=3),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        nn.init.constant_(self.heat_head[-1].bias, -2.19)

        self.wh_head = nn.Sequential(
            ConvGNAct(64, 64, k=3),
            nn.Conv2d(64, 2, kernel_size=1),
        )
        nn.init.constant_(self.wh_head[-1].bias, 14.0)  # ~56 px (256 uzayında 14 px) başlangıç

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_top(self) -> None:
        self.freeze_backbone()
        layers = self.backbone.encoder.layer
        for blk in layers[-self.unfreeze_last_n:]:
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
            tok = hs[idx][:, self.n_prefix:, :]  # (B, gh*gw, D)
            fmap = tok.transpose(1, 2).reshape(B, self.dim, gh, gw)
            feats.append(proj(fmap))
        f = self.fuse(torch.cat(feats, dim=1))
        f = self.up1(F.interpolate(f, size=(64, 64), mode="bilinear", align_corners=False))
        f = self.up2(F.interpolate(f, size=(128, 128), mode="bilinear", align_corners=False))
        f = self.up3(F.interpolate(f, size=(HMP, HMP), mode="bilinear", align_corners=False))
        heat = self.heat_head(f)
        wh = F.softplus(self.wh_head(f)) + 2.0  # pozitif (w_256, h_256), min 8px
        return heat, wh


# --------------------------------------------------------------------------- #
# Girdi / Hedef / Augmentasyon (518x518 + Dinamik w, h)
# --------------------------------------------------------------------------- #
def canon_to_size(canon_1024: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    im = Image.fromarray(np.clip(np.rint(canon_1024), 0, 255).astype(np.uint8))
    return np.asarray(im.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def build_cache_518(pids: list[str], workers: int = 8) -> dict:
    cache, t0 = {}, time.time()
    p1p99 = common.get_lung_p1p99()

    def _one(pid: str):
        img = common.load_image(pid)
        mask = common.load_lung_mask(pid)
        p1, p99 = p1p99[pid]
        canon = common.canonicalize(img, mask, float(p1), float(p99))
        c518 = canon_to_size(canon, IMG_SIZE)
        gts = common.load_gt(pid)
        boxes = [(g["cx"] / 1024.0, g["cy"] / 1024.0, g["w"] / 1024.0, g["h"] / 1024.0) for g in gts]
        return pid, c518, boxes

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (pid, c518, boxes) in enumerate(pool.map(_one, pids), 1):
            cache[pid] = (c518, boxes)
            if i % 500 == 0:
                print(f"    cache518 {i}/{len(pids)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"    cache518 hazır: {len(cache)} hasta ({time.time() - t0:.1f}s)", flush=True)
    return cache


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
    """256x256 Gaussian heat-map Y, (2, 256, 256) WH hedefi ve (256, 256) pozitif merkez maskesi."""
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
        Y[iy, ix] = 1.0  # center_focal_loss gt_heat.eq(1.0) garantisi
        y0, y1 = max(0, iy - 1), min(HMP, iy + 2)
        x0, x1 = max(0, ix - 1), min(HMP, ix + 2)
        WH[0, y0:y1, x0:x1] = gw
        WH[1, y0:y1, x0:x1] = gh
        M[y0:y1, x0:x1] = 1.0
    return Y, WH, M


def make_batch(sel: list[tuple[str, bool]], cache: dict, rng: np.random.RandomState,
               mean: float, std: float, device: torch.device):
    xs, ys, whs, ms = [], [], [], []
    for pid, _ in sel:
        c518, boxes = cache[pid]
        img, b = aug_518(c518, boxes, rng)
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
# Çıkarım (Multi-Scale + Flip TTA) ve Dikdörtgen Resmî NODE21 Değerlendirme
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_raddino_tta(model: RadDinoCenterNet, c518: np.ndarray, mean: float, std: float,
                        device: torch.device, scales=SCALES_TTA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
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


def official_metric_boxes(pids: list[str], boxes_map: dict[str, list[tuple]], gts_map: dict[str, list[dict]]) -> dict:
    """Dikdörtgen (x1, y1, x2, y2, score) tahminleri için birebir resmî NODE21 protokolü."""
    flat = []
    gt_boxes = {}
    n_lesions = 0
    for p in pids:
        gs = gts_map[p]
        n_lesions += len(gs)
        gt_boxes[p] = [(g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]) for g in gs]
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
        for gi, gb in enumerate(gt_boxes[pid]):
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

    y = np.array([1.0 if len(gts_map[p]) > 0 else 0.0 for p in pids], dtype=float)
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
    rank_metric = round(0.75 * auc + 0.25 * s25, 4)
    return {"auc": auc, "s25": s25, "sens": sens, "rank_metric": rank_metric}


def eval_preds_dynamic_and_fixed(pids: list[str], preds: dict[str, list[tuple]]) -> dict:
    gts_map = {p: common.load_gt(p) for p in pids}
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
        m = official_metric_boxes(pids, boxes_map, gts_map)
        tot_les, hit20, hit50 = 0, 0, 0
        for p in pids:
            bs = boxes_map[p]
            for g in gts_map[p]:
                tot_les += 1
                gbox = (g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"])
                if any(iou(b[:4], gbox) >= 0.20 for b in bs[:20]):
                    hit20 += 1
                if any(iou(b[:4], gbox) >= 0.20 for b in bs[:50]):
                    hit50 += 1
        m["recall_k20_iou20"] = round(hit20 / max(1, tot_les), 4)
        m["recall_k50_iou20"] = round(hit50 / max(1, tot_les), 4)
        res[mode] = m
    return res


@torch.no_grad()
def eval_raddino_split(model, pids: list[str], cache: dict, mean: float, std: float,
                       device: torch.device, tag: str, scales=SCALES_TTA) -> tuple[dict, float]:
    model.eval()
    preds = {}
    t0 = time.perf_counter()
    for i, pid in enumerate(pids, 1):
        c518, _ = cache[pid]
        h, w1024, h1024 = predict_raddino_tta(model, c518, mean, std, device, scales=scales)
        preds[pid] = dist_nms_wh(pick_peaks_wh(h, w1024, h1024))
        if i % 200 == 0:
            print(f"    Eval {tag} {i}/{len(pids)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(pids))
    return eval_preds_dynamic_and_fixed(pids, preds), round(ms, 1)


@torch.no_grad()
def eval_v7_fold0_baseline(val_pids: list[str], device: torch.device) -> dict | None:
    if not V7_CKPT_FOLD0.exists():
        return None
    model = FoundationCenterNet(weights="resnet50-res512-all").to(device)
    model.load_state_dict(torch.load(V7_CKPT_FOLD0, map_location=device, weights_only=True))
    model.eval()
    preds = {}
    t0 = time.perf_counter()
    for pid in val_pids:
        canon, _, _ = p2._prep(pid)
        heat, rad = heat_maps(model, canon_to_512(canon), device, SCALES_TTA)
        pks = dist_nms(pick_peaks(heat, rad, WIN), NMS_PX, top=TOPK)
        preds[pid] = [(cx, cy, sc, 56.0, 56.0) for cx, cy, sc, _r in pks]
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(val_pids))
    res = eval_preds_dynamic_and_fixed(val_pids, preds)["fixed_56"]
    res["ms_per_patient"] = round(ms, 1)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-head-ft", type=float, default=5e-4)
    ap.add_argument("--lr-bb", type=float, default=3e-5)
    ap.add_argument("--unfreeze-n", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== V8.0 RAD-DINO Tek-Fold Pilot (KÖR KASA: Sadece train + val693) ===", flush=True)
    print(f"Cihaz: {device} | Model: {MODEL_ID} | Smoke: {args.smoke}", flush=True)

    # KÖR KASA VERİ HAZIRLIĞI: V7.0 ile birebir aynı 0-JSRT bölünmesi; test734 ve jsrt242 HİÇ YÜKLENMEZ!
    jsrt_pos_sp, jsrt_neg_sp = r69.jsrt_cohorts()
    jsrt_all = set(p for v in jsrt_pos_sp.values() for p in v) | set(p for v in jsrt_neg_sp.values() for p in v)

    sp = common.split_patients()
    tr_pos_all = [p for p in p2._nodule_pids("train") if p not in jsrt_all]
    tr_neg_all = [p for p in p2._control_pids("train") if p not in jsrt_all]
    va_693 = [p for p in sp["val"] if p not in jsrt_all]

    tr_all = tr_pos_all + tr_neg_all
    tr_y = np.array([1] * len(tr_pos_all) + [0] * len(tr_neg_all), dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr_idx, oof_idx = next(skf.split(tr_all, tr_y))  # Fold 0
    tr_fold0 = [tr_all[i] for i in tr_idx]
    oof_fold0 = [tr_all[i] for i in oof_idx]

    tr_pos_set = set(tr_pos_all)
    tr_pos = [p for p in tr_fold0 if p in tr_pos_set]
    tr_neg = [p for p in tr_fold0 if p not in tr_pos_set]

    if args.smoke:
        tr_pos = tr_pos[:16]
        tr_neg = tr_neg[:16]
        oof_fold0 = ([p for p in oof_fold0 if len(common.load_gt(p)) > 0][:10] +
                     [p for p in oof_fold0 if len(common.load_gt(p)) == 0][:10])
        va_693 = ([p for p in va_693 if len(common.load_gt(p)) > 0][:10] +
                  [p for p in va_693 if len(common.load_gt(p)) == 0][:10])
        args.epochs = 2
        args.warm = 1

    print(f"[1] Fold-0 Train: {len(tr_pos)} pos + {len(tr_neg)} neg (dinamik 1:1) | "
          f"OOF-Fold0: {len(oof_fold0)} | Val693: {len(va_693)}", flush=True)
    print("    KÖR KASA ONAYI: test734 = KİLİTLİ (0 okuma), jsrt242 = KİLİTLİ (0 okuma)", flush=True)

    proc = AutoImageProcessor.from_pretrained(MODEL_ID, local_files_only=_LOCAL_MODEL_CACHED)
    mean = float(proc.image_mean[0]) if isinstance(proc.image_mean, (list, tuple)) else float(proc.image_mean)
    std = float(proc.image_std[0]) if isinstance(proc.image_std, (list, tuple)) else float(proc.image_std)
    print(f"[2] RAD-DINO norm: mean={mean:.4f}, std={std:.4f}", flush=True)

    all_need = sorted(set(tr_pos + tr_neg + oof_fold0 + va_693))
    cache = build_cache_518(all_need, workers=8)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = RadDinoCenterNet(MODEL_ID, unfreeze_last_n=args.unfreeze_n).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    pos_items = [(p, True) for p in tr_pos]
    neg_pool = [(p, False) for p in tr_neg]
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CKPT_DIR / ("raddino_fold0_smoke.pt" if args.smoke else "raddino_fold0_best.pt")

    opt = None
    sched = None
    best_val_rank = -1.0
    history = []

    print(f"\n[3] Eğitim başlıyor ({args.epochs} ep, warm={args.warm}, batch={args.batch}×accum={args.accum})...", flush=True)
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

        rng = np.random.RandomState(SEED + ep * 101)
        n_pick = min(len(pos_items), len(neg_pool))
        neg_idx = rng.choice(len(neg_pool), size=n_pick, replace=False)
        items = pos_items + [neg_pool[i] for i in neg_idx]
        order = rng.permutation(len(items))

        opt.zero_grad(set_to_none=True)
        tot_loss, nb, t0 = 0.0, 0, time.time()
        for step, s in enumerate(range(0, len(order), args.batch), 1):
            sel = [items[i] for i in order[s:s + args.batch]]
            if len(sel) < 2:
                continue
            x, Y, WH, M = make_batch(sel, cache, rng, mean, std, device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                hp, wh = model(x)
                loss = compute_loss(hp, wh, Y, WH, M) / args.accum
            scaler.scale(loss).backward()
            if step % args.accum == 0 or (s + args.batch) >= len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 5.0
                )
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tot_loss += float(loss.item()) * args.accum
            nb += 1

        if ep > args.warm and sched is not None:
            sched.step()

        avg_loss = tot_loss / max(1, nb)
        vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
        rec = {"epoch": ep, "loss": round(avg_loss, 4), "sec": round(time.time() - t0, 1),
               "vram_gb": round(vram_gb, 2)}

        if args.smoke or ep in (args.warm, 10, 14, args.epochs):
            val_fast, _ = eval_raddino_split(model, va_693, cache, mean, std, device,
                                             f"val693_ep{ep}", scales=(1.0,))
            rk_dyn = val_fast["dynamic_wh"]["rank_metric"]
            rk_fix = val_fast["fixed_56"]["rank_metric"]
            rec["val_fast_dyn"] = val_fast["dynamic_wh"]
            rec["val_fast_fix"] = val_fast["fixed_56"]
            print(f"    ep {ep:2d}/{args.epochs} | loss {avg_loss:.4f} | {rec['sec']:4.0f}s | "
                  f"VRAM {vram_gb:.2f}GB | val693(1x) dyn_rank={rk_dyn:.4f} (AUC={val_fast['dynamic_wh']['auc']:.4f}, "
                  f"S25={val_fast['dynamic_wh']['s25']:.4f}) | fix56_rank={rk_fix:.4f}", flush=True)
            if max(rk_dyn, rk_fix) > best_val_rank:
                best_val_rank = max(rk_dyn, rk_fix)
                torch.save(model.state_dict(), best_path)
        else:
            print(f"    ep {ep:2d}/{args.epochs} | loss {avg_loss:.4f} | {rec['sec']:4.0f}s | VRAM {vram_gb:.2f}GB",
                  flush=True)
        history.append(rec)

    print("\n[4] En iyi checkpoint yüklenip 6-pass TTA ile val693 ve oof_fold0 değerlendiriliyor...", flush=True)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    val_tta, val_ms = eval_raddino_split(model, va_693, cache, mean, std, device, "val693_6tta", scales=SCALES_TTA)
    oof_tta, oof_ms = eval_raddino_split(model, oof_fold0, cache, mean, std, device, "oof_fold0_6tta", scales=SCALES_TTA)

    print("\n[5] Karşılaştırma referansı: V7.0 Fold-0 ResNet50 aynı val693 üzerinde...", flush=True)
    v7_ref = eval_v7_fold0_baseline(va_693, device)

    report = {
        "experiment": "V8.0_raddino_fold0_pilot",
        "blind_vault_status": {"test734_touched": False, "jsrt242_touched": False},
        "config": vars(args),
        "total_minutes": round((time.time() - t_all) / 60.0, 2),
        "val693_raddino_6tta": val_tta,
        "val693_raddino_ms_per_patient": val_ms,
        "oof_fold0_raddino_6tta": oof_tta,
        "oof_fold0_raddino_ms_per_patient": oof_ms,
        "val693_v7_fold0_resnet50_6tta": v7_ref,
        "history": history,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep_path = OUT_DIR / ("v8_0_raddino_smoke.json" if args.smoke else "v8_0_raddino_pilot_val693.json")
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ ÖZET (Yalnız val693 & oof_fold0 — KÖR KASA) ================", flush=True)
    print(f"RAD-DINO Fold-0 val693 (6-TTA, dynamic w,h): rank={val_tta['dynamic_wh']['rank_metric']:.4f} | "
          f"AUC={val_tta['dynamic_wh']['auc']:.4f} | S@25={val_tta['dynamic_wh']['s25']:.4f} | "
          f"R@K50={val_tta['dynamic_wh']['recall_k50_iou20']:.4f} | {val_ms} ms/hasta", flush=True)
    print(f"RAD-DINO Fold-0 val693 (6-TTA, fixed 56x56): rank={val_tta['fixed_56']['rank_metric']:.4f} | "
          f"AUC={val_tta['fixed_56']['auc']:.4f} | S@25={val_tta['fixed_56']['s25']:.4f} | "
          f"R@K50={val_tta['fixed_56']['recall_k50_iou20']:.4f}", flush=True)
    if v7_ref:
        print(f"V7.0 ResNet50 Fold-0 val693 (6-TTA, fix 56): rank={v7_ref['rank_metric']:.4f} | "
              f"AUC={v7_ref['auc']:.4f} | S@25={v7_ref['s25']:.4f} | "
              f"R@K50={v7_ref['recall_k50_iou20']:.4f} | {v7_ref['ms_per_patient']} ms/hasta", flush=True)
    print(f"RAD-DINO Fold-0 oof_fold0 (6-TTA, dynamic):  rank={oof_tta['dynamic_wh']['rank_metric']:.4f} | "
          f"AUC={oof_tta['dynamic_wh']['auc']:.4f} | S@25={oof_tta['dynamic_wh']['s25']:.4f}", flush=True)
    print(f"Rapor kaydedildi: {rep_path} (toplam {report['total_minutes']} dk)", flush=True)


if __name__ == "__main__":
    main()
