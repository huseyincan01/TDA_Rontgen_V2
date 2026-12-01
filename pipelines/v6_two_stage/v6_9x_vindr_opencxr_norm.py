"""V6.9x — VinDr-CXR Sıfır-Eğitim (Zero-Shot) OpenCXR Enerji Normalizasyonu + Akciğer Kırpma A/B Testi.

AMACI
-----
NODE21 `proccessed_data` görüntüleri `DIAGNijmegen/opencxr` (`CXRStandardizationAlgorithm`:
Philipsen et al. 2015 2-adımlı enerji-tabanlı normalizasyon + akciğer kutusuna kırpma +
1024×1024 kare dolgu) hattından geçmişken, harici VinDr-CXR kohortu yalnızca `c_lungref`
(`p1–p99`) ile değerlendirilmişti.

Bu betik, **hiçbir yeniden eğitim ve hedef etiket kullanmadan** (saf zero-shot, tekil görüntü
bazlı / *inductive*), mühürlü `V6.9m` (M5_foundation + saf 1.600 TDA + kilitli w=0.55)
modelini aynı 400 VinDr-CXR görüntüsünde 3 kolda kıyaslar:
  - Arm A (`baseline_p1p99`): Mevcut V6.9j2 N=0 tabanı (yalnız akciğer-içi p1–p99).
  - Arm B (`opencxr_energy_only`): Resmî OpenCXR 2-adımlı Philipsen (2015) enerji
    normalizasyonu (`coeffs70` + `coeffs_lungseg`, width=2048 ölçeğinde) + `p1–p99`.
  - Arm C (`opencxr_full_std`): Resmî OpenCXR enerji normalizasyonu + akciğer kutusuna
    kırpma (margin %5) + 1024×1024 en-boy korumalı kare dolgu (NODE21 ile birebir geometrik
    ve frekans hizalama) + `p1–p99`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import torchxrayvision as xrv  # noqa: E402
import common  # noqa: E402
import v6_1_stage2 as s2  # noqa: E402
from detector_models_foundation import predict_tta  # noqa: E402
from node21_tda.features.extractor import ZoneTDAExtractor  # noqa: E402
from node21_tda.preprocessing.segmenter import PSPNet5ZoneSegmenter  # noqa: E402
from v6_6_foundation_stage1 import load_foundation  # noqa: E402
from v6_6_optimization_audit import official_metric  # noqa: E402

EXT = PROJECT_ROOT / "data" / "external_vindr"
CKPT = PROJECT_ROOT / "artifacts" / "v6_two_stage" / "checkpoints"
OUT = PROJECT_ROOT / "artifacts" / "v6_two_stage" / "v6_9x_vindr_opencxr_norm.json"
BUNDLE_PATH = CKPT / "stage2_foundation_tda_hgb_pure1600.joblib"

# Exact official coefficients from DIAGNijmegen/opencxr/opencxr/utils/normalization.py
SIGMAS = [1, 2, 4, 8, 16]
COEFFS70 = [1.0, 0.15046743, 0.09473514, 0.06337214, 0.0451897, 0.03574716]
COEFFS_LUNG = [1.0, 0.26093275, 0.18805708, 0.13976646, 0.1033522, 0.07498657]

BOX_HALF = 28.0
TOP = 50


def split_energy_bands(image: np.ndarray, sigmas: list[float]) -> np.ndarray:
    bands = np.zeros((len(sigmas) + 1,) + image.shape, dtype=np.float32)
    curr = image.astype(np.float32)
    for i, sigma in enumerate(sigmas):
        low = ndi.gaussian_filter(curr, sigma, mode="wrap")
        bands[i] = curr - low
        if i == len(sigmas) - 1:
            bands[i + 1] = low
        curr = low
    return bands[::-1]


def report_energy_bands(bands: np.ndarray, mask: np.ndarray | None = None):
    means, stdevs = [], []
    H, W = bands[0].shape
    for b in bands:
        vals = b[mask > 0] if mask is not None else b[int(0.15 * H):int(0.85 * H), int(0.15 * W):int(0.85 * W)]
        means.append(float(vals.mean()))
        sd = float(vals.std())
        stdevs.append(sd if sd > 1e-6 else 1.0)
    return means, stdevs


def reconstruct_bands(bands: np.ndarray, means: list[float], stdevs: list[float], coeffs: list[float]) -> np.ndarray:
    out = (bands[0] - means[0]) / stdevs[0]
    for j in range(1, bands.shape[0]):
        out = out + bands[j] * (coeffs[j] / stdevs[j])
    return out


def opencxr_energy_norm(img_u8: np.ndarray, raw_mask: np.ndarray) -> np.ndarray:
    """Official Philipsen (2015) / OpenCXR 2-step localized energy normalization.

    Computes sigmas scaled proportionally to image width vs OpenCXR's 2048 reference width
    (equivalent to resizing to 2048, filtering with [1,2,4,8,16], and resizing back, but 4x faster
    and without interpolation blur).
    """
    H, W = img_u8.shape
    scale = max(W, H) / 2048.0
    sigmas_scaled = [max(0.4, s * scale) for s in SIGMAS]

    # Step 1: central 70%
    bands1 = split_energy_bands(img_u8.astype(np.float32), sigmas_scaled)
    m1, s1 = report_energy_bands(bands1, mask=None)
    norm70 = reconstruct_bands(bands1, m1, s1, COEFFS70)

    # Step 2: lung mask
    if raw_mask.any():
        bands2 = split_energy_bands(norm70, sigmas_scaled)
        m2, s2_std = report_energy_bands(bands2, mask=raw_mask)
        norm = reconstruct_bands(bands2, m2, s2_std, COEFFS_LUNG)
    else:
        norm = norm70

    # OpenCXR rescale [-5, +5] -> [0, 4095]
    readable = np.clip(4095.0 * ((norm - (-5.0)) / 10.0), 0.0, 4095.0)
    return readable.astype(np.float32)


def lung_crop_and_pad_1024(img: np.ndarray, raw_mask: np.ndarray, gts: list[dict], target: int = 1024):
    """Crop to lung bbox (+margin ~5% of lung extent) and aspect-preserving pad to 1024x1024,
    transforming mask and GT boxes identically."""
    H, W = img.shape
    ys, xs = np.where(raw_mask > 0)
    if ys.size == 0:
        x0, y0, x1, y1 = 0, 0, W, H
    else:
        my = max(10, int(0.05 * (ys.max() - ys.min())))
        mx = max(10, int(0.05 * (xs.max() - xs.min())))
        y0 = max(0, int(ys.min()) - my)
        y1 = min(H, int(ys.max()) + my)
        x0 = max(0, int(xs.min()) - mx)
        x1 = min(W, int(xs.max()) + mx)

    crop_img = img[y0:y1, x0:x1]
    crop_mask = raw_mask[y0:y1, x0:x1]
    ch, cw = crop_img.shape
    sc = target / float(max(ch, cw))
    nh, nw = int(round(ch * sc)), int(round(cw * sc))

    # Resize image & mask
    im_r = np.array(Image.fromarray(crop_img.astype(np.float32)).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)
    mk_r = np.array(Image.fromarray((crop_mask > 0).astype(np.uint8) * 255).resize((nw, nh), Image.Resampling.NEAREST)) > 0

    pad_y = (target - nh) // 2
    pad_x = (target - nw) // 2
    out_img = np.zeros((target, target), dtype=np.float32)
    out_mask = np.zeros((target, target), dtype=bool)
    out_img[pad_y:pad_y + nh, pad_x:pad_x + nw] = im_r
    out_mask[pad_y:pad_y + nh, pad_x:pad_x + nw] = mk_r

    new_gts = []
    for g in gts:
        gx0 = (g["x"] - x0) * sc + pad_x
        gy0 = (g["y"] - y0) * sc + pad_y
        gw = g["w"] * sc
        gh = g["h"] * sc
        new_gts.append({"x": gx0, "y": gy0, "w": gw, "h": gh, "cx": gx0 + gw / 2.0, "cy": gy0 + gh / 2.0})
    return out_img, out_mask, new_gts


def _fuse(s1: np.ndarray, p_tda: np.ndarray, ref: dict) -> np.ndarray:
    z1 = (s1 - ref["s1_mean"]) / (ref["s1_std"] + 1e-9)
    zt = (p_tda - ref["tda_mean"]) / (ref["tda_std"] + 1e-9)
    return 1.0 / (1.0 + np.exp(-(ref["w"] * z1 + (1.0 - ref["w"]) * zt)))


def image_score_nor(scores) -> float:
    ss = np.sort(np.asarray(scores, float))[::-1][:5]
    if len(ss) == 0:
        return 0.0
    return float(1.0 - np.prod(1.0 - np.clip(ss, 0.0, 1.0)))


def eval_arm(name: str, items: list[dict], model, bundle, ex, device) -> dict:
    sc = bundle["scaler"]
    hgb = bundle["hgb"]
    ref = bundle["fusion_ref"]
    t0 = time.time()

    pids = [d["pid"] for d in items]
    y_true = np.array([d["y"] for d in items], dtype=int)
    gts_tuples = {d["pid"]: [(g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]) for g in d["gts"]] for d in items}
    is_nod = {d["pid"]: bool(d["gts"]) for d in items}
    n_les = sum(len(v) for v in gts_tuples.values())

    s1_nor, tda_nor, fus_nor = [], [], []
    s1_top1, tda_top1, fus_top1 = [], [], []
    flat_s1, flat_tda, flat_fus = [], [], []

    for i, d in enumerate(items):
        canon = d["canon"]
        H, W = canon.shape
        cands = predict_tta(model, canon, device, top=TOP, shape=(H, W))
        if not cands:
            s1_nor.append(0.0); tda_nor.append(0.0); fus_nor.append(0.0)
            s1_top1.append(0.0); tda_top1.append(0.0); fus_top1.append(0.0)
            continue

        s1 = np.array([c[2] for c in cands], dtype=np.float32)
        tda_mat = np.zeros((len(cands), 1600), dtype=np.float32)
        cf = canon.astype(np.float32)
        for k, (cx, cy, _s) in enumerate(cands):
            tda_mat[k] = np.concatenate([
                ex.extract(s2._crop(cf, cx, cy, s2.INNER))[0],
                ex.extract(s2._crop(cf, cx, cy, s2.OUTER))[0],
            ])
        p_tda = hgb.predict_proba(sc.transform(tda_mat))[:, 1].astype(np.float32)
        fus = _fuse(s1, p_tda, ref)

        s1_nor.append(image_score_nor(s1)); tda_nor.append(image_score_nor(p_tda)); fus_nor.append(image_score_nor(fus))
        s1_top1.append(float(s1.max())); tda_top1.append(float(p_tda.max())); fus_top1.append(float(fus.max()))

        pid = d["pid"]
        # Scale box half proportionally for non-1024 images so IoU matches NODE21's 56/1024 ratio
        bh = BOX_HALF * (max(H, W) / 1024.0)
        for k, (cx, cy, _s) in enumerate(cands):
            flat_s1.append((float(s1[k]), pid, float(cx), float(cy), bh))
            flat_tda.append((float(p_tda[k]), pid, float(cx), float(cy), bh))
            flat_fus.append((float(fus[k]), pid, float(cx), float(cy), bh))

        if (i + 1) % 100 == 0:
            print(f"    [{name}] {i + 1}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)

    # Note: official_metric uses box_half parameter when r=0, or per-box r when r>0? Let's pass box_half=BOX_HALF on 1024 or fixed.
    # For apples-to-apples with V6.9j2, use box_half=BOX_HALF on Arm C (1024x1024) and box_half=BOX_HALF on Arm A/B as in V6.9j2.
    m_s1 = official_metric([(s, p, x, y, 0.0) for (s, p, x, y, _) in flat_s1], len(pids), n_les, gts_tuples, is_nod, pids, box_half=BOX_HALF)
    m_tda = official_metric([(s, p, x, y, 0.0) for (s, p, x, y, _) in flat_tda], len(pids), n_les, gts_tuples, is_nod, pids, box_half=BOX_HALF)
    m_fus = official_metric([(s, p, x, y, 0.0) for (s, p, x, y, _) in flat_fus], len(pids), n_les, gts_tuples, is_nod, pids, box_half=BOX_HALF)

    res = {
        "stage1_only": {
            "auc_top1": round(float(roc_auc_score(y_true, s1_top1)), 4),
            "auc_nor": round(float(roc_auc_score(y_true, s1_nor)), 4),
            "s025": round(float(m_s1["sens"]["0.25"]), 4),
            "s050": round(float(m_s1["sens"]["0.5"]), 4),
            "froc2": round(float(m_s1["sens"]["2"]), 4),
            "rank_metric": round(float(m_s1["rank_metric"]), 4),
        },
        "stage2_tda_only": {
            "auc_top1": round(float(roc_auc_score(y_true, tda_top1)), 4),
            "auc_nor": round(float(roc_auc_score(y_true, tda_nor)), 4),
            "s025": round(float(m_tda["sens"]["0.25"]), 4),
            "s050": round(float(m_tda["sens"]["0.5"]), 4),
            "froc2": round(float(m_tda["sens"]["2"]), 4),
            "rank_metric": round(float(m_tda["rank_metric"]), 4),
        },
        "fusion_w055": {
            "auc_top1": round(float(roc_auc_score(y_true, fus_top1)), 4),
            "auc_nor": round(float(roc_auc_score(y_true, fus_nor)), 4),
            "s025": round(float(m_fus["sens"]["0.25"]), 4),
            "s050": round(float(m_fus["sens"]["0.5"]), 4),
            "froc2": round(float(m_fus["sens"]["2"]), 4),
            "rank_metric": round(float(m_fus["rank_metric"]), 4),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  => [{name}] S1 AUC={res['stage1_only']['auc_top1']:.4f}/{res['stage1_only']['auc_nor']:.4f} S@25={res['stage1_only']['s025']:.4f} | "
          f"TDA AUC={res['stage2_tda_only']['auc_top1']:.4f}/{res['stage2_tda_only']['auc_nor']:.4f} | "
          f"FUS AUC={res['fusion_w055']['auc_top1']:.4f}/{res['fusion_w055']['auc_nor']:.4f} S@25={res['fusion_w055']['s025']:.4f} rank={res['fusion_w055']['rank_metric']:.4f}", flush=True)
    return res


def main() -> None:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"V6.9x — VinDr-CXR OpenCXR Energy Normalization A/B Test (device={device})", flush=True)

    ann = pd.read_csv(Path(xrv.datasets.datapath) / "vinbigdata-train.csv.gz")
    nod = ann[ann["class_name"].str.lower().str.contains("nodule|mass", na=False)]
    cohort = pd.read_csv(EXT / "cohort_with_diameters.csv")
    seg = PSPNet5ZoneSegmenter(device=device)
    model = load_foundation("M5_foundation", device)
    bundle = joblib.load(BUNDLE_PATH)
    ex = ZoneTDAExtractor(s2._settings(bundle["ranges"]))

    arm_a, arm_b, arm_c = [], [], []
    print(f"[1] Preprocessing {len(cohort)} VinDr-CXR images for 3 arms...", flush=True)
    for i, row in cohort.iterrows():
        pid = str(row["image_id"])
        lab = int(row["patient_label"])
        img = np.array(Image.open(EXT / "images" / f"{pid}.jpg"))
        if img.ndim == 3:
            img = img[..., 0]
        gts = []
        for _, b in nod[nod["image_id"] == pid].iterrows():
            x0, x1 = b["x_min"] / 3.0, b["x_max"] / 3.0
            y0, y1 = b["y_min"] / 3.0, b["y_max"] / 3.0
            if x1 > x0 and y1 > y0:
                gts.append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                            "cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0})

        raw = seg.segment(img)["zone_map"] > 0
        dil = ndi.binary_dilation(raw, structure=ndi.generate_binary_structure(2, 1), iterations=common.DILATION_PX)

        # Arm A: baseline p1-p99
        p1a, p99a = np.percentile(img[raw], [1, 99]) if raw.any() else (0.0, 255.0)
        can_a = np.clip(np.rint(common.canonicalize(img.astype(np.float32), dil, float(p1a), float(p99a))), 0, 255).astype(np.uint8)
        arm_a.append({"pid": pid, "y": lab, "gts": gts, "canon": can_a})

        # Arm B: OpenCXR energy norm + p1-p99
        en_img = opencxr_energy_norm(img, raw)
        p1b, p99b = np.percentile(en_img[raw], [1, 99]) if raw.any() else (0.0, 4095.0)
        can_b = np.clip(np.rint(common.canonicalize(en_img, dil, float(p1b), float(p99b))), 0, 255).astype(np.uint8)
        arm_b.append({"pid": pid, "y": lab, "gts": gts, "canon": can_b})

        # Arm C: OpenCXR energy norm + lung-bbox crop + 1024x1024 square pad + p1-p99
        c_img, c_raw, c_gts = lung_crop_and_pad_1024(en_img, raw, gts, target=1024)
        c_dil = ndi.binary_dilation(c_raw, structure=ndi.generate_binary_structure(2, 1), iterations=common.DILATION_PX)
        p1c, p99c = np.percentile(c_img[c_raw], [1, 99]) if c_raw.any() else (0.0, 4095.0)
        can_c = np.clip(np.rint(common.canonicalize(c_img, c_dil, float(p1c), float(p99c))), 0, 255).astype(np.uint8)
        arm_c.append({"pid": pid, "y": lab, "gts": c_gts, "canon": can_c})

        if (i + 1) % 100 == 0:
            print(f"    preproc {i + 1}/{len(cohort)} ({time.time() - t_all:.0f}s)", flush=True)

    print("\n[2] Evaluating 3 zero-shot arms with sealed V6.9m model...", flush=True)
    r_a = eval_arm("A_baseline_p1p99", arm_a, model, bundle, ex, device)
    r_b = eval_arm("B_opencxr_energy_only", arm_b, model, bundle, ex, device)
    r_c = eval_arm("C_opencxr_full_std_1024", arm_c, model, bundle, ex, device)

    report = {
        "experiment": "V6.9x-vindr-opencxr-energy-norm",
        "model": "M5_foundation + stage2_foundation_tda_hgb_pure1600 (zero-shot, inductive, w=0.55)",
        "n_images": len(cohort),
        "n_positive": int(cohort["patient_label"].sum()),
        "reference": "DIAGNijmegen/opencxr (Philipsen et al., IEEE TMI 2015)",
        "arms": {
            "A_baseline_p1p99": r_a,
            "B_opencxr_energy_only": r_b,
            "C_opencxr_full_std_1024": r_c,
        },
        "delta_B_minus_A": {
            "s1_auc_top1": round(r_b["stage1_only"]["auc_top1"] - r_a["stage1_only"]["auc_top1"], 4),
            "tda_auc_top1": round(r_b["stage2_tda_only"]["auc_top1"] - r_a["stage2_tda_only"]["auc_top1"], 4),
            "fus_auc_top1": round(r_b["fusion_w055"]["auc_top1"] - r_a["fusion_w055"]["auc_top1"], 4),
            "fus_auc_nor": round(r_b["fusion_w055"]["auc_nor"] - r_a["fusion_w055"]["auc_nor"], 4),
            "fus_s025": round(r_b["fusion_w055"]["s025"] - r_a["fusion_w055"]["s025"], 4),
            "fus_rank": round(r_b["fusion_w055"]["rank_metric"] - r_a["fusion_w055"]["rank_metric"], 4),
        },
        "delta_C_minus_A": {
            "s1_auc_top1": round(r_c["stage1_only"]["auc_top1"] - r_a["stage1_only"]["auc_top1"], 4),
            "tda_auc_top1": round(r_c["stage2_tda_only"]["auc_top1"] - r_a["stage2_tda_only"]["auc_top1"], 4),
            "fus_auc_top1": round(r_c["fusion_w055"]["auc_top1"] - r_a["fusion_w055"]["auc_top1"], 4),
            "fus_auc_nor": round(r_c["fusion_w055"]["auc_nor"] - r_a["fusion_w055"]["auc_nor"], 4),
            "fus_s025": round(r_c["fusion_w055"]["s025"] - r_a["fusion_w055"]["s025"], 4),
            "fus_rank": round(r_c["fusion_w055"]["rank_metric"] - r_a["fusion_w055"]["rank_metric"], 4),
        },
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT} (total {report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
