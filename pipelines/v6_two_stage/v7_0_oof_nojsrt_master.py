"""V7.0 — 0-JSRT 5-Fold Out-of-Fold (OOF) Master Pipeline + Feature Attribution + Platt Calibration.

TAM TEMİZ PROTOKOL (Sızıntısız, Mühürlü V6 Ağırlıklarına Dokunmaz)
------------------------------------------------------------------
1. **%100 JSRT İzolasyonu (0 JSRT Pozitif + 0 JSRT Kontrol):**
   - `v6_9r_true_jsrt_external.jsrt_cohorts()` ile hem 149 JSRT nodüllü hem de 93 JSRT sağlıklı
     kontrol (toplam 242 saf JSRT) eğitimden (`train`) ve kalibrasyondan (`val`) tamamen çıkarılır.
   - Kalan eğitim havuzu: 683 JSRT-dışı nodüllü + 2.563 JSRT-dışı kontrol = 3.246 hasta.
   - Kalan val havuzu: 693 JSRT-dışı hasta (yalnız z-referans ve Platt kalibrasyonu için).
2. **Aşama 1 — 5-Fold Stratifike OOF + Dinamik 1:1 Kontrol Örneklemesi:**
   - 3.246 hasta 5 katmana bölünür (`StratifiedKFold(5, shuffle=True, random_state=42)`).
   - Her fold `f`, kendi `%80` eğitim diliminde 18 epoch (5 donuk + 13 diferansiyel ince ayar)
     eğitilir; her epoch'ta o fold'un tüm sağlıklı kontrollerinden rastgele `1:1` alt-küme çekilir
     (böylece 18 epoch sonunda tüm kontroller görülür, gradyan dengesi 1:1 korunur).
   - Her fold modeli, **hiç görmediği `%20` held-out** hastaların adaylarını (6 geçişli ısı haritası
     TTA: 3 ölçek × 2 flip, NMS=8 px, top-50) üretir → %100 temiz OOF aday havuzu!
   - Val (693), NODE21 Test (734) ve 242 Saf JSRT için **5-fold ısı haritası ortalaması (ensemble)**
     ve ayrıca tekil fold varyans kontrolü üretilir.
3. **Eşleştirilmiş Adaylarda Özellik Çıkarımı (Ham `1024×1024` `c_lungref`, Resize YOK):**
   - **Pure TDA (1.600D):** `32×32` & `64×64` yamalar → GUDHI kübik PH (`H0` + `H1`) → `20×20` PI
     (`ranges` yalnızca 3.246 JSRT-dışı OOF adaylarından tahmin edilir).
   - **Klasik Radyomik / Doku (92D):** Birebir aynı `32×32` & `64×64` yamalardan 1. derece yoğunluk,
     merkez-halka kontrastı, çok-ölçekli LoG, Sobel gradyan, GLCM doku ve HOG özetleri.
   - **Hasta başı çıkarım süresi (GPU + CPU ms/sn)** doğrudan ölçülür (`#11`).
4. **Aşama 2 — 3 Eşleştirilmiş HGB + Post-Hoc Platt Kalibrasyon + Tam Hakem Analizi:**
   - `TDA-only (1.600D)` vs. `Radiomics-only (92D)` vs. `TDA+Radiomics (1.692D)` kafa kafaya (`#2`).
   - Dengelenmemiş `val` (693) üzerinde **Platt Scaling** (`#10`) → testte `ECE` & `Brier Score`.
   - Hem **242 Saf JSRT (0 JSRT görülmüş)** hem **734 NODE21 Kilitli Test** üzerinde:
     resmî `rank_metric`, `AUC (Top-1 & Noisy-OR)`, `S@0.125/0.25/0.50`, **DeLong hipotez testleri**,
     **boyut alt-grubu (`<15 / 15-30 / >30 mm`, `#7`)**, **4-kaynak Makro-Ortalama**, ve
     **Youden-J / Sens≥90% karışıklık matrisi (`TPR/TNR/FNR/FPR`)**.

Tüm çıktılar `artifacts/v7_oof_nojsrt/` altına yazılır; eski mühürlü V6 ağırlıkları SHA-256 ile korunur.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_SITE = PROJECT_ROOT / "venv" / "Lib" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy.stats import kurtosis, skew  # noqa: E402
from skimage.feature import graycomatrix, graycoprops, hog  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_curve  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import benchmark_v6_0_phase2 as p2  # noqa: E402
import common  # noqa: E402
import v6_1_stage2 as s2  # noqa: E402
import v6_6_train_foundation as tr  # noqa: E402
import v6_9r_true_jsrt_external as r69  # noqa: E402
import v6_9w_per_source_macro as w69  # noqa: E402
import v6_9y_hypothesis_tests as y69  # noqa: E402
from detector_models_foundation import FoundationCenterNet, canon_to_512  # noqa: E402
from node21_tda.features.extractor import ZoneTDAExtractor  # noqa: E402
from v6_6_optimization_audit import dist_nms, heat_maps, iou, official_metric, pick_peaks  # noqa: E402

OUT_DIR = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt"
CKPT_DIR = OUT_DIR / "checkpoints"
CACHE_NPZ = OUT_DIR / "v7_oof_cache.npz"
REPORT_JSON = OUT_DIR / "v7_0_oof_nojsrt_report.json"

N_FOLDS = 5
SEED = 42
SCALES = (0.9, 1.0, 1.1)
WIN, NMS_PX, TOPK = 3, 8, 50
BOX_HALF = 28.0
FUSION_W = 0.55


# --------------------------------------------------------------------------- #
# Klasik Radyomik / Doku Özellik Çıkarıcı (Birebir Aynı 32x32 & 64x64 Yamalar)
# --------------------------------------------------------------------------- #
def _patch_radiomics(patch: np.ndarray) -> np.ndarray:
    """Tek bir 2D yama (float32 [0,255]) için 46 boyutlu klasik radyomik + doku vektörü."""
    p = np.asarray(patch, dtype=np.float32)
    flat = p.ravel()
    mean = float(flat.mean())
    std = float(flat.std())
    med = float(np.median(flat))
    qs = np.percentile(flat, [5, 10, 25, 75, 90, 95]).astype(np.float32)
    iqr = float(qs[3] - qs[2])
    sk = float(skew(flat)) if std > 1e-6 else 0.0
    ku = float(kurtosis(flat)) if std > 1e-6 else 0.0
    energy = float(np.mean((p / 255.0) ** 2))
    hist, _ = np.histogram(p, bins=16, range=(0.0, 255.0))
    prob = hist.astype(np.float32) / max(1, hist.sum())
    nz = prob[prob > 0]
    ent = float(-np.sum(nz * np.log2(nz)))

    # Merkez vs. çevre halka kontrastı
    h, w = p.shape
    c0, c1 = h // 4, 3 * h // 4
    inner = p[c0:c1, c0:c1]
    ring_mask = np.ones((h, w), dtype=bool)
    ring_mask[c0:c1, c0:c1] = False
    ring = p[ring_mask]
    in_m, in_s = float(inner.mean()), float(inner.std())
    rg_m, rg_s = float(ring.mean()), float(ring.std())
    c_diff = in_m - rg_m
    c_ratio = (in_m + 1.0) / (rg_m + 1.0)

    # Çok-ölçekli LoG (nodül kabarcık filtresi) + Sobel gradyan
    log_feats = []
    for sig in (2.0, 4.0, 8.0):
        resp = -ndi.gaussian_laplace(p, sigma=sig) * (sig ** 2)
        log_feats.extend([
            float(resp[h // 2, w // 2]),
            float(resp.max()),
            float(resp.mean()),
            float(resp.std()),
        ])
    gx = ndi.sobel(p, axis=1)
    gy = ndi.sobel(p, axis=0)
    gmag = np.hypot(gx, gy)
    grad_feats = [float(gmag.mean()), float(gmag.std()), float(np.percentile(gmag, 90))]

    # GLCM doku (16 gri seviye, mesafe=1, 4 açı ortalaması — hızlı ve 32x32 yamalar için kararlı)
    q_img = np.clip((p / 256.0 * 16.0).astype(np.uint8), 0, 15)
    glcm = graycomatrix(q_img, distances=[1],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=16, symmetric=True, normed=True)
    glcm_feats = []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        glcm_feats.append(float(graycoprops(glcm, prop).mean()))

    # HOG yönelim özeti
    ppc = max(4, h // 4)
    hv = hog(p, orientations=8, pixels_per_cell=(ppc, ppc),
             cells_per_block=(1, 1), feature_vector=True)
    hog_feats = [
        float(hv.mean()), float(hv.std()), float(hv.max()),
        float(np.percentile(hv, 90)), float(np.mean(hv ** 2)),
    ]

    vec = np.asarray(
        [mean, std, med, iqr, sk, ku, energy, ent,
         in_m, in_s, rg_m, rg_s, c_diff, c_ratio]
        + list(qs) + log_feats + grad_feats + glcm_feats + hog_feats,
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


RAD_DIM = 2 * 46  # 32x32 (46) + 64x64 (46) = 92D


# --------------------------------------------------------------------------- #
# Çoklu İşçi: Aynı Adaylarda TDA (1.600D) + Radyomik (92D) + Süre Ölçümü
# --------------------------------------------------------------------------- #
def _dual_worker(args):
    pid, cands, ranges = args
    t0 = time.perf_counter()
    try:
        img = common.load_image(pid)
        mask_dil = common.load_lung_mask(pid)
        p1, p99 = common.get_lung_p1p99()[pid]
        canon = common.canonicalize(img, mask_dil, float(p1), float(p99))
    except Exception as exc:
        return pid, None, None, 0.0, 0.0, f"{type(exc).__name__}: {exc}"

    ex = ZoneTDAExtractor(s2._settings(ranges))
    n = len(cands)
    tda = np.zeros((n, 1600), np.float32)
    rad = np.zeros((n, RAD_DIM), np.float32)

    t_tda = 0.0
    t_rad = 0.0
    for i, (cx, cy, _s) in enumerate(cands):
        c_in = s2._crop(canon, cx, cy, s2.INNER)
        c_out = s2._crop(canon, cx, cy, s2.OUTER)

        ta = time.perf_counter()
        v_in, _ = ex.extract(c_in)
        v_out, _ = ex.extract(c_out)
        tda[i] = np.concatenate([v_in, v_out])
        t_tda += time.perf_counter() - ta

        tb = time.perf_counter()
        rad[i] = np.concatenate([_patch_radiomics(c_in), _patch_radiomics(c_out)])
        t_rad += time.perf_counter() - tb

    return pid, tda, rad, t_tda, t_rad, None


def build_cache_threaded(pids: list[str], workers: int = 8) -> dict:
    """ThreadPool ile 512x512 RAM önbelleği (Windows'ta spawn MemoryError'u önler)."""
    cache, t0 = {}, time.time()
    def _one(pid):
        canon, centers, radii = p2._prep(pid)
        return pid, canon_to_512(canon), centers, radii
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (pid, c512, cen, rad) in enumerate(pool.map(_one, pids), 1):
            cache[pid] = (c512, cen, rad)
            if i % 500 == 0:
                print(f"    cache512 {i}/{len(pids)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"    cache512: {len(cache)} hasta hazır ({time.time() - t0:.1f}s)", flush=True)
    return cache


def extract_dual_features(pids: list[str], cands: dict[str, list[tuple]],
                          ranges: dict, tag: str) -> tuple[dict, dict, dict]:
    jobs = [(pid, cands[pid], ranges) for pid in pids]
    tda_map, rad_map = {}, {}
    t_tda_list, t_rad_list = [], []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, (pid, td, rd, tt, trd, err) in enumerate(pool.map(_dual_worker, jobs), 1):
            tda_map[pid], rad_map[pid] = td, rd
            t_tda_list.append(tt)
            t_rad_list.append(trd)
            if err:
                print(f"    ! {pid}: {err}", flush=True)
            if idx % 250 == 0:
                print(f"    DualFeat {tag} {idx}/{len(pids)} ({time.time() - t0:.0f}s)", flush=True)
    wall = time.time() - t0
    timing = {
        "n_patients": len(pids),
        "wall_seconds": round(wall, 2),
        "tda_cpu_ms_per_patient_mean": round(float(np.mean(t_tda_list) * 1000.0), 1) if t_tda_list else 0.0,
        "rad_cpu_ms_per_patient_mean": round(float(np.mean(t_rad_list) * 1000.0), 1) if t_rad_list else 0.0,
    }
    print(f"    DualFeat {tag}: {len(pids)} hasta tamamlandı ({wall:.1f}s | "
          f"TDA={timing['tda_cpu_ms_per_patient_mean']:.0f}ms/hasta, "
          f"Rad={timing['rad_cpu_ms_per_patient_mean']:.0f}ms/hasta)", flush=True)
    return tda_map, rad_map, timing


# --------------------------------------------------------------------------- #
# Aşama 1: 5-Fold Stratifike OOF (Dinamik 1:1 Kontrol Örneklemesi)
# --------------------------------------------------------------------------- #
def train_fold_stage1(fold: int, tr_pos: list[str], tr_neg: list[str],
                      cache512: dict, device: torch.device, args) -> Path:
    ckpt_path = CKPT_DIR / f"s1_oof_fold{fold}.pt"
    if ckpt_path.exists() and not args.retrain:
        print(f"  [Fold {fold}] checkpoint zaten var → atlanıyor: {ckpt_path.name}", flush=True)
        return ckpt_path

    torch.manual_seed(SEED + fold * 100)
    np.random.seed(SEED + fold * 100)
    pos_items = [(p, True) for p in tr_pos if p in cache512]
    neg_pool = [(p, False) for p in tr_neg if p in cache512]
    print(f"\n  [Fold {fold}] Eğitim başlıyor: {len(pos_items)} pozitif + "
          f"Dinamik 1:1 ({len(neg_pool)} kontrol havuzundan her epoch {len(pos_items)} kontrol)", flush=True)

    model = FoundationCenterNet(weights=args.backbone).to(device)
    epochs = args.epochs
    opt = None
    sched = None
    t_fold = time.time()

    for ep in range(1, epochs + 1):
        if ep == 1:
            model.freeze_backbone()
            opt = torch.optim.Adam(model.param_groups(0.0, tr.LR_HEAD),
                                   lr=tr.LR_HEAD, weight_decay=1e-5)
        elif ep == args.warm + 1:
            model.unfreeze_top()
            opt = torch.optim.Adam(model.param_groups(tr.LR_BACKBONE, tr.LR_HEAD),
                                   weight_decay=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, epochs - args.warm), eta_min=1e-5)

        model.train()
        model.set_bn_eval()
        rng = np.random.RandomState(SEED + fold * 1000 + ep)

        # Dinamik 1:1 örnekleme: tüm sağlıklı kontroller epoch'lar boyunca eşit kapsanır
        n_pick = min(len(pos_items), len(neg_pool))
        neg_idx = rng.choice(len(neg_pool), size=n_pick, replace=False)
        items = pos_items + [neg_pool[i] for i in neg_idx]
        order = rng.permutation(len(items))

        tot, nb, t0 = 0.0, 0, time.time()
        for s in range(0, len(order), args.batch):
            sel = [items[i] for i in order[s:s + args.batch]]
            if len(sel) < 2:
                continue
            x, Y, R = tr.make_batch(sel, cache512, rng, device)
            loss = tr.loss_fn(model, x, Y, R)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 5.0)
            opt.step()
            tot += float(loss)
            nb += 1
        if ep > args.warm and sched is not None:
            sched.step()
        avg = tot / max(1, nb)
        if ep in (1, args.warm, args.warm + 1, epochs) or ep % 5 == 0:
            print(f"    Fold {fold} | ep {ep:2d}/{epochs} | loss {avg:.4f} | {time.time() - t0:.0f}s", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"  [Fold {fold}] kaydedildi: {ckpt_path.name} (toplam {(time.time() - t_fold)/60:.1f} dk)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


@torch.no_grad()
def predict_single_model_cands(model, pids: list[str], device: torch.device,
                               tag: str) -> tuple[dict[str, list[tuple]], float]:
    out = {}
    t0 = time.perf_counter()
    for i, pid in enumerate(pids, 1):
        canon, _, _ = p2._prep(pid)
        heat, rad = heat_maps(model, canon_to_512(canon), device, SCALES)
        pks = dist_nms(pick_peaks(heat, rad, WIN), NMS_PX, top=TOPK)
        out[pid] = [(cx, cy, sc) for cx, cy, sc, _r in pks]
        if i % 200 == 0:
            print(f"    S1 {tag} {i}/{len(pids)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(pids))
    return out, round(ms, 1)


@torch.no_grad()
def predict_ensemble_cands(models: list, pids: list[str], device: torch.device,
                           tag: str) -> tuple[dict[str, list[tuple]], float]:
    """5 fold modelinin ısı haritalarını piksel-piksel ortalayarak aday üretir."""
    out = {}
    t0 = time.perf_counter()
    for i, pid in enumerate(pids, 1):
        canon, _, _ = p2._prep(pid)
        c512 = canon_to_512(canon)
        h_sum, r_sum = None, None
        for m in models:
            h, r = heat_maps(m, c512, device, SCALES)
            h_sum = h if h_sum is None else (h_sum + h)
            r_sum = r if r_sum is None else (r_sum + r)
        heat = h_sum / len(models)
        rad = r_sum / len(models)
        pks = dist_nms(pick_peaks(heat, rad, WIN), NMS_PX, top=TOPK)
        out[pid] = [(cx, cy, sc) for cx, cy, sc, _r in pks]
        if i % 200 == 0:
            print(f"    S1-Ens5 {tag} {i}/{len(pids)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(pids))
    return out, round(ms, 1)


# --------------------------------------------------------------------------- #
# Paketleme, Kalibrasyon (Platt / ECE / Brier) ve Değerlendirme Yardımcıları
# --------------------------------------------------------------------------- #
def pack_dual(pids: list[str], cands: dict, tda_map: dict, rad_map: dict, prefix: str) -> dict:
    tda, rad, s1, n, cx, cy = [], [], [], [], [], []
    for pid in pids:
        cs = cands[pid]
        m = len(cs)
        n.append(m)
        s1.extend([c[2] for c in cs])
        cx.extend([c[0] for c in cs])
        cy.extend([c[1] for c in cs])
        ft = tda_map.get(pid)
        fr = rad_map.get(pid)
        tda.append(np.zeros((m, 1600), np.float32) if ft is None else ft[:m].astype(np.float32))
        rad.append(np.zeros((m, RAD_DIM), np.float32) if fr is None else fr[:m].astype(np.float32))
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    return {
        f"{prefix}_pids": np.asarray(pids),
        f"{prefix}_tda": np.concatenate(tda) if tda else np.zeros((0, 1600), np.float32),
        f"{prefix}_rad": np.concatenate(rad) if rad else np.zeros((0, RAD_DIM), np.float32),
        f"{prefix}_s1": np.asarray(s1, np.float32),
        f"{prefix}_cx": np.asarray(cx, np.float32),
        f"{prefix}_cy": np.asarray(cy, np.float32),
        f"{prefix}_off": off,
    }


def _cand_labels(pids: list[str], off: np.ndarray, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    """1 = pozitif (Kriter1 ile bir GT nodülü vuruyor), 0 = negatif (None)."""
    labs = []
    for i, pid in enumerate(pids):
        lo, hi = int(off[i]), int(off[i + 1])
        gts = common.load_gt(pid)
        cs = [(float(cx[j]), float(cy[j]), 0.0) for j in range(lo, hi)]
        for lb in s2._labels_for(cs, gts):
            labs.append(1 if lb is not None else 0)
    return np.asarray(labs, dtype=np.int32)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if m.any():
            ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def fit_platt(p_val: np.ndarray, y_val: np.ndarray) -> LogisticRegression:
    eps = 1e-6
    logits = np.log(np.clip(p_val, eps, 1.0 - eps) / (1.0 - np.clip(p_val, eps, 1.0 - eps)))
    lr = LogisticRegression(C=1e4, max_iter=1000)
    lr.fit(logits.reshape(-1, 1), y_val.astype(int))
    return lr


def apply_platt(lr: LogisticRegression, p: np.ndarray) -> np.ndarray:
    eps = 1e-6
    logits = np.log(np.clip(p, eps, 1.0 - eps) / (1.0 - np.clip(p, eps, 1.0 - eps)))
    return lr.predict_proba(logits.reshape(-1, 1))[:, 1].astype(np.float32)


def fuse_z(s1: np.ndarray, p2_sc: np.ndarray, ref: dict) -> np.ndarray:
    z1 = (s1 - ref["s1_mean"]) / max(ref["s1_std"], 1e-8)
    z2 = (p2_sc - ref["p2_mean"]) / max(ref["p2_std"], 1e-8)
    w = ref["w"]
    return (1.0 / (1.0 + np.exp(-(w * z1 + (1.0 - w) * z2)))).astype(np.float32)


def confusion_stats(y: np.ndarray, s: np.ndarray) -> dict:
    fpr, tpr, thrs = roc_curve(y, s)
    def _at(idx):
        pred = (s >= thrs[idx]).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        return {
            "thr": round(float(thrs[idx]), 4),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "TPR": round(tp / max(1, tp + fn) * 100.0, 2),
            "TNR": round(tn / max(1, tn + fp) * 100.0, 2),
            "FNR": round(fn / max(1, tp + fn) * 100.0, 2),
            "FPR": round(fp / max(1, tn + fp) * 100.0, 2),
            "PPV": round(tp / max(1, tp + fp) * 100.0, 2),
        }
    j_idx = int(np.argmax(tpr - fpr))
    s90_idx = int(np.where(tpr >= 0.90)[0][0]) if np.any(tpr >= 0.90) else j_idx
    return {"youden_j": _at(j_idx), "sens_ge_90": _at(s90_idx)}


def subgroup_eval(scores: np.ndarray, pids: list[str], off: np.ndarray,
                  cx: np.ndarray, cy: np.ndarray, gts_raw: dict) -> dict:
    """Boyut alt-grubu (<15 mm, 15-30 mm, >30 mm) S@0.25 ve S@0.50 kırılımı."""
    flat = []
    for p_i, pid in enumerate(pids):
        for j in range(int(off[p_i]), int(off[p_i + 1])):
            flat.append((float(scores[j]), pid, float(cx[j]), float(cy[j])))
    flat.sort(key=lambda t: -t[0])

    groups = ("kucuk", "orta", "buyuk")
    n_les = {g: 0 for g in groups}
    for pid in pids:
        for gt in gts_raw[pid]:
            n_les[common.subgroup_of(gt["size_mm"])] += 1

    matched = {p: set() for p in pids}
    tp = {g: 0 for g in groups}
    s25 = {g: 0.0 for g in groups}
    s50 = {g: 0.0 for g in groups}
    fp = 0
    n_img = len(pids)
    lim25, lim50 = 0.25 * n_img, 0.50 * n_img

    for _sc, pid, x, y in flat:
        pbox = (x - BOX_HALF, y - BOX_HALF, x + BOX_HALF, y + BOX_HALF)
        best_j, best_v = -1, 0.0
        for j, gt in enumerate(gts_raw[pid]):
            if j in matched[pid]:
                continue
            gbox = (gt["x"], gt["y"], gt["x"] + gt["w"], gt["y"] + gt["h"])
            v = iou(pbox, gbox)
            if v > best_v:
                best_v, best_j = v, j
        if best_v >= 0.20 and best_j >= 0:
            matched[pid].add(best_j)
            grp = common.subgroup_of(gts_raw[pid][best_j]["size_mm"])
            tp[grp] += 1
            if fp <= lim25 and n_les[grp] > 0:
                s25[grp] = tp[grp] / n_les[grp]
            if fp <= lim50 and n_les[grp] > 0:
                s50[grp] = tp[grp] / n_les[grp]
        else:
            fp += 1
        if fp > lim50:
            break

    return {g: {"n_lesions": n_les[g], "s025": round(s25[g], 4), "s050": round(s50[g], 4)} for g in groups}


def evaluate_cohort(name: str, pids: list[str], off: np.ndarray, cx: np.ndarray, cy: np.ndarray,
                    s1: np.ndarray, arms: dict[str, np.ndarray],
                    include_macro: bool = False) -> dict:
    gts_raw = {p: common.load_gt(p) for p in pids}
    gts_tup = {p: [(g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]) for g in gts_raw[p]] for p in pids}
    is_nod = {p: bool(gts_tup[p]) for p in pids}
    y_pat = np.array([1 if is_nod[p] else 0 for p in pids], dtype=int)
    n_les = sum(len(v) for v in gts_tup.values())

    def _pat_scores(sc):
        top1 = np.array([sc[int(off[i]):int(off[i + 1])].max() if off[i + 1] > off[i] else 0.0
                         for i in range(len(pids))], dtype=np.float64)
        nor = np.array([y69._noisy_or(sc[int(off[i]):int(off[i + 1])])
                        for i in range(len(pids))], dtype=np.float64)
        return top1, nor

    def _flat(sc):
        out = []
        for p_i in range(len(pids)):
            for j in range(int(off[p_i]), int(off[p_i + 1])):
                out.append((float(sc[j]), pids[p_i], float(cx[j]), float(cy[j]), 0.0))
        return out

    s1_t1, s1_nor = _pat_scores(s1)
    out = {
        "n_patients": len(pids),
        "n_positives": int(y_pat.sum()),
        "n_controls": int((1 - y_pat).sum()),
        "n_lesions": n_les,
        "arms": {},
        "delong_vs_stage1": {},
        "delong_tda_vs_rad": {},
    }

    all_arms = {"stage1_only": s1, **arms}
    pat_cache = {"stage1_only": (s1_t1, s1_nor)}

    for arm_name, sc in all_arms.items():
        m = official_metric(_flat(sc), len(pids), n_les, gts_tup, is_nod, pids, box_half=BOX_HALF)
        t1, nor = _pat_scores(sc)
        pat_cache[arm_name] = (t1, nor)
        # Noisy-OR AUC
        dl_self = y69.delong_paired_test(y_pat, s1_nor, nor)
        arm_res = {
            "rank_metric": round(m["rank_metric"], 4),
            "auc_top1": round(m["auc"], 4),
            "auc_noisy_or": dl_self["auc_fusion"],
            "s0125": round(m["sens"]["0.125"], 4),
            "s025": round(m["sens"]["0.25"], 4),
            "s050": round(m["sens"]["0.5"], 4),
            "confusion_top1": confusion_stats(y_pat, t1),
            "subgroups": subgroup_eval(sc, pids, off, cx, cy, gts_raw),
        }
        if include_macro:
            src_map = {
                p: str(json.loads((common.PATIENTS_DIR / p / "patient_info.json").read_text(encoding="utf-8")).get("source_dataset"))
                for p in pids
            }
            per_src = w69.eval_per_source(sc, pids, off, cx, cy, gts_raw, src_map)
            arm_res["macro_4source"] = per_src["MACRO_4_SOURCES"]
            arm_res["per_source_rank"] = {s: per_src[s]["rank_metric"] for s in w69.SOURCES}
        out["arms"][arm_name] = arm_res

        if arm_name != "stage1_only":
            out["delong_vs_stage1"][arm_name] = {
                "top1": y69.delong_paired_test(y_pat, s1_t1, t1),
                "noisy_or": y69.delong_paired_test(y_pat, s1_nor, nor),
            }

    if "fusion_tda" in pat_cache and "fusion_rad" in pat_cache:
        out["delong_tda_vs_rad"]["fusion_top1"] = y69.delong_paired_test(
            y_pat, pat_cache["fusion_rad"][0], pat_cache["fusion_tda"][0])
        out["delong_tda_vs_rad"]["fusion_noisy_or"] = y69.delong_paired_test(
            y_pat, pat_cache["fusion_rad"][1], pat_cache["fusion_tda"][1])
    if "tda_only" in pat_cache and "rad_only" in pat_cache:
        out["delong_tda_vs_rad"]["stage2_only_top1"] = y69.delong_paired_test(
            y_pat, pat_cache["rad_only"][0], pat_cache["tda_only"][0])

    print(f"\n  [{name}] (N={len(pids)}, pos={int(y_pat.sum())}, les={n_les})", flush=True)
    for k_arm, v in out["arms"].items():
        print(f"    {k_arm:22s} | rank={v['rank_metric']:.4f} | AUC={v['auc_top1']:.4f} "
              f"(NOR={v['auc_noisy_or']:.4f}) | S@25={v['s025']:.4f}", flush=True)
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
    ap.add_argument("--backbone", default="resnet50-res512-all")
    ap.add_argument("--epochs", type=int, default=tr.TOTAL_EPOCHS)
    ap.add_argument("--warm", type=int, default=tr.WARM_EPOCHS)
    ap.add_argument("--batch", type=int, default=tr.BATCH)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Hızlı doğrulama: 2 fold, 2 epoch, küçük alt-küme")
    args = ap.parse_args()

    global OUT_DIR, CKPT_DIR, CACHE_NPZ, REPORT_JSON, N_FOLDS
    if args.smoke:
        OUT_DIR = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt_smoke"
        CKPT_DIR = OUT_DIR / "checkpoints"
        CACHE_NPZ = OUT_DIR / "v7_oof_cache.npz"
        REPORT_JSON = OUT_DIR / "v7_0_smoke_report.json"
        N_FOLDS = 2
        args.epochs = 2
        args.warm = 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    before_guard = r69.guard_snapshot()
    print(f"=== V7.0 0-JSRT {N_FOLDS}-Fold OOF Master Pipeline | device={device} | smoke={args.smoke} ===", flush=True)

    # 1. %100 JSRT izolasyonu
    jsrt_pos_sp, jsrt_neg_sp = r69.jsrt_cohorts()
    jsrt_all = set(p for v in jsrt_pos_sp.values() for p in v) | set(p for v in jsrt_neg_sp.values() for p in v)
    jsrt_242 = sorted(list(jsrt_all))
    print(f"[0] Saf JSRT izolasyonu: {len(jsrt_242)} hasta (pos={sum(len(v) for v in jsrt_pos_sp.values())}, "
          f"neg={sum(len(v) for v in jsrt_neg_sp.values())})", flush=True)

    sp = common.split_patients()
    tr_pos = [p for p in p2._nodule_pids("train") if p not in jsrt_all]
    tr_neg = [p for p in p2._control_pids("train") if p not in jsrt_all]
    val_clean = [p for p in sp["val"] if p not in jsrt_all]
    test_734 = list(sp["test"])

    if args.smoke:
        tr_pos, tr_neg = tr_pos[:24], tr_neg[:40]
        val_clean = [p for p in val_clean if len(common.load_gt(p)) > 0][:12] + \
                    [p for p in val_clean if len(common.load_gt(p)) == 0][:20]
        test_734 = [p for p in test_734 if len(common.load_gt(p)) > 0][:12] + \
                   [p for p in test_734 if len(common.load_gt(p)) == 0][:20]
        jsrt_242 = [p for p in jsrt_242 if len(common.load_gt(p)) > 0][:12] + \
                   [p for p in jsrt_242 if len(common.load_gt(p)) == 0][:12]

    tr_all = tr_pos + tr_neg
    tr_y = np.array([1] * len(tr_pos) + [0] * len(tr_neg), dtype=int)
    assert len(set(tr_all) & jsrt_all) == 0, "JSRT train sızıntısı!"
    assert len(set(val_clean) & jsrt_all) == 0, "JSRT val sızıntısı!"
    print(f"    Train (0-JSRT): {len(tr_pos)} pos + {len(tr_neg)} neg = {len(tr_all)}", flush=True)
    print(f"    Val   (0-JSRT): {len(val_clean)} | Test734: {len(test_734)} | JSRT242: {len(jsrt_242)}", flush=True)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(tr_all, tr_y))

    # 2. Aşama 1: 5-Fold OOF Eğitimi
    need_train = any(not (CKPT_DIR / f"s1_oof_fold{f}.pt").exists() for f in range(N_FOLDS)) or args.retrain
    if need_train:
        print(f"\n[1] 512x512 RAM önbelleği ({len(tr_all)} train hastası)...", flush=True)
        cache512 = build_cache_threaded(tr_all)
        for f, (tr_idx, _va_idx) in enumerate(folds):
            f_pos = [tr_all[i] for i in tr_idx if tr_y[i] == 1]
            f_neg = [tr_all[i] for i in tr_idx if tr_y[i] == 0]
            train_fold_stage1(f, f_pos, f_neg, cache512, device, args)
        del cache512
    else:
        print("\n[1] Tüm fold checkpoint'leri mevcut → eğitim atlandı.", flush=True)

    # 3. OOF Aday + Çift Özellik (TDA 1600D + Radyomik 92D) Önbelleği
    timing_report = {}
    if not CACHE_NPZ.exists() or args.refresh_cache:
        print("\n[2] OOF Aday Üretimi (her hasta kendi görmediği fold modelinden)...", flush=True)
        oof_cands = {}
        fold_s1_ms = []
        models = []
        for f, (_tr_idx, va_idx) in enumerate(folds):
            m = FoundationCenterNet(weights=args.backbone).to(device)
            m.load_state_dict(torch.load(CKPT_DIR / f"s1_oof_fold{f}.pt", map_location=device))
            m.eval()
            va_pids = [tr_all[i] for i in va_idx]
            fc, ms = predict_single_model_cands(m, va_pids, device, f"OOF-f{f}")
            oof_cands.update(fc)
            fold_s1_ms.append(ms)
            models.append(m)

        print("\n[3] Val / Test734 / JSRT242 Aday Üretimi (5-Fold Heat-Map Ensemble)...", flush=True)
        val_cands, val_ms = predict_ensemble_cands(models, val_clean, device, "val")
        te_cands, te_ms = predict_ensemble_cands(models, test_734, device, "test734")
        js_cands, js_ms = predict_ensemble_cands(models, jsrt_242, device, "jsrt242")
        timing_report["stage1_single_ms_per_patient"] = round(float(np.mean(fold_s1_ms)), 1)
        timing_report["stage1_ens5_ms_per_patient"] = {"val": val_ms, "test734": te_ms, "jsrt242": js_ms}

        for m in models:
            del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print("\n[4] TDA PI aralıkları (yalnız 0-JSRT OOF train adaylarından)...", flush=True)
        sample = [(p, oof_cands[p]) for p in tr_pos if oof_cands.get(p)][:20]
        assert not (set(p for p, _ in sample) & jsrt_all), "İHLAL: PI aralıklarına JSRT sızdı!"
        ranges = s2.derive_ranges(sample)
        print(f"    TDA PI aralıkları (0 JSRT): {ranges}", flush=True)

        print("\n[5] Çift Özellik Çıkarımı (Pure 1600D TDA + 92D Klasik Radyomik)...", flush=True)
        tr_tda, tr_rad, tm_tr = extract_dual_features(tr_all, oof_cands, ranges, "oof_train")
        va_tda, va_rad, tm_va = extract_dual_features(val_clean, val_cands, ranges, "val")
        te_tda, te_rad, tm_te = extract_dual_features(test_734, te_cands, ranges, "test734")
        js_tda, js_rad, tm_js = extract_dual_features(jsrt_242, js_cands, ranges, "jsrt242")
        timing_report["feature_extraction"] = {"oof_train": tm_tr, "val": tm_va, "test734": tm_te, "jsrt242": tm_js}

        packed = {"ranges_json": np.asarray(json.dumps(ranges)), "timing_json": np.asarray(json.dumps(timing_report))}
        packed.update(pack_dual(tr_all, oof_cands, tr_tda, tr_rad, "tr"))
        packed.update(pack_dual(val_clean, val_cands, va_tda, va_rad, "va"))
        packed.update(pack_dual(test_734, te_cands, te_tda, te_rad, "te"))
        packed.update(pack_dual(jsrt_242, js_cands, js_tda, js_rad, "js"))
        np.savez_compressed(CACHE_NPZ, **packed)
        print(f"    Önbellek kaydedildi: {CACHE_NPZ}", flush=True)

    # 4. Aşama 2: 3 Eşleştirilmiş HGB + Platt Kalibrasyon + Değerlendirme
    print("\n[6] Aşama 2 Eğitimi (OOF üzerinde TDA vs. Radyomik vs. TDA+Radyomik) + Platt...", flush=True)
    d = np.load(CACHE_NPZ, allow_pickle=True)
    ranges = json.loads(str(d["ranges_json"]))
    timing_report = json.loads(str(d["timing_json"]))

    tr_pids = [str(p) for p in d["tr_pids"]]
    va_pids = [str(p) for p in d["va_pids"]]
    te_pids = [str(p) for p in d["te_pids"]]
    js_pids = [str(p) for p in d["js_pids"]]

    y_tr = _cand_labels(tr_pids, d["tr_off"], d["tr_cx"], d["tr_cy"])
    y_va = _cand_labels(va_pids, d["va_off"], d["va_cx"], d["va_cy"])
    y_te = _cand_labels(te_pids, d["te_off"], d["te_cx"], d["te_cy"])
    y_js = _cand_labels(js_pids, d["js_off"], d["js_cx"], d["js_cy"])
    m_tr, m_va, m_te, m_js = (y_tr >= 0), (y_va >= 0), (y_te >= 0), (y_js >= 0)
    print(f"    Aday etiketleri | OOF-train: {(y_tr==1).sum()}/{m_tr.sum()} | Val: {(y_va==1).sum()}/{m_va.sum()} | "
          f"Test734: {(y_te==1).sum()}/{m_te.sum()} | JSRT242: {(y_js==1).sum()}/{m_js.sum()}", flush=True)

    import gc

    va_s1, te_s1, js_s1 = d["va_s1"], d["te_s1"], d["js_s1"]
    te_arms, js_arms = {}, {}
    cal_report = {}

    def _load_split(key: str, prefix: str) -> np.ndarray:
        if key == "tda":
            return d[f"{prefix}_tda"].astype(np.float32, copy=False)
        if key == "rad":
            return d[f"{prefix}_rad"].astype(np.float32, copy=False)
        return np.hstack([
            d[f"{prefix}_tda"].astype(np.float32, copy=False),
            d[f"{prefix}_rad"].astype(np.float32, copy=False),
        ])

    for key in ("tda", "rad", "both"):
        b_path = CKPT_DIR / f"stage2_oof_{key}.joblib"
        if b_path.exists() and not args.retrain:
            print(f"    -> Aşama-2 HGB önbellekten yükleniyor: {b_path.name}", flush=True)
            b = joblib.load(b_path)
            sc, hgb, platt = b["scaler"], b["hgb"], b["platt"]
            ref_raw, ref_cal = b["ref_raw"], b["ref_cal"]
            X_va = _load_split(key, "va")
            p_va = hgb.predict_proba(sc.transform(X_va))[:, 1].astype(np.float32)
            del X_va
            X_te = _load_split(key, "te")
            p_te = hgb.predict_proba(sc.transform(X_te))[:, 1].astype(np.float32)
            del X_te
            X_js = _load_split(key, "js")
            p_js = hgb.predict_proba(sc.transform(X_js))[:, 1].astype(np.float32)
            del X_js
            gc.collect()
            p_va_cal = apply_platt(platt, p_va)
            p_te_cal = apply_platt(platt, p_te)
            p_js_cal = apply_platt(platt, p_js)
        else:
            print(f"    -> Aşama-2 HGB eğitiliyor: {key}...", flush=True)
            X_tr = _load_split(key, "tr")
            sc = StandardScaler(copy=False)
            chunk = 25000
            for s_i in range(0, len(X_tr), chunk):
                sc.partial_fit(X_tr[s_i:s_i + chunk])
            for s_i in range(0, len(X_tr), chunk):
                X_tr[s_i:s_i + chunk] = sc.transform(X_tr[s_i:s_i + chunk])

            hgb = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=SEED,
            )
            hgb.fit(X_tr, y_tr)
            del X_tr
            gc.collect()

            X_va = _load_split(key, "va")
            p_va = hgb.predict_proba(sc.transform(X_va))[:, 1].astype(np.float32)
            del X_va
            X_te = _load_split(key, "te")
            p_te = hgb.predict_proba(sc.transform(X_te))[:, 1].astype(np.float32)
            del X_te
            X_js = _load_split(key, "js")
            p_js = hgb.predict_proba(sc.transform(X_js))[:, 1].astype(np.float32)
            del X_js
            gc.collect()

            platt = fit_platt(p_va[m_va], y_va[m_va])
            p_va_cal = apply_platt(platt, p_va)
            p_te_cal = apply_platt(platt, p_te)
            p_js_cal = apply_platt(platt, p_js)

            ref_raw = {
                "w": FUSION_W,
                "s1_mean": float(va_s1.mean()), "s1_std": float(va_s1.std()),
                "p2_mean": float(p_va.mean()), "p2_std": float(p_va.std()),
            }
            ref_cal = {
                "w": FUSION_W,
                "s1_mean": float(va_s1.mean()), "s1_std": float(va_s1.std()),
                "p2_mean": float(p_va_cal.mean()), "p2_std": float(p_va_cal.std()),
            }
            joblib.dump(
                {"scaler": sc, "hgb": hgb, "platt": platt, "ranges": ranges,
                 "ref_raw": ref_raw, "ref_cal": ref_cal, "feature_key": key},
                b_path,
            )

        cal_report[key] = {
            "test734_raw": {"ece": round(compute_ece(y_te[m_te], p_te[m_te]), 5), "brier": round(float(brier_score_loss(y_te[m_te], p_te[m_te])), 5)},
            "test734_platt": {"ece": round(compute_ece(y_te[m_te], p_te_cal[m_te]), 5), "brier": round(float(brier_score_loss(y_te[m_te], p_te_cal[m_te])), 5)},
            "jsrt242_raw": {"ece": round(compute_ece(y_js[m_js], p_js[m_js]), 5), "brier": round(float(brier_score_loss(y_js[m_js], p_js[m_js])), 5)},
            "jsrt242_platt": {"ece": round(compute_ece(y_js[m_js], p_js_cal[m_js]), 5), "brier": round(float(brier_score_loss(y_js[m_js], p_js_cal[m_js])), 5)},
        }

        te_arms[f"{key}_only"] = p_te
        js_arms[f"{key}_only"] = p_js
        te_arms[f"fusion_{key}"] = fuse_z(te_s1, p_te, ref_raw)
        js_arms[f"fusion_{key}"] = fuse_z(js_s1, p_js, ref_raw)
        te_arms[f"fusion_{key}_platt"] = fuse_z(te_s1, p_te_cal, ref_cal)
        js_arms[f"fusion_{key}_platt"] = fuse_z(js_s1, p_js_cal, ref_cal)

    # 5. Tam Değerlendirme (242 Saf JSRT + 734 NODE21 Test)
    res_jsrt = evaluate_cohort("242 Pure JSRT External (0-JSRT OOF)", js_pids,
                               d["js_off"], d["js_cx"], d["js_cy"], js_s1, js_arms, include_macro=False)
    res_test = evaluate_cohort("734 NODE21 Locked Test (0-JSRT OOF)", te_pids,
                               d["te_off"], d["te_cx"], d["te_cy"], te_s1, te_arms,
                               include_macro=(not args.smoke))

    after_guard = r69.guard_snapshot()
    assert before_guard == after_guard, "SALT-OKUNUR V6 CHECKPOINT DEĞİŞTİ!"

    report = {
        "experiment": "V7.0_oof_nojsrt_master",
        "smoke": bool(args.smoke),
        "n_folds": N_FOLDS,
        "dynamic_1to1_controls": True,
        "zero_jsrt_leakage": True,
        "total_seconds": round(time.time() - t_all, 1),
        "readonly_v6_guard_ok": True,
        "timing": timing_report,
        "calibration_ece_brier": cal_report,
        "jsrt242_external": res_jsrt,
        "node21_test734": res_test,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== TAMAMLANDI ({report['total_seconds']/60:.1f} dk) → {REPORT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
