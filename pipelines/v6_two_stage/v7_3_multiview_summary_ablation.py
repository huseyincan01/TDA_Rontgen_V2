"""V7.3 — Çoklu-Görünüm Gradyan Filtrasyonu (Multi-View) + Topolojik Özet İstatistikleri Ablasyonu.

Mevcut `V7.2` (`PI 1600D + Morse 36D`, border=255, 0-JSRT 5-fold OOF) adayları üzerinde
HİÇBİR Aşama-1 yeniden eğitimi yapmadan 3 yeni kolu `V7.2` referansına karşı kıyaslar:
  - Ref  `V7.2`:        PI (1600) + Morse (36) = 1.636D
  - Arm A `+stats`:     V7.2 + Yoğunluk PH Özet İstatistikleri (24D) = 1.660D
  - Arm B `+grad_stat`: Arm A + Gauss Gradyan Filtrasyonu PH Özetleri (24D) = 1.684D
  - Arm C `+grad_pi`:   Arm B + Kompakt 10×10 Gradyan Persistence Images (400D) = 2.084D

Karar kuralı: Tüm kollar önce `val693` üzerinde değerlendirilir; ardından `734 NODE21` ve
`242 Saf JSRT` üzerinde eşleştirilmiş DeLong testleriyle raporlanır.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_SITE = PROJECT_ROOT / "venv" / "Lib" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import gudhi  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_selection import VarianceThreshold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import common  # noqa: E402
import v6_1_stage2 as s2  # noqa: E402
import v6_9y_hypothesis_tests as y69  # noqa: E402
import v7_0_oof_nojsrt_master as v70  # noqa: E402

OUT_DIR = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt"
CKPT_DIR = OUT_DIR / "checkpoints"
CACHE_V70 = OUT_DIR / "v7_oof_cache.npz"
CACHE_V71 = OUT_DIR / "v7_1_tda_fixed_cache.npz"
CACHE_MORSE = OUT_DIR / "v7_2_morse_cache.npz"
CACHE_V73 = OUT_DIR / "v7_3_multiview_cache.npz"
REPORT_V73 = OUT_DIR / "v7_3_multiview_summary_report.json"

SEED = 42
GRAD_GRID = 10
GRAD_PI_SIGMA = 0.8
STATS_PER_DIAG = 6  # total_pers, pers_entropy, top1, top2, top3, n_gt_5
STATS_PER_SCALE = 2 * STATS_PER_DIAG  # 12 (H0 + H1)
INT_STATS_DIM = 2 * STATS_PER_SCALE  # 24
GRAD_STATS_DIM = 2 * STATS_PER_SCALE  # 24
GRAD_PI_DIM = 2 * 2 * GRAD_GRID * GRAD_GRID  # 400


def _finite_pers(intervals: np.ndarray) -> np.ndarray:
    if len(intervals) == 0:
        return np.empty((0, 2), dtype=np.float64)
    fin = intervals[np.isfinite(intervals[:, 1])]
    if len(fin) == 0:
        return np.empty((0, 2), dtype=np.float64)
    p = fin[:, 1] - fin[:, 0]
    m = p > 0
    if not np.any(m):
        return np.empty((0, 2), dtype=np.float64)
    return np.column_stack([fin[m, 0], p[m]])


def _diag_summary(bp: np.ndarray) -> np.ndarray:
    """(birth, pers) dizisinden 6 skaler özet: total_pers, entropy, top1, top2, top3, n_gt_5."""
    if len(bp) == 0:
        return np.zeros(STATS_PER_DIAG, dtype=np.float32)
    pers = bp[:, 1]
    total = float(pers.sum())
    if total > 0:
        probs = pers / total
        ent = float(-np.sum(probs * np.log(probs + 1e-12)))
    else:
        ent = 0.0
    if len(pers) >= 3:
        top3 = np.sort(pers)[-3:][::-1]
        t1, t2, t3 = float(top3[0]), float(top3[1]), float(top3[2])
    else:
        s = np.sort(pers)[::-1]
        t1 = float(s[0]) if len(s) > 0 else 0.0
        t2 = float(s[1]) if len(s) > 1 else 0.0
        t3 = float(s[2]) if len(s) > 2 else 0.0
    n_gt5 = float((pers >= 5.0).sum())
    return np.asarray([total, ent, t1, t2, t3, n_gt5], dtype=np.float32)


def _rasterize_pi(bp: np.ndarray, br: tuple[float, float], pr: tuple[float, float],
                  grid: int = GRAD_GRID, sigma: float = GRAD_PI_SIGMA) -> np.ndarray:
    img = np.zeros((grid, grid), dtype=np.float64)
    if len(bp) == 0:
        return img.ravel().astype(np.float32)
    b = np.clip(bp[:, 0], br[0], br[1])
    p = np.clip(bp[:, 1], pr[0], pr[1])
    bw = max(1e-6, br[1] - br[0])
    pw = max(1e-6, pr[1] - pr[0])
    cols = np.minimum(((b - br[0]) / bw * grid).astype(int), grid - 1)
    rows = np.minimum(((p - pr[0]) / pw * grid).astype(int), grid - 1)
    np.add.at(img, (rows, cols), p)
    return ndi.gaussian_filter(img, sigma=sigma, mode="constant", truncate=3.0).ravel().astype(np.float32)


def _cubical_diagrams(fil: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cc = gudhi.CubicalComplex(dimensions=fil.shape, top_dimensional_cells=fil.ravel())
    cc.compute_persistence()
    bp0 = _finite_pers(cc.persistence_intervals_in_dimension(0))
    bp1 = _finite_pers(cc.persistence_intervals_in_dimension(1))
    return bp0, bp1


def _patch_intensity_and_grad_diagrams(patch: np.ndarray):
    scaled = np.clip(np.rint(patch), 0, 255).astype(np.float64)
    tissue = scaled > 0
    if not np.any(tissue):
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty, empty, empty

    # 1) Yoğunluk superlevel filtrasyonu (akciğer dışı=255)
    fil_i = np.where(tissue, 255.0 - scaled, 255.0)
    i_h0, i_h1 = _cubical_diagrams(fil_i)

    # 2) Gauss gradyan büyüklüğü (sigma=1.0) superlevel filtrasyonu (küresel sabit ölçek *4 -> [0,255])
    # Akciğer dışındaki 0'ların yapay kenar üretmemesi için doku medyanı ile doldurup gradyan al,
    # sonra yalnızca doku piksellerini superlevel'a koy (dışarısı=255).
    med = float(np.median(scaled[tissue]))
    padded = np.where(tissue, scaled, med)
    gmag = ndi.gaussian_gradient_magnitude(padded, sigma=1.0)
    g_scaled = np.clip(gmag * 4.0, 0.0, 255.0)
    fil_g = np.where(tissue, 255.0 - g_scaled, 255.0)
    g_h0, g_h1 = _cubical_diagrams(fil_g)
    return i_h0, i_h1, g_h0, g_h1


def _unpack_cands(d, prefix: str) -> tuple[list[str], dict[str, list[tuple]]]:
    pids = [str(p) for p in d[f"{prefix}_pids"]]
    off, cx, cy, s1 = d[f"{prefix}_off"], d[f"{prefix}_cx"], d[f"{prefix}_cy"], d[f"{prefix}_s1"]
    cands = {}
    for i, pid in enumerate(pids):
        lo, hi = int(off[i]), int(off[i + 1])
        cands[pid] = [(float(cx[j]), float(cy[j]), float(s1[j])) for j in range(lo, hi)]
    return pids, cands


def _derive_grad_bounds(tr_pids: list[str], tr_cands: dict) -> dict:
    """Sadece 0-JSRT OOF eğitim adaylarının alt örneklemesinden p1-p99 gradyan PI sınırları türetir."""
    rng = np.random.default_rng(SEED)
    sample_pids = list(rng.choice(tr_pids, size=min(600, len(tr_pids)), replace=False))
    acc = {k: [] for k in ("in_h0", "in_h1", "out_h0", "out_h1")}

    def _work(pid):
        img = common.load_image(pid)
        mask = common.load_lung_mask(pid)
        p1, p99 = common.get_lung_p1p99()[pid]
        canon = common.canonicalize(img, mask, float(p1), float(p99))
        loc = {k: [] for k in acc}
        for cx, cy, _s in tr_cands[pid]:
            _, _, gh0_i, gh1_i = _patch_intensity_and_grad_diagrams(s2._crop(canon, cx, cy, s2.INNER))
            _, _, gh0_o, gh1_o = _patch_intensity_and_grad_diagrams(s2._crop(canon, cx, cy, s2.OUTER))
            if len(gh0_i):
                loc["in_h0"].append(gh0_i)
            if len(gh1_i):
                loc["in_h1"].append(gh1_i)
            if len(gh0_o):
                loc["out_h0"].append(gh0_o)
            if len(gh1_o):
                loc["out_h1"].append(gh1_o)
        return loc

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for loc in pool.map(_work, sample_pids):
            for k in acc:
                acc[k].extend(loc[k])

    bounds = {}
    for k, lst in acc.items():
        if lst:
            arr = np.vstack(lst)
            br = (float(np.percentile(arr[:, 0], 1)), float(np.percentile(arr[:, 0], 99)))
            pr = (float(np.percentile(arr[:, 1], 1)), float(np.percentile(arr[:, 1], 99)))
            if br[1] <= br[0]:
                br = (0.0, 255.0)
            if pr[1] <= pr[0]:
                pr = (0.0, 100.0)
            bounds[k] = (br, pr)
        else:
            bounds[k] = ((0.0, 255.0), (0.0, 100.0))
    print(f"    Gradyan PI sınırları ({len(sample_pids)} OOF hastadan, {time.time() - t0:.1f}s): {bounds}", flush=True)
    return bounds


def _extract_split(pids: list[str], cands: dict, bounds: dict, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def _work(args):
        pid, cs = args
        img = common.load_image(pid)
        mask = common.load_lung_mask(pid)
        p1, p99 = common.get_lung_p1p99()[pid]
        canon = common.canonicalize(img, mask, float(p1), float(p99))
        n = len(cs)
        i_st = np.zeros((n, INT_STATS_DIM), dtype=np.float32)
        g_st = np.zeros((n, GRAD_STATS_DIM), dtype=np.float32)
        g_pi = np.zeros((n, GRAD_PI_DIM), dtype=np.float32)
        for idx, (cx, cy, _s) in enumerate(cs):
            ih0_i, ih1_i, gh0_i, gh1_i = _patch_intensity_and_grad_diagrams(s2._crop(canon, cx, cy, s2.INNER))
            ih0_o, ih1_o, gh0_o, gh1_o = _patch_intensity_and_grad_diagrams(s2._crop(canon, cx, cy, s2.OUTER))
            i_st[idx] = np.concatenate([
                _diag_summary(ih0_i), _diag_summary(ih1_i),
                _diag_summary(ih0_o), _diag_summary(ih1_o),
            ])
            g_st[idx] = np.concatenate([
                _diag_summary(gh0_i), _diag_summary(gh1_i),
                _diag_summary(gh0_o), _diag_summary(gh1_o),
            ])
            g_pi[idx] = np.concatenate([
                _rasterize_pi(gh0_i, *bounds["in_h0"]),
                _rasterize_pi(gh1_i, *bounds["in_h1"]),
                _rasterize_pi(gh0_o, *bounds["out_h0"]),
                _rasterize_pi(gh1_o, *bounds["out_h1"]),
            ])
        return pid, i_st, g_st, g_pi

    jobs = [(pid, cands[pid]) for pid in pids]
    res = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, (pid, a, b, c) in enumerate(pool.map(_work, jobs), 1):
            res[pid] = (a, b, c)
            if idx % 400 == 0:
                print(f"    V7.3 {tag} {idx}/{len(pids)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"    V7.3 {tag}: {len(pids)} hasta tamamlandı ({time.time() - t0:.1f}s)", flush=True)
    I_st = np.concatenate([res[p][0] for p in pids], axis=0).astype(np.float32)
    G_st = np.concatenate([res[p][1] for p in pids], axis=0).astype(np.float32)
    G_pi = np.concatenate([res[p][2] for p in pids], axis=0).astype(np.float32)
    return I_st, G_st, G_pi


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    t_all = time.time()
    print("=== V7.3 — Multi-View Gradyan Filtrasyonu + Topolojik Özet İstatistikleri ===", flush=True)
    d = np.load(CACHE_V70, allow_pickle=True)
    z71 = np.load(CACHE_V71, allow_pickle=True)
    zm = np.load(CACHE_MORSE, allow_pickle=True)

    tr_pids, tr_cands = _unpack_cands(d, "tr")
    va_pids, va_cands = _unpack_cands(d, "va")
    te_pids, te_cands = _unpack_cands(d, "te")
    js_pids, js_cands = _unpack_cands(d, "js")

    if not CACHE_V73.exists():
        print("\n[1] 0-JSRT OOF eğitiminden gradyan PI sınırları ve öznitelikler çıkarılıyor...", flush=True)
        bounds = _derive_grad_bounds(tr_pids, tr_cands)
        tr_is, tr_gs, tr_gp = _extract_split(tr_pids, tr_cands, bounds, "oof_train")
        va_is, va_gs, va_gp = _extract_split(va_pids, va_cands, bounds, "val693")
        te_is, te_gs, te_gp = _extract_split(te_pids, te_cands, bounds, "test734")
        js_is, js_gs, js_gp = _extract_split(js_pids, js_cands, bounds, "jsrt242")
        np.savez_compressed(
            CACHE_V73,
            tr_is=tr_is, tr_gs=tr_gs, tr_gp=tr_gp,
            va_is=va_is, va_gs=va_gs, va_gp=va_gp,
            te_is=te_is, te_gs=te_gs, te_gp=te_gp,
            js_is=js_is, js_gs=js_gs, js_gp=js_gp,
            bounds_json=json.dumps(bounds),
        )
        print(f"    Kaydedildi: {CACHE_V73}", flush=True)
    else:
        print("\n[1] V7.3 önbelleği mevcut (diskten tembel yüklenecek).", flush=True)

    print("\n[2] HGB + Platt eğitimi ve val693 / NODE21 / JSRT değerlendirmesi...", flush=True)
    y_tr = v70._cand_labels(tr_pids, d["tr_off"], d["tr_cx"], d["tr_cy"])
    y_va = v70._cand_labels(va_pids, d["va_off"], d["va_cx"], d["va_cy"])
    y_te = v70._cand_labels(te_pids, d["te_off"], d["te_cx"], d["te_cy"])
    y_js = v70._cand_labels(js_pids, d["js_off"], d["js_cx"], d["js_cy"])

    va_s1, te_s1, js_s1 = d["va_s1"], d["te_s1"], d["js_s1"]

    # Referans: kayıtlı V7.2 PI + Morse
    b72 = joblib.load(CKPT_DIR / "stage2_oof_pi_plus_morse_v72.joblib")
    keep72 = b72["vt"].get_support()
    X_va_72 = np.hstack([z71["va_tda"].astype(np.float32), zm["va_m"].astype(np.float32)])[:, keep72]
    X_te_72 = np.hstack([z71["te_tda"].astype(np.float32), zm["te_m"].astype(np.float32)])[:, keep72]
    X_js_72 = np.hstack([z71["js_tda"].astype(np.float32), zm["js_m"].astype(np.float32)])[:, keep72]
    p_va_72 = b72["hgb"].predict_proba(b72["scaler"].transform(X_va_72))[:, 1].astype(np.float32)
    p_te_72 = b72["hgb"].predict_proba(b72["scaler"].transform(X_te_72))[:, 1].astype(np.float32)
    p_js_72 = b72["hgb"].predict_proba(b72["scaler"].transform(X_js_72))[:, 1].astype(np.float32)
    fu_va_72 = v70.fuse_z(va_s1, p_va_72, b72["ref_raw"])
    fu_te_72 = v70.fuse_z(te_s1, p_te_72, b72["ref_raw"])
    fu_js_72 = v70.fuse_z(js_s1, p_js_72, b72["ref_raw"])
    del X_va_72, X_te_72, X_js_72, b72
    gc.collect()

    va_arms = {"v72_ref_s2": p_va_72, "v72_ref_fusion": fu_va_72}
    te_arms = {"v72_ref_s2": p_te_72, "v72_ref_fusion": fu_te_72}
    js_arms = {"v72_ref_s2": p_js_72, "v72_ref_fusion": fu_js_72}
    cal_rep = {}

    z73 = np.load(CACHE_V73, allow_pickle=True)

    def _block_list(key: str, sp: str) -> list[tuple[np.ndarray, str]]:
        blks = [(z71[f"{sp}_tda"], "tda"), (zm[f"{sp}_m"], "morse"), (z73[f"{sp}_is"], "is")]
        if key in ("armB_grad_stats", "armC_grad_pi"):
            blks.append((z73[f"{sp}_gs"], "gs"))
        if key == "armC_grad_pi":
            blks.append((z73[f"{sp}_gp"], "gp"))
        return blks

    def _build_filtered(key: str, sp: str, keeps: list[np.ndarray] | None = None):
        blks = _block_list(key, sp)
        if keeps is None:
            keeps = []
            for arr, _name in blks:
                a = arr.astype(np.float32, copy=False)
                # Bellek dostu blok bazlı varyans
                mean = a.mean(axis=0, dtype=np.float64)
                var = ((a - mean) ** 2).mean(axis=0, dtype=np.float64)
                keeps.append(var > 1e-6)
                del a
        n_rows = blks[0][0].shape[0]
        total_cols = sum(int(k.sum()) for k in keeps)
        out = np.empty((n_rows, total_cols), dtype=np.float32)
        c = 0
        for (arr, _name), k in zip(blks, keeps):
            w = int(k.sum())
            if w > 0:
                out[:, c:c + w] = arr[:, k].astype(np.float32, copy=False)
                c += w
        del blks
        gc.collect()
        return out, keeps

    for key in ("armA_int_stats", "armB_grad_stats", "armC_grad_pi"):
        ta = time.time()
        print(f"    -> Eğitiliyor: {key}...", flush=True)
        X_tr, keeps = _build_filtered(key, "tr", keeps=None)
        n_feat = X_tr.shape[1]
        print(f"       X_tr hazır: {X_tr.shape} ({time.time() - ta:.1f}s), ölçekleniyor...", flush=True)
        sc = StandardScaler(copy=False)
        for s_i in range(0, len(X_tr), 25000):
            sc.partial_fit(X_tr[s_i:s_i + 25000])
        for s_i in range(0, len(X_tr), 25000):
            X_tr[s_i:s_i + 25000] = sc.transform(X_tr[s_i:s_i + 25000])

        hgb = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, l2_regularization=1.0,
            class_weight="balanced", random_state=SEED,
        )
        hgb.fit(X_tr, y_tr)
        print(f"       HGB fit bitti ({time.time() - ta:.1f}s), tahminler alınıyor...", flush=True)
        del X_tr
        gc.collect()

        X_va, _ = _build_filtered(key, "va", keeps=keeps)
        p_va = hgb.predict_proba(sc.transform(X_va))[:, 1].astype(np.float32)
        del X_va
        X_te, _ = _build_filtered(key, "te", keeps=keeps)
        p_te = hgb.predict_proba(sc.transform(X_te))[:, 1].astype(np.float32)
        del X_te
        X_js, _ = _build_filtered(key, "js", keeps=keeps)
        p_js = hgb.predict_proba(sc.transform(X_js))[:, 1].astype(np.float32)
        del X_js
        gc.collect()

        platt = v70.fit_platt(p_va, y_va)
        p_va_cal = v70.apply_platt(platt, p_va)
        p_te_cal = v70.apply_platt(platt, p_te)
        p_js_cal = v70.apply_platt(platt, p_js)

        ref_raw = {
            "w": v70.FUSION_W,
            "s1_mean": float(va_s1.mean()), "s1_std": float(va_s1.std()),
            "p2_mean": float(p_va.mean()), "p2_std": float(p_va.std()),
        }
        ref_cal = {
            "w": v70.FUSION_W,
            "s1_mean": float(va_s1.mean()), "s1_std": float(va_s1.std()),
            "p2_mean": float(p_va_cal.mean()), "p2_std": float(p_va_cal.std()),
        }

        va_arms[f"{key}_s2"] = p_va
        te_arms[f"{key}_s2"] = p_te
        js_arms[f"{key}_s2"] = p_js
        va_arms[f"{key}_fusion"] = v70.fuse_z(va_s1, p_va, ref_raw)
        te_arms[f"{key}_fusion"] = v70.fuse_z(te_s1, p_te, ref_raw)
        js_arms[f"{key}_fusion"] = v70.fuse_z(js_s1, p_js, ref_raw)
        te_arms[f"{key}_fusion_platt"] = v70.fuse_z(te_s1, p_te_cal, ref_cal)
        js_arms[f"{key}_fusion_platt"] = v70.fuse_z(js_s1, p_js_cal, ref_cal)

        cal_rep[key] = {
            "n_features": int(n_feat), "fit_seconds": round(time.time() - ta, 1),
            "test734_ece_platt": round(v70.compute_ece(y_te, p_te_cal), 5),
            "jsrt242_ece_platt": round(v70.compute_ece(y_js, p_js_cal), 5),
        }

    res_va = v70.evaluate_cohort("693 Non-JSRT Val (V7.3 Gate)", va_pids,
                                 d["va_off"], d["va_cx"], d["va_cy"], va_s1, va_arms, include_macro=False)
    res_te = v70.evaluate_cohort("734 NODE21 Test (V7.3 Multi-View)", te_pids,
                                 d["te_off"], d["te_cx"], d["te_cy"], te_s1, te_arms, include_macro=True)
    res_js = v70.evaluate_cohort("242 Pure JSRT (V7.3 Multi-View)", js_pids,
                                 d["js_off"], d["js_cx"], d["js_cy"], js_s1, js_arms, include_macro=False)

    def _dl(pids, off, sa, sb):
        y = np.array([1 if len(common.load_gt(p)) > 0 else 0 for p in pids], dtype=int)
        t1a = np.array([sa[int(off[i]):int(off[i+1])].max() if off[i+1] > off[i] else 0.0 for i in range(len(pids))])
        t1b = np.array([sb[int(off[i]):int(off[i+1])].max() if off[i+1] > off[i] else 0.0 for i in range(len(pids))])
        nora = np.array([y69._noisy_or(sa[int(off[i]):int(off[i+1])]) for i in range(len(pids))])
        norb = np.array([y69._noisy_or(sb[int(off[i]):int(off[i+1])]) for i in range(len(pids))])
        return {"top1": y69.delong_paired_test(y, t1a, t1b), "noisy_or": y69.delong_paired_test(y, nora, norb)}

    delong_cmp = {}
    for key in ("armA_int_stats", "armB_grad_stats", "armC_grad_pi"):
        delong_cmp[f"val_{key}_vs_v72"] = _dl(va_pids, d["va_off"], fu_va_72, va_arms[f"{key}_fusion"])
        delong_cmp[f"test_{key}_vs_v72"] = _dl(te_pids, d["te_off"], fu_te_72, te_arms[f"{key}_fusion"])
        delong_cmp[f"jsrt_{key}_vs_v72"] = _dl(js_pids, d["js_off"], fu_js_72, js_arms[f"{key}_fusion"])

    report = {
        "version": "V7.3_multiview_summary_ablation",
        "elapsed_seconds": round(time.time() - t_all, 1),
        "calibration_and_dims": cal_rep,
        "val693_gate": res_va,
        "test734_node21": res_te,
        "jsrt242_external": res_js,
        "delong_vs_v72": delong_cmp,
    }
    REPORT_V73.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nRapor kaydedildi: {REPORT_V73} (toplam {time.time() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
