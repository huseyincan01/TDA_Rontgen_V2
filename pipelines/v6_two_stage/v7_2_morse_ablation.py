"""V7.2 — Ayrık Morse Teorisi (Discrete Morse Kritik Noktalar + Sırt İskeleti) Ablasyonu.

Mevcut `V7.1` (`border=255`, 0-JSRT 5-fold OOF) adayları üzerinde HİÇBİR Aşama-1 yeniden
eğitimi yapmadan 3 kolu kafa kafaya kıyaslar:
  1. `V7.1 Pure PI (1.600D)`     — Mevcut referans
  2. `Morse-Only (36D)`          — Yalnızca Ayrık Morse kritik nokta + sırt iskeleti (PI yerine)
  3. `V7.1 PI + Morse (1.636D)`  — Mevcut PI + Morse birleşimi (yanına ekleme)

Her aday için `32×32` ve `64×64` yamalardan (18 × 2 = 36D):
  - GUDHI `cofaces_of_persistence_pairs()` ile tam Morse kritik çiftleri (H0 tepe/eyer, H1 döngü):
    merkez vs. dış halka kalıcılığı, en kalıcı 3 tepenin ve eyerlerin merkeze uzaklığı,
  - Parlak sırt 1-iskeleti (`skeletonize`): toplam uzunluk, uç/dallanma noktası sayısı,
    merkez bileşenin kaç kenara ulaştığı (0=izole nodül, 2-4=kaburga/damar kolu!),
    kompaktlık (dairesellik) ve 8-yönlü radyal yoğunluk düşüşü (`min/mean`).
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
from skimage.morphology import skeletonize  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_selection import VarianceThreshold  # noqa: E402
from sklearn.metrics import brier_score_loss  # noqa: E402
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
REPORT_V72 = OUT_DIR / "v7_2_morse_ablation_report.json"

SEED = 42
MORSE_PER_SCALE = 18
MORSE_DIM = 2 * MORSE_PER_SCALE  # 36D
_NEIGH_K = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)


def _morse_features_patch(patch: np.ndarray) -> np.ndarray:
    """Tek bir kare yama (32x32 veya 64x64) için 18D Ayrık Morse + sırt iskeleti vektörü."""
    L = patch.shape[0]
    half = L / 2.0
    max_r = np.hypot(half, half)

    scaled = np.clip(np.rint(patch), 0, 255).astype(np.float64)
    tissue = scaled > 0
    if not np.any(tissue):
        return np.zeros(MORSE_PER_SCALE, dtype=np.float32)

    # 1) Düzeltilmiş superlevel (= ters sublevel, akciğer dışı=255) kübik Morse kritik çiftleri
    fil = np.where(tissue, 255.0 - scaled, 255.0)
    cc = gudhi.CubicalComplex(dimensions=(L, L), top_dimensional_cells=fil.ravel())
    cc.compute_persistence()
    cof = cc.cofaces_of_persistence_pairs()
    flat = fil.ravel()

    n_h0_8 = n_h0_20 = 0.0
    max_p_in = max_p_out = 0.0
    mean_r_top3 = mean_s_top3 = 1.0
    h1_in_sum = h1_out_sum = 0.0

    if len(cof[0]) > 0 and len(cof[0][0]) > 0:
        p0 = cof[0][0]
        pers = np.maximum(0.0, flat[p0[:, 1]] - flat[p0[:, 0]])
        n_h0_8 = float((pers >= 8.0).sum())
        n_h0_20 = float((pers >= 20.0).sum())
        by, bx = np.unravel_index(p0[:, 0], (L, L))
        dy, dx = np.unravel_index(p0[:, 1], (L, L))
        r_b = np.hypot(by - half, bx - half) / max_r
        r_d = np.hypot(dy - half, dx - half) / max_r
        in_m = r_b <= 0.36  # iç çekirdek
        if np.any(in_m):
            max_p_in = float(pers[in_m].max())
        if np.any(~in_m):
            max_p_out = float(pers[~in_m].max())
        top3 = np.argsort(-pers)[:3]
        mean_r_top3 = float(r_b[top3].mean())
        mean_s_top3 = float(r_d[top3].mean())

    center_ratio = max_p_in / (max_p_in + max_p_out + 1e-6)

    if len(cof[0]) > 1 and len(cof[0][1]) > 0:
        p1 = cof[0][1]
        pers1 = np.maximum(0.0, flat[p1[:, 1]] - flat[p1[:, 0]])
        dy1, dx1 = np.unravel_index(p1[:, 1], (L, L))
        r1 = np.hypot(dy1 - half, dx1 - half) / max_r
        in1 = r1 <= 0.45
        h1_in_sum = float(pers1[in1].sum()) / (L * L)
        h1_out_sum = float(pers1[~in1].sum()) / (L * L)

    # 2) Parlak sırt 1-iskeleti (Morse 1-skeleton yaklaşımı) ve kenara çıkış kolları
    sm = ndi.gaussian_filter(scaled, sigma=1.0)
    vals = sm[tissue]
    thr = float(np.percentile(vals, 65))
    ridge = (sm >= thr) & tissue

    skel = skeletonize(ridge)
    skel_u8 = skel.astype(np.uint8)
    n_skel = float(skel_u8.sum())
    skel_len = n_skel / (L * L)
    if n_skel > 0:
        nb = ndi.convolve(skel_u8, _NEIGH_K, mode="constant", cval=0)
        endpoints = float(((skel_u8 == 1) & (nb == 1)).sum()) / max(1.0, n_skel)
        branchpts = float(((skel_u8 == 1) & (nb >= 3)).sum()) / max(1.0, n_skel)
    else:
        endpoints = branchpts = 0.0

    # Merkezdeki parlak bileşen kaç kenara (üst/alt/sol/sağ) uzanıyor? (0=izole nodül, 2-4=damar/kaburga!)
    lbl, _ = ndi.label(ridge)
    c0, c1 = max(0, L // 2 - 2), min(L, L // 2 + 3)
    center_lbls = lbl[c0:c1, c0:c1]
    nz = center_lbls[center_lbls > 0]
    if nz.size > 0:
        # Merkezdeki en baskın parlak bileşen
        vals_l, cnts_l = np.unique(nz, return_counts=True)
        dom = vals_l[int(np.argmax(cnts_l))]
        comp = (lbl == dom)
        area = float(comp.sum())
        area_frac = area / (L * L)
        eroded = ndi.binary_erosion(comp)
        perim = float((comp ^ eroded).sum())
        compactness = float(4.0 * np.pi * area / max(1.0, perim * perim))
        borders_touched = float(
            int(comp[0, :].any()) + int(comp[-1, :].any())
            + int(comp[:, 0].any()) + int(comp[:, -1].any())
        )
        # Çevredeki ayrık çıkış kolu sayısı (perimeter 1D bileşenleri)
        ring_perim = np.concatenate([comp[0, :], comp[1:, -1], comp[-1, :-1][::-1], comp[1:-1, 0][::-1]])
        _, n_exits = ndi.label(ring_perim)
        n_exits = float(n_exits)
    else:
        area_frac = compactness = borders_touched = n_exits = 0.0

    # 3) 8-yönlü radyal yoğunluk düşüşü (gerçek nodül 8 yönde de düşer; damar 2 yönde parlak kalır!)
    c_val = float(sm[c0:c1, c0:c1].mean())
    r_ring = 0.36 * L
    drops = []
    for k in range(8):
        ang = k * (np.pi / 4.0)
        yy = int(np.clip(round(half + r_ring * np.sin(ang)), 0, L - 1))
        xx = int(np.clip(round(half + r_ring * np.cos(ang)), 0, L - 1))
        drops.append(c_val - float(sm[yy, xx]))
    radial_drop_mean = float(np.mean(drops))
    radial_drop_min = float(np.min(drops))

    vec = np.asarray([
        n_h0_8, n_h0_20, max_p_in, max_p_out, center_ratio,
        mean_r_top3, mean_s_top3, h1_in_sum, h1_out_sum,
        skel_len, endpoints, branchpts,
        area_frac, compactness, borders_touched, n_exits,
        radial_drop_mean, radial_drop_min,
    ], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _unpack_cands(d, prefix: str) -> tuple[list[str], dict[str, list[tuple]]]:
    pids = [str(p) for p in d[f"{prefix}_pids"]]
    off, cx, cy, s1 = d[f"{prefix}_off"], d[f"{prefix}_cx"], d[f"{prefix}_cy"], d[f"{prefix}_s1"]
    cands = {}
    for i, pid in enumerate(pids):
        lo, hi = int(off[i]), int(off[i + 1])
        cands[pid] = [(float(cx[j]), float(cy[j]), float(s1[j])) for j in range(lo, hi)]
    return pids, cands


def _morse_worker(args):
    pid, cs = args
    img = common.load_image(pid)
    mask = common.load_lung_mask(pid)
    p1, p99 = common.get_lung_p1p99()[pid]
    canon = common.canonicalize(img, mask, float(p1), float(p99))
    out = np.zeros((len(cs), MORSE_DIM), dtype=np.float32)
    for i, (cx, cy, _s) in enumerate(cs):
        v_in = _morse_features_patch(s2._crop(canon, cx, cy, s2.INNER))
        v_out = _morse_features_patch(s2._crop(canon, cx, cy, s2.OUTER))
        out[i] = np.concatenate([v_in, v_out])
    return pid, out


def extract_morse(pids: list[str], cands: dict, tag: str) -> np.ndarray:
    jobs = [(pid, cands[pid]) for pid in pids]
    res = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, (pid, arr) in enumerate(pool.map(_morse_worker, jobs), 1):
            res[pid] = arr
            if idx % 400 == 0:
                print(f"    Morse {tag} {idx}/{len(pids)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"    Morse {tag}: {len(pids)} hasta tamamlandı ({time.time() - t0:.1f}s)", flush=True)
    return np.concatenate([res[p] for p in pids], axis=0).astype(np.float32)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    t_all = time.time()
    print("=== V7.2 — Ayrık Morse (Kritik Noktalar + Sırt İskeleti) Ablasyonu ===", flush=True)
    d = np.load(CACHE_V70, allow_pickle=True)
    z71 = np.load(CACHE_V71, allow_pickle=True)

    tr_pids, tr_cands = _unpack_cands(d, "tr")
    va_pids, va_cands = _unpack_cands(d, "va")
    te_pids, te_cands = _unpack_cands(d, "te")
    js_pids, js_cands = _unpack_cands(d, "js")

    if not CACHE_MORSE.exists():
        print("\n[1] 36D Ayrık Morse + Sırt İskeleti öznitelikleri çıkarılıyor...", flush=True)
        tr_m = extract_morse(tr_pids, tr_cands, "oof_train")
        va_m = extract_morse(va_pids, va_cands, "val")
        te_m = extract_morse(te_pids, te_cands, "test734")
        js_m = extract_morse(js_pids, js_cands, "jsrt242")
        np.savez_compressed(CACHE_MORSE, tr_m=tr_m, va_m=va_m, te_m=te_m, js_m=js_m)
        print(f"    Kaydedildi: {CACHE_MORSE}", flush=True)
    else:
        print("\n[1] Morse önbelleği mevcut, yükleniyor...", flush=True)
        zm = np.load(CACHE_MORSE, allow_pickle=True)
        tr_m, va_m, te_m, js_m = zm["tr_m"], zm["va_m"], zm["te_m"], zm["js_m"]

    print("\n[2] HGB + Platt eğitimi: V7.1 Pure PI vs. Morse-Only (36D) vs. PI + Morse (1.636D)...", flush=True)
    y_tr = v70._cand_labels(tr_pids, d["tr_off"], d["tr_cx"], d["tr_cy"])
    y_va = v70._cand_labels(va_pids, d["va_off"], d["va_cx"], d["va_cy"])
    y_te = v70._cand_labels(te_pids, d["te_off"], d["te_cx"], d["te_cy"])
    y_js = v70._cand_labels(js_pids, d["js_off"], d["js_cx"], d["js_cy"])

    va_s1, te_s1, js_s1 = d["va_s1"], d["te_s1"], d["js_s1"]

    # Referans: kayıtlı V7.1 Pure PI (border=255)
    b71 = joblib.load(CKPT_DIR / "stage2_oof_tda_v71.joblib")
    p_te_71 = b71["hgb"].predict_proba(b71["scaler"].transform(z71["te_tda"].astype(np.float32)))[:, 1].astype(np.float32)
    p_js_71 = b71["hgb"].predict_proba(b71["scaler"].transform(z71["js_tda"].astype(np.float32)))[:, 1].astype(np.float32)
    fu_te_71 = v70.fuse_z(te_s1, p_te_71, b71["ref_raw"])
    fu_js_71 = v70.fuse_z(js_s1, p_js_71, b71["ref_raw"])

    te_arms = {"v71_pi_only": p_te_71, "v71_fusion_pi": fu_te_71}
    js_arms = {"v71_pi_only": p_js_71, "v71_fusion_pi": fu_js_71}
    cal_rep = {}

    for key in ("morse_only", "pi_plus_morse"):
        ta = time.time()
        print(f"    -> Eğitiliyor: {key}...", flush=True)
        if key == "morse_only":
            X_tr = tr_m.astype(np.float32, copy=True)
            X_va = va_m.astype(np.float32, copy=False)
            X_te = te_m.astype(np.float32, copy=False)
            X_js = js_m.astype(np.float32, copy=False)
        else:
            X_tr = np.hstack([z71["tr_tda"].astype(np.float32, copy=False), tr_m.astype(np.float32, copy=False)])
            X_va = np.hstack([z71["va_tda"].astype(np.float32, copy=False), va_m.astype(np.float32, copy=False)])
            X_te = np.hstack([z71["te_tda"].astype(np.float32, copy=False), te_m.astype(np.float32, copy=False)])
            X_js = np.hstack([z71["js_tda"].astype(np.float32, copy=False), js_m.astype(np.float32, copy=False)])

        vt = VarianceThreshold(threshold=1e-6).fit(X_tr)
        keep = vt.get_support()
        X_tr = X_tr[:, keep].copy()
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
        del X_tr
        gc.collect()

        p_va = hgb.predict_proba(sc.transform(X_va[:, keep]))[:, 1].astype(np.float32)
        p_te = hgb.predict_proba(sc.transform(X_te[:, keep]))[:, 1].astype(np.float32)
        p_js = hgb.predict_proba(sc.transform(X_js[:, keep]))[:, 1].astype(np.float32)
        del X_va, X_te, X_js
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

        te_arms[key] = p_te
        js_arms[key] = p_js
        te_arms[f"fusion_{key}"] = v70.fuse_z(te_s1, p_te, ref_raw)
        js_arms[f"fusion_{key}"] = v70.fuse_z(js_s1, p_js, ref_raw)
        te_arms[f"fusion_{key}_platt"] = v70.fuse_z(te_s1, p_te_cal, ref_cal)
        js_arms[f"fusion_{key}_platt"] = v70.fuse_z(js_s1, p_js_cal, ref_cal)

        cal_rep[key] = {
            "n_features": int(keep.sum()), "fit_seconds": round(time.time() - ta, 1),
            "test734_ece_platt": round(v70.compute_ece(y_te, p_te_cal), 5),
            "jsrt242_ece_platt": round(v70.compute_ece(y_js, p_js_cal), 5),
        }
        joblib.dump(
            {"vt": vt, "scaler": sc, "hgb": hgb, "platt": platt,
             "ref_raw": ref_raw, "ref_cal": ref_cal, "key": key},
            CKPT_DIR / f"stage2_oof_{key}_v72.joblib",
        )

    res_js = v70.evaluate_cohort("242 Pure JSRT (V7.2 Morse Ablation)", js_pids,
                                 d["js_off"], d["js_cx"], d["js_cy"], js_s1, js_arms, include_macro=False)
    res_te = v70.evaluate_cohort("734 NODE21 Test (V7.2 Morse Ablation)", te_pids,
                                 d["te_off"], d["te_cx"], d["te_cy"], te_s1, te_arms, include_macro=True)

    def _dl(pids, off, sa, sb):
        y = np.array([1 if len(common.load_gt(p)) > 0 else 0 for p in pids], dtype=int)
        t1a = np.array([sa[int(off[i]):int(off[i+1])].max() if off[i+1] > off[i] else 0.0 for i in range(len(pids))])
        t1b = np.array([sb[int(off[i]):int(off[i+1])].max() if off[i+1] > off[i] else 0.0 for i in range(len(pids))])
        nora = np.array([y69._noisy_or(sa[int(off[i]):int(off[i+1])]) for i in range(len(pids))])
        norb = np.array([y69._noisy_or(sb[int(off[i]):int(off[i+1])]) for i in range(len(pids))])
        return {"top1": y69.delong_paired_test(y, t1a, t1b), "noisy_or": y69.delong_paired_test(y, nora, norb)}

    delong_cmp = {
        "jsrt_pi_plus_morse_vs_v71_pi": _dl(js_pids, d["js_off"], fu_js_71, js_arms["fusion_pi_plus_morse"]),
        "jsrt_morse_only_vs_v71_pi": _dl(js_pids, d["js_off"], fu_js_71, js_arms["fusion_morse_only"]),
        "test_pi_plus_morse_vs_v71_pi": _dl(te_pids, d["te_off"], fu_te_71, te_arms["fusion_pi_plus_morse"]),
        "test_morse_only_vs_v71_pi": _dl(te_pids, d["te_off"], fu_te_71, te_arms["fusion_morse_only"]),
    }

    report = {
        "experiment": "V7.2_discrete_morse_ablation",
        "total_seconds": round(time.time() - t_all, 1),
        "morse_dim": MORSE_DIM,
        "cal_and_fit": cal_rep,
        "delong_comparisons": delong_cmp,
        "jsrt242_external": res_js,
        "node21_test734": res_te,
    }
    REPORT_V72.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== V7.2 TAMAMLANDI ({report['total_seconds']/60:.1f} dk) → {REPORT_V72} ===", flush=True)
    print("DeLong PI+Morse vs V7.1 PI (JSRT):", delong_cmp["jsrt_pi_plus_morse_vs_v71_pi"]["top1"])
    print("DeLong PI+Morse vs V7.1 PI (Test734):", delong_cmp["test_pi_plus_morse_vs_v71_pi"]["top1"])


if __name__ == "__main__":
    main()
