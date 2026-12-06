"""V7.1b — HistGradientBoostingClassifier L2 Regularization (l2 ∈ {0.0, 1.0, 5.0}) + VarianceThreshold Kontrolü.

Sızıntısız protokol:
- Mevcut `v7_1_tda_fixed_cache.npz` (düzeltilmiş border=255, 0-JSRT OOF) kullanılır.
- `l2 = 0.0` referansı doğrudan kayıtlı `stage2_oof_tda_v71.joblib` paketinden okunur.
- `l2 = 1.0` ve `l2 = 5.0` modelleri `VarianceThreshold(1e-6)` + `StandardScaler` ile eğitilir.
- En iyi `l2` YALNIZ `693 JSRT-dışı val` üzerinde değerlendirilir; ardından `242 Saf JSRT` ve
  `734 NODE21 Test` sonuçları + DeLong `p` (vs. `l2=0.0`) raporlanır.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_SITE = PROJECT_ROOT / "venv" / "Lib" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_selection import VarianceThreshold  # noqa: E402
from sklearn.metrics import brier_score_loss  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import common  # noqa: E402
import v6_9y_hypothesis_tests as y69  # noqa: E402
import v7_0_oof_nojsrt_master as v70  # noqa: E402
from v6_6_optimization_audit import official_metric  # noqa: E402

OUT_DIR = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt"
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_JSON = OUT_DIR / "v7_1b_l2_reg_report.json"
SEED = 42


def _eval_quick(pids, off, cx, cy, s1, p2, ref):
    fu = v70.fuse_z(s1, p2, ref)
    gts_raw = {p: common.load_gt(p) for p in pids}
    gts_tup = {p: [(g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]) for g in gts_raw[p]] for p in pids}
    is_nod = {p: bool(gts_tup[p]) for p in pids}
    n_les = sum(len(v) for v in gts_tup.values())
    flat = [(float(fu[j]), pids[i], float(cx[j]), float(cy[j]), 0.0)
            for i in range(len(pids)) for j in range(int(off[i]), int(off[i + 1]))]
    m = official_metric(flat, len(pids), n_les, gts_tup, is_nod, pids, box_half=v70.BOX_HALF)
    y = np.array([1 if is_nod[p] else 0 for p in pids], dtype=int)
    t1_fu = np.array([fu[int(off[i]):int(off[i + 1])].max() if off[i + 1] > off[i] else 0.0 for i in range(len(pids))])
    nor_fu = np.array([y69._noisy_or(fu[int(off[i]):int(off[i + 1])]) for i in range(len(pids))])
    t1_p2 = np.array([p2[int(off[i]):int(off[i + 1])].max() if off[i + 1] > off[i] else 0.0 for i in range(len(pids))])
    auc_nor = y69.delong_paired_test(y, t1_fu, nor_fu)["auc_fusion"]
    auc_p2 = y69.delong_paired_test(y, t1_fu, t1_p2)["auc_fusion"]
    return {
        "rank_metric": round(m["rank_metric"], 4),
        "auc_top1": round(m["auc"], 4),
        "auc_noisy_or": auc_nor,
        "tda_only_auc": auc_p2,
        "s025": round(m["sens"]["0.25"], 4),
    }, t1_fu, y


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    t0 = time.time()
    d = np.load(OUT_DIR / "v7_oof_cache.npz", allow_pickle=True)
    z71 = np.load(OUT_DIR / "v7_1_tda_fixed_cache.npz", allow_pickle=True)

    tr_pids = [str(p) for p in d["tr_pids"]]
    va_pids = [str(p) for p in d["va_pids"]]
    te_pids = [str(p) for p in d["te_pids"]]
    js_pids = [str(p) for p in d["js_pids"]]

    y_tr = v70._cand_labels(tr_pids, d["tr_off"], d["tr_cx"], d["tr_cy"])
    y_va = v70._cand_labels(va_pids, d["va_off"], d["va_cx"], d["va_cy"])
    y_te = v70._cand_labels(te_pids, d["te_off"], d["te_cx"], d["te_cy"])
    y_js = v70._cand_labels(js_pids, d["js_off"], d["js_cx"], d["js_cy"])

    va_s1, te_s1, js_s1 = d["va_s1"], d["te_s1"], d["js_s1"]

    # 1) Baseline l2=0.0 (kayıtlı V7.1)
    b0 = joblib.load(CKPT_DIR / "stage2_oof_tda_v71.joblib")
    p_va_0 = b0["hgb"].predict_proba(b0["scaler"].transform(z71["va_tda"].astype(np.float32)))[:, 1].astype(np.float32)
    p_te_0 = b0["hgb"].predict_proba(b0["scaler"].transform(z71["te_tda"].astype(np.float32)))[:, 1].astype(np.float32)
    p_js_0 = b0["hgb"].predict_proba(b0["scaler"].transform(z71["js_tda"].astype(np.float32)))[:, 1].astype(np.float32)

    results = {}
    t1_cache = {}
    m_va_0, _, _ = _eval_quick(va_pids, d["va_off"], d["va_cx"], d["va_cy"], va_s1, p_va_0, b0["ref_raw"])
    m_te_0, t1_te_0, y_pat_te = _eval_quick(te_pids, d["te_off"], d["te_cx"], d["te_cy"], te_s1, p_te_0, b0["ref_raw"])
    m_js_0, t1_js_0, y_pat_js = _eval_quick(js_pids, d["js_off"], d["js_cx"], d["js_cy"], js_s1, p_js_0, b0["ref_raw"])
    results["l2_0.0"] = {
        "n_features": 1600, "val693": m_va_0, "test734": m_te_0, "jsrt242": m_js_0,
        "ece_raw": {"test734": round(v70.compute_ece(y_te, p_te_0), 5), "jsrt242": round(v70.compute_ece(y_js, p_js_0), 5)},
    }
    print(f"  l2=0.0 (1600D) | val={m_va_0['rank_metric']} | test={m_te_0['rank_metric']} (AUC={m_te_0['auc_top1']}) | "
          f"jsrt={m_js_0['rank_metric']} (AUC={m_js_0['auc_top1']})", flush=True)

    # 2) VarianceThreshold(1e-6) + StandardScaler (tek seferde hazırla)
    X_tr = z71["tr_tda"].astype(np.float32)
    vt = VarianceThreshold(threshold=1e-6).fit(X_tr)
    keep = vt.get_support()
    n_keep = int(keep.sum())
    print(f"  VarianceThreshold(1e-6): 1600 → {n_keep} aktif özellik ({1600 - n_keep} ölü piksel atıldı)", flush=True)

    X_tr_k = X_tr[:, keep].copy()
    del X_tr
    gc.collect()
    sc = StandardScaler(copy=False)
    for s_i in range(0, len(X_tr_k), 25000):
        sc.partial_fit(X_tr_k[s_i:s_i + 25000])
    for s_i in range(0, len(X_tr_k), 25000):
        X_tr_k[s_i:s_i + 25000] = sc.transform(X_tr_k[s_i:s_i + 25000])

    X_va_k = sc.transform(z71["va_tda"][:, keep].astype(np.float32))
    X_te_k = sc.transform(z71["te_tda"][:, keep].astype(np.float32))
    X_js_k = sc.transform(z71["js_tda"][:, keep].astype(np.float32))

    for l2 in (1.0, 5.0):
        ta = time.time()
        hgb = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, l2_regularization=l2,
            class_weight="balanced", random_state=SEED,
        )
        hgb.fit(X_tr_k, y_tr)
        fit_s = round(time.time() - ta, 1)

        p_va = hgb.predict_proba(X_va_k)[:, 1].astype(np.float32)
        p_te = hgb.predict_proba(X_te_k)[:, 1].astype(np.float32)
        p_js = hgb.predict_proba(X_js_k)[:, 1].astype(np.float32)

        ref = {
            "w": v70.FUSION_W,
            "s1_mean": float(va_s1.mean()), "s1_std": float(va_s1.std()),
            "p2_mean": float(p_va.mean()), "p2_std": float(p_va.std()),
        }
        m_va, _, _ = _eval_quick(va_pids, d["va_off"], d["va_cx"], d["va_cy"], va_s1, p_va, ref)
        m_te, t1_te, _ = _eval_quick(te_pids, d["te_off"], d["te_cx"], d["te_cy"], te_s1, p_te, ref)
        m_js, t1_js, _ = _eval_quick(js_pids, d["js_off"], d["js_cx"], d["js_cy"], js_s1, p_js, ref)

        dl_te = y69.delong_paired_test(y_pat_te, t1_te_0, t1_te)
        dl_js = y69.delong_paired_test(y_pat_js, t1_js_0, t1_js)

        platt = v70.fit_platt(p_va, y_va)
        p_te_cal = v70.apply_platt(platt, p_te)
        p_js_cal = v70.apply_platt(platt, p_js)

        results[f"l2_{l2}"] = {
            "n_features": n_keep, "fit_seconds": fit_s,
            "val693": m_va, "test734": m_te, "jsrt242": m_js,
            "delong_vs_l2_0": {"test734": dl_te, "jsrt242": dl_js},
            "ece_raw": {"test734": round(v70.compute_ece(y_te, p_te), 5), "jsrt242": round(v70.compute_ece(y_js, p_js), 5)},
            "ece_platt": {"test734": round(v70.compute_ece(y_te, p_te_cal), 5), "jsrt242": round(v70.compute_ece(y_js, p_js_cal), 5)},
        }
        print(f"  l2={l2} ({n_keep}D, {fit_s}s) | val={m_va['rank_metric']} | test={m_te['rank_metric']} "
              f"(AUC={m_te['auc_top1']}, p={dl_te['p_value']:.3f}) | "
              f"jsrt={m_js['rank_metric']} (AUC={m_js['auc_top1']}, p={dl_js['p_value']:.3f})", flush=True)

    OUT_JSON.write_text(json.dumps({"total_seconds": round(time.time() - t0, 1), "results": results},
                                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kaydedildi: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
