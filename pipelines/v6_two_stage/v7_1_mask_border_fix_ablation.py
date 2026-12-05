"""V7.1 — Akciğer Maskesi Sınırı Düzeltmesi (0 → 255) Elma-Elma Ablasyonu.

Mevcut `artifacts/v7_oof_nojsrt/v7_oof_cache.npz` içindeki BİREBİR AYNI 5-fold OOF
Aşama-1 aday koordinatlarını `(cx, cy, s1)` kullanır (Aşama-1 yeniden eğitilmez!).
Yalnızca düzeltilmiş `ZoneTDAExtractor` (`filtration = 255` akciğer dışında → sol üst
`birth=0, pers=220` artefaktı yok) ile saf 1.600D TDA çıkarılır, aynı HGB + Platt
eğitilir ve **V7.0 (eski 0 sınırı) vs. V7.1 (düzeltilmiş 255 sınırı)** kafa kafaya
DeLong testiyle kıyaslanır.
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

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import brier_score_loss  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import common  # noqa: E402
import v6_1_stage2 as s2  # noqa: E402
import v6_9y_hypothesis_tests as y69  # noqa: E402
import v7_0_oof_nojsrt_master as v70  # noqa: E402
from node21_tda.features.extractor import ZoneTDAExtractor  # noqa: E402

OUT_DIR = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt"
CKPT_DIR = OUT_DIR / "checkpoints"
CACHE_V70 = OUT_DIR / "v7_oof_cache.npz"
CACHE_V71 = OUT_DIR / "v7_1_tda_fixed_cache.npz"
REPORT_V71 = OUT_DIR / "v7_1_mask_border_fix_report.json"
SEED = 42


def _unpack_cands(d, prefix: str) -> tuple[list[str], dict[str, list[tuple]]]:
    pids = [str(p) for p in d[f"{prefix}_pids"]]
    off, cx, cy, s1 = d[f"{prefix}_off"], d[f"{prefix}_cx"], d[f"{prefix}_cy"], d[f"{prefix}_s1"]
    cands = {}
    for i, pid in enumerate(pids):
        lo, hi = int(off[i]), int(off[i + 1])
        cands[pid] = [(float(cx[j]), float(cy[j]), float(s1[j])) for j in range(lo, hi)]
    return pids, cands


def _tda_only_worker(args):
    pid, cs, ranges = args
    img = common.load_image(pid)
    mask = common.load_lung_mask(pid)
    p1, p99 = common.get_lung_p1p99()[pid]
    canon = common.canonicalize(img, mask, float(p1), float(p99))
    ex = ZoneTDAExtractor(s2._settings(ranges))
    out = np.zeros((len(cs), 1600), dtype=np.float32)
    for i, (cx, cy, _s) in enumerate(cs):
        v_in, _ = ex.extract(s2._crop(canon, cx, cy, s2.INNER))
        v_out, _ = ex.extract(s2._crop(canon, cx, cy, s2.OUTER))
        out[i] = np.concatenate([v_in, v_out])
    return pid, out


def extract_tda_only(pids: list[str], cands: dict, ranges: dict, tag: str) -> np.ndarray:
    jobs = [(pid, cands[pid], ranges) for pid in pids]
    res = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, (pid, arr) in enumerate(pool.map(_tda_only_worker, jobs), 1):
            res[pid] = arr
            if idx % 400 == 0:
                print(f"    TDA-fixed {tag} {idx}/{len(pids)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"    TDA-fixed {tag}: {len(pids)} hasta tamamlandı ({time.time() - t0:.1f}s)", flush=True)
    return np.concatenate([res[p] for p in pids], axis=0).astype(np.float32)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    t_all = time.time()
    print("=== V7.1 — Maske Sınırı Düzeltmesi (0 → 255) Elma-Elma Ablasyonu ===", flush=True)
    d = np.load(CACHE_V70, allow_pickle=True)

    tr_pids, tr_cands = _unpack_cands(d, "tr")
    va_pids, va_cands = _unpack_cands(d, "va")
    te_pids, te_cands = _unpack_cands(d, "te")
    js_pids, js_cands = _unpack_cands(d, "js")

    if not CACHE_V71.exists():
        print("\n[1] Düzeltilmiş PI aralıkları (0-JSRT OOF train adaylarından)...", flush=True)
        pos_tr = [p for p in tr_pids if len(common.load_gt(p)) > 0 and tr_cands.get(p)][:20]
        sample = [(p, tr_cands[p]) for p in pos_tr]
        ranges = s2.derive_ranges(sample)
        print(f"    V7.1 PI aralıkları (255 sınırı): {ranges}", flush=True)

        print("\n[2] Sadece düzeltilmiş 1.600D TDA çıkarılıyor (8 iş parçacığı)...", flush=True)
        tr_tda = extract_tda_only(tr_pids, tr_cands, ranges, "oof_train")
        va_tda = extract_tda_only(va_pids, va_cands, ranges, "val")
        te_tda = extract_tda_only(te_pids, te_cands, ranges, "test734")
        js_tda = extract_tda_only(js_pids, js_cands, ranges, "jsrt242")
        np.savez_compressed(
            CACHE_V71,
            ranges_json=np.asarray(json.dumps(ranges)),
            tr_tda=tr_tda, va_tda=va_tda, te_tda=te_tda, js_tda=js_tda,
        )
        print(f"    Kaydedildi: {CACHE_V71}", flush=True)
    else:
        print("\n[1-2] Önbellek mevcut, yükleniyor...", flush=True)
        z71 = np.load(CACHE_V71, allow_pickle=True)
        ranges = json.loads(str(z71["ranges_json"]))
        tr_tda, va_tda, te_tda, js_tda = z71["tr_tda"], z71["va_tda"], z71["te_tda"], z71["js_tda"]

    print("\n[3] V7.1 HGB + Platt eğitimi ve V7.0 ile kafa kafaya kıyas...", flush=True)
    y_tr = v70._cand_labels(tr_pids, d["tr_off"], d["tr_cx"], d["tr_cy"])
    y_va = v70._cand_labels(va_pids, d["va_off"], d["va_cx"], d["va_cy"])
    y_te = v70._cand_labels(te_pids, d["te_off"], d["te_cx"], d["te_cy"])
    y_js = v70._cand_labels(js_pids, d["js_off"], d["js_cx"], d["js_cy"])

    sc = StandardScaler(copy=False)
    for s_i in range(0, len(tr_tda), 25000):
        sc.partial_fit(tr_tda[s_i:s_i + 25000])
    for s_i in range(0, len(tr_tda), 25000):
        tr_tda[s_i:s_i + 25000] = sc.transform(tr_tda[s_i:s_i + 25000])

    hgb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=SEED,
    )
    hgb.fit(tr_tda, y_tr)
    del tr_tda
    gc.collect()

    p_va = hgb.predict_proba(sc.transform(va_tda))[:, 1].astype(np.float32)
    p_te = hgb.predict_proba(sc.transform(te_tda))[:, 1].astype(np.float32)
    p_js = hgb.predict_proba(sc.transform(js_tda))[:, 1].astype(np.float32)

    platt = v70.fit_platt(p_va, y_va)
    p_va_cal = v70.apply_platt(platt, p_va)
    p_te_cal = v70.apply_platt(platt, p_te)
    p_js_cal = v70.apply_platt(platt, p_js)

    va_s1, te_s1, js_s1 = d["va_s1"], d["te_s1"], d["js_s1"]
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

    joblib.dump(
        {"scaler": sc, "hgb": hgb, "platt": platt, "ranges": ranges,
         "ref_raw": ref_raw, "ref_cal": ref_cal, "feature_key": "tda_v71_border255"},
        CKPT_DIR / "stage2_oof_tda_v71.joblib",
    )

    # Eski V7.0 skorlarını da yükle (DeLong V7.1 vs V7.0 için)
    b70 = joblib.load(CKPT_DIR / "stage2_oof_tda.joblib")
    p_te_70 = b70["hgb"].predict_proba(b70["scaler"].transform(d["te_tda"].astype(np.float32)))[:, 1].astype(np.float32)
    p_js_70 = b70["hgb"].predict_proba(b70["scaler"].transform(d["js_tda"].astype(np.float32)))[:, 1].astype(np.float32)
    fu_te_70 = v70.fuse_z(te_s1, p_te_70, b70["ref_raw"])
    fu_js_70 = v70.fuse_z(js_s1, p_js_70, b70["ref_raw"])

    fu_te_71 = v70.fuse_z(te_s1, p_te, ref_raw)
    fu_js_71 = v70.fuse_z(js_s1, p_js, ref_raw)
    fu_te_71_cal = v70.fuse_z(te_s1, p_te_cal, ref_cal)
    fu_js_71_cal = v70.fuse_z(js_s1, p_js_cal, ref_cal)

    res_js = v70.evaluate_cohort(
        "242 Pure JSRT (V7.1 Border=255 vs V7.0 Border=0)", js_pids,
        d["js_off"], d["js_cx"], d["js_cy"], js_s1,
        {"v70_fusion": fu_js_70, "v71_tda_only": p_js, "v71_fusion": fu_js_71, "v71_fusion_platt": fu_js_71_cal},
        include_macro=False,
    )
    res_te = v70.evaluate_cohort(
        "734 NODE21 Test (V7.1 Border=255 vs V7.0 Border=0)", te_pids,
        d["te_off"], d["te_cx"], d["te_cy"], te_s1,
        {"v70_fusion": fu_te_70, "v71_tda_only": p_te, "v71_fusion": fu_te_71, "v71_fusion_platt": fu_te_71_cal},
        include_macro=True,
    )

    def _delong_pair(pids, off, sc_a, sc_b):
        y = np.array([1 if len(common.load_gt(p)) > 0 else 0 for p in pids], dtype=int)
        t1_a = np.array([sc_a[int(off[i]):int(off[i+1])].max() if off[i+1] > off[i] else 0.0 for i in range(len(pids))])
        t1_b = np.array([sc_b[int(off[i]):int(off[i+1])].max() if off[i+1] > off[i] else 0.0 for i in range(len(pids))])
        nor_a = np.array([y69._noisy_or(sc_a[int(off[i]):int(off[i+1])]) for i in range(len(pids))])
        nor_b = np.array([y69._noisy_or(sc_b[int(off[i]):int(off[i+1])]) for i in range(len(pids))])
        return {
            "top1": y69.delong_paired_test(y, t1_a, t1_b),
            "noisy_or": y69.delong_paired_test(y, nor_a, nor_b),
        }

    report = {
        "experiment": "V7.1_mask_border_fix_255",
        "total_seconds": round(time.time() - t_all, 1),
        "ranges_v71": ranges,
        "calibration": {
            "test734_raw": {"ece": round(v70.compute_ece(y_te, p_te), 5), "brier": round(float(brier_score_loss(y_te, p_te)), 5)},
            "test734_platt": {"ece": round(v70.compute_ece(y_te, p_te_cal), 5), "brier": round(float(brier_score_loss(y_te, p_te_cal)), 5)},
            "jsrt242_raw": {"ece": round(v70.compute_ece(y_js, p_js), 5), "brier": round(float(brier_score_loss(y_js, p_js)), 5)},
            "jsrt242_platt": {"ece": round(v70.compute_ece(y_js, p_js_cal), 5), "brier": round(float(brier_score_loss(y_js, p_js_cal)), 5)},
        },
        "delong_v71_vs_v70": {
            "jsrt242_fusion": _delong_pair(js_pids, d["js_off"], fu_js_70, fu_js_71),
            "jsrt242_tda_only": _delong_pair(js_pids, d["js_off"], p_js_70, p_js),
            "test734_fusion": _delong_pair(te_pids, d["te_off"], fu_te_70, fu_te_71),
            "test734_tda_only": _delong_pair(te_pids, d["te_off"], p_te_70, p_te),
        },
        "jsrt242_external": res_js,
        "node21_test734": res_te,
    }
    REPORT_V71.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== V7.1 TAMAMLANDI ({report['total_seconds']/60:.1f} dk) → {REPORT_V71} ===", flush=True)
    print("DeLong V7.1 vs V7.0 (JSRT fusion):", report["delong_v71_vs_v70"]["jsrt242_fusion"]["top1"])
    print("DeLong V7.1 vs V7.0 (Test734 fusion):", report["delong_v71_vs_v70"]["test734_fusion"]["top1"])


if __name__ == "__main__":
    main()
