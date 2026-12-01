"""V6.9y — Nihai Mimari (V6.9m & V6.9r) İstatistiksel Hipotez Testleri:
DeLong Testi (Korelasyonlu ROC-AUC) + Eşleştirilmiş Hasta-Düzeyi Bootstrap (B=2000) + Holm-Bonferroni.

SORU
----
Yalnız 1. katmanı (`Stage-1 Only`) kullanmak ile 1. katmana çoklu aday (top-50) ürettirip
2. katmanda saf 1.600D yerel kübik PH (TDA) ile yeniden puanlamak (`Two-Stage Fusion, w=0.55`)
arasındaki fark istatistiksel olarak anlamlı mı?

KOHORTLAR (yeniden eğitim YOK, seçim YOK — mühürlü önbelleklerden salt son-analiz)
-----------------------------------------------------------------------------------
1. NODE21 Kilitli Test (`V6.9m`, 734 hasta: 172 pozitif, 562 kontrol, 229 lezyon)
2. 242 Saf JSRT LOSO (`V6.9r`, 242 hasta: 149 pozitif, 93 kontrol, 149 lezyon, %100 dış kaynak)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import common  # noqa: E402
from v6_6_optimization_audit import iou, official_metric  # noqa: E402

ART = PROJECT_ROOT / "artifacts" / "v6_two_stage"
CKPT = ART / "checkpoints"
OUT = ART / "v6_9y_hypothesis_tests.json"

BOX_HALF = 28.0
N_BOOT = 2000
SEED = 42


# --------------------------------------------------------------------------- #
# Sun & Xu (2014) Fast Exact DeLong Test for Two Correlated ROC Curves
# --------------------------------------------------------------------------- #
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted: np.ndarray, label_1_count: int):
    """preds_sorted: shape (k, n_samples), positives first (first m columns)."""
    m = label_1_count
    n = preds_sorted.shape[1] - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    k = preds_sorted.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted[r, :])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, cov


def delong_paired_test(y_true: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> dict:
    """Two-sided DeLong test for H0: AUC(s_b) == AUC(s_a) on paired patients."""
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-y)  # positives first
    y_s = y[order]
    m = int(y_s.sum())
    preds = np.vstack([np.asarray(s_a, dtype=np.float64)[order],
                       np.asarray(s_b, dtype=np.float64)[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[1] - aucs[0])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = math.sqrt(max(var_diff, 1e-15))
    z = diff / se
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    ci_lo = diff - 1.959963984540054 * se
    ci_hi = diff + 1.959963984540054 * se
    return {
        "auc_stage1": round(float(aucs[0]), 4),
        "auc_fusion": round(float(aucs[1]), 4),
        "delta_auc": round(diff, 4),
        "se_delta": round(se, 4),
        "ci95_delong": [round(ci_lo, 4), round(ci_hi, 4)],
        "z_stat": round(z, 3),
        "p_value": p_val,
    }


def _noisy_or(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    ss = np.sort(arr)[::-1][:5]
    return float(1.0 - np.prod(1.0 - np.clip(ss, 0.0, 1.0)))


def _precompute_patient_records(pids, off, cx, cy, s1, fus, gts_tuples):
    """Precompute per-patient candidate hit status (IoU >= 0.20) for ultra-fast paired bootstrap."""
    recs = []
    for p_i, pid in enumerate(pids):
        a, b = int(off[p_i]), int(off[p_i + 1])
        gt_list = gts_tuples[pid]
        s1_p = s1[a:b]
        fu_p = fus[a:b]
        cx_p = cx[a:b]
        cy_p = cy[a:b]

        # For each candidate, find best matching GT index (-1 if none >= 0.20)
        gt_idx = np.full(b - a, -1, dtype=np.int32)
        if gt_list and (b > a):
            for k in range(b - a):
                pbox = (float(cx_p[k]) - BOX_HALF, float(cy_p[k]) - BOX_HALF,
                        float(cx_p[k]) + BOX_HALF, float(cy_p[k]) + BOX_HALF)
                best_j, best_v = -1, 0.0
                for j, gbox in enumerate(gt_list):
                    v = iou(pbox, gbox)
                    if v > best_v:
                        best_v, best_j = v, j
                if best_v >= 0.20:
                    gt_idx[k] = best_j

        recs.append({
            "pid": pid,
            "y": 1 if gt_list else 0,
            "n_les": len(gt_list),
            "s1_top1": float(s1_p.max()) if len(s1_p) else 0.0,
            "fu_top1": float(fu_p.max()) if len(fu_p) else 0.0,
            "s1_nor": _noisy_or(s1_p),
            "fu_nor": _noisy_or(fu_p),
            "s1": s1_p,
            "fu": fu_p,
            "gt_idx": gt_idx,
        })
    return recs


def _eval_sample_fast(recs: list[dict], indices: np.ndarray, key: str):
    """Compute exact patient Top-1 AUC, S@0.25, S@0.50, and rank_metric on a bootstrap patient sample."""
    n_img = len(indices)
    y_arr = np.empty(n_img, dtype=np.int8)
    ps_arr = np.empty(n_img, dtype=np.float64)
    n_les_tot = 0

    all_sc = []
    all_slot = []
    all_gt = []

    top1_k = "s1_top1" if key == "s1" else "fu_top1"
    for slot, idx in enumerate(indices):
        r = recs[idx]
        y_arr[slot] = r["y"]
        ps_arr[slot] = r[top1_k]
        n_les_tot += r["n_les"]
        sc_p = r[key]
        if len(sc_p):
            all_sc.append(sc_p)
            all_slot.append(np.full(len(sc_p), slot, dtype=np.int32))
            all_gt.append(r["gt_idx"])

    # Fast ROC-AUC
    P = int(y_arr.sum())
    N = n_img - P
    order = np.argsort(-ps_arr)
    yy = y_arr[order]
    tpr = np.concatenate([[0.0], np.cumsum(yy) / P])
    fpr = np.concatenate([[0.0], np.cumsum(1 - yy) / N])
    auc = float(np.trapezoid(tpr, fpr))

    # Fast FROC S@0.25 and S@0.50 (exact matching)
    sc_cat = np.concatenate(all_sc)
    sl_cat = np.concatenate(all_slot)
    gt_cat = np.concatenate(all_gt)
    ord_c = np.argsort(-sc_cat)

    fp_lim_25 = 0.25 * n_img
    fp_lim_50 = 0.50 * n_img
    matched = set()
    fp = 0
    tp = 0
    s025 = 0.0
    s050 = 0.0

    for idx_c in ord_c:
        g = int(gt_cat[idx_c])
        if g >= 0:
            pair = (int(sl_cat[idx_c]), g)
            if pair not in matched:
                matched.add(pair)
                tp += 1
                if fp <= fp_lim_25:
                    s025 = tp / n_les_tot
                if fp <= fp_lim_50:
                    s050 = tp / n_les_tot
            else:
                fp += 1
        else:
            fp += 1
        if fp > fp_lim_50:
            break

    rm = 0.75 * auc + 0.25 * s025
    return auc, s025, s050, rm


def paired_bootstrap_eval(recs: list[dict], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.array([i for i, r in enumerate(recs) if r["y"] == 1], dtype=np.int32)
    neg_idx = np.array([i for i, r in enumerate(recs) if r["y"] == 0], dtype=np.int32)
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    d_auc = np.empty(n_boot, dtype=np.float64)
    d_s25 = np.empty(n_boot, dtype=np.float64)
    d_s50 = np.empty(n_boot, dtype=np.float64)
    d_rm = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        samp = np.concatenate([
            rng.choice(pos_idx, size=n_pos, replace=True),
            rng.choice(neg_idx, size=n_neg, replace=True),
        ])
        a1, s25_1, s50_1, rm1 = _eval_sample_fast(recs, samp, "s1")
        a2, s25_2, s50_2, rm2 = _eval_sample_fast(recs, samp, "fu")
        d_auc[b] = a2 - a1
        d_s25[b] = s25_2 - s25_1
        d_s50[b] = s50_2 - s50_1
        d_rm[b] = rm2 - rm1

    def summarize(arr: np.ndarray) -> dict:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_pos = float(np.mean(arr <= 0.0))
        p_neg = float(np.mean(arr >= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        return {
            "mean_delta": round(float(arr.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_two_sided": round(p_two, 5),
            "prob_fusion_better": round(float(np.mean(arr > 0.0)), 4),
        }

    return {
        "reps": n_boot,
        "seed": seed,
        "delta_auc_top1": summarize(d_auc),
        "delta_s025": summarize(d_s25),
        "delta_s050": summarize(d_s50),
        "delta_rank_metric": summarize(d_rm),
    }


def _flat(scores, pids, off, cx, cy):
    out = []
    for p_i in range(len(pids)):
        for i in range(int(off[p_i]), int(off[p_i + 1])):
            out.append((float(scores[i]), str(pids[p_i]), float(cx[i]), float(cy[i]), 0.0))
    return out


def run_cohort_v69m() -> dict:
    print("\n[1] NODE21 Locked Test (V6.9m, 734 patients, Pure 1600 TDA)...", flush=True)
    seal = json.loads((ART / "v6_9m_pure1600_seal.json").read_text(encoding="utf-8"))
    z = np.load(ART / "_v6_9m_test_cache.npz", allow_pickle=True)
    bundle = joblib.load(CKPT / "stage2_foundation_tda_hgb_pure1600.joblib")

    pids = [str(p) for p in z["te_pids"]]
    off = z["te_off"]
    cx, cy = z["te_cx"], z["te_cy"]
    s1 = z["te_s1"].astype(np.float32)
    p_tda = bundle["hgb"].predict_proba(bundle["scaler"].transform(z["te_tda"].astype(np.float32)))[:, 1].astype(np.float32)
    ref = seal["fusion"]["z_ref_pure1600"]
    w = float(ref["w"])
    fus = 1.0 / (1.0 + np.exp(-(w * ((s1 - ref["s1_mean"]) / ref["s1_std"]) + (1.0 - w) * ((p_tda - ref["tda_mean"]) / ref["tda_std"]))))

    gts_raw = {p: common.load_gt(p) for p in pids}
    gts_tuples = {p: [(g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]) for g in gts_raw[p]] for p in pids}
    is_nod = {p: bool(gts_tuples[p]) for p in pids}
    n_les = sum(len(v) for v in gts_tuples.values())

    m_s1 = official_metric(_flat(s1, pids, off, cx, cy), len(pids), n_les, gts_tuples, is_nod, pids, box_half=BOX_HALF)
    m_fu = official_metric(_flat(fus, pids, off, cx, cy), len(pids), n_les, gts_tuples, is_nod, pids, box_half=BOX_HALF)
    print(f"    Point check: S1 rank={m_s1['rank_metric']:.4f} AUC={m_s1['auc']:.4f} S@25={m_s1['sens']['0.25']:.4f} | "
          f"FUS rank={m_fu['rank_metric']:.4f} AUC={m_fu['auc']:.4f} S@25={m_fu['sens']['0.25']:.4f}", flush=True)
    assert abs(m_fu["rank_metric"] - 0.9047) < 1e-4

    recs = _precompute_patient_records(pids, off, cx, cy, s1, fus, gts_tuples)
    y_true = np.array([r["y"] for r in recs], dtype=int)
    dl_top1 = delong_paired_test(y_true, [r["s1_top1"] for r in recs], [r["fu_top1"] for r in recs])
    dl_nor = delong_paired_test(y_true, [r["s1_nor"] for r in recs], [r["fu_nor"] for r in recs])
    boot = paired_bootstrap_eval(recs)

    return {
        "n_patients": len(pids),
        "n_positives": int(y_true.sum()),
        "n_controls": int((1 - y_true).sum()),
        "n_lesions": n_les,
        "point_official": {
            "stage1": {"auc": round(m_s1["auc"], 4), "s025": round(m_s1["sens"]["0.25"], 4), "s050": round(m_s1["sens"]["0.5"], 4), "rank_metric": round(m_s1["rank_metric"], 4)},
            "fusion": {"auc": round(m_fu["auc"], 4), "s025": round(m_fu["sens"]["0.25"], 4), "s050": round(m_fu["sens"]["0.5"], 4), "rank_metric": round(m_fu["rank_metric"], 4)},
        },
        "delong_top1": dl_top1,
        "delong_noisy_or": dl_nor,
        "paired_bootstrap": boot,
    }


def run_cohort_v69r() -> dict:
    print("\n[2] 242 Pure JSRT External LOSO (V6.9r, 0 JSRT in train, Pure 1600 TDA)...", flush=True)
    z = np.load(ART / "_v6_9r_cache.npz", allow_pickle=True)
    bundle = joblib.load(CKPT / "stage2_nojsrt_full_tda_hgb_pure1600.joblib")

    jp_pids = [str(p) for p in z["jp_pids"]]
    jn_pids = [str(p) for p in z["jn_pids"]]
    pids = jp_pids + jn_pids

    s1 = np.concatenate([z["jp_s1"], z["jn_s1"]]).astype(np.float32)
    X_tda = np.concatenate([z["jp_tda"], z["jn_tda"]], axis=0).astype(np.float32)
    cx = np.concatenate([z["jp_cx"], z["jn_cx"]]).astype(np.float32)
    cy = np.concatenate([z["jp_cy"], z["jn_cy"]]).astype(np.float32)
    n_jp = int(z["jp_off"][-1])
    off = np.concatenate([z["jp_off"][:-1], z["jn_off"] + n_jp])

    p_tda = bundle["hgb"].predict_proba(bundle["scaler"].transform(X_tda))[:, 1].astype(np.float32)
    ref = bundle["fusion_ref"]
    w = float(ref["w"])
    fus = 1.0 / (1.0 + np.exp(-(w * ((s1 - ref["s1_mean"]) / ref["s1_std"]) + (1.0 - w) * ((p_tda - ref["tda_mean"]) / ref["tda_std"]))))

    gts_raw = {p: common.load_gt(p) for p in pids}
    gts_tuples = {p: [(g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]) for g in gts_raw[p]] for p in pids}
    is_nod = {p: bool(gts_tuples[p]) for p in pids}
    n_les = sum(len(v) for v in gts_tuples.values())

    m_s1 = official_metric(_flat(s1, pids, off, cx, cy), len(pids), n_les, gts_tuples, is_nod, pids, box_half=BOX_HALF)
    m_fu = official_metric(_flat(fus, pids, off, cx, cy), len(pids), n_les, gts_tuples, is_nod, pids, box_half=BOX_HALF)
    print(f"    Point check: S1 rank={m_s1['rank_metric']:.4f} AUC={m_s1['auc']:.4f} S@25={m_s1['sens']['0.25']:.4f} | "
          f"FUS rank={m_fu['rank_metric']:.4f} AUC={m_fu['auc']:.4f} S@25={m_fu['sens']['0.25']:.4f}", flush=True)
    assert abs(m_fu["rank_metric"] - 0.8206) < 2e-4

    recs = _precompute_patient_records(pids, off, cx, cy, s1, fus, gts_tuples)
    y_true = np.array([r["y"] for r in recs], dtype=int)
    dl_top1 = delong_paired_test(y_true, [r["s1_top1"] for r in recs], [r["fu_top1"] for r in recs])
    dl_nor = delong_paired_test(y_true, [r["s1_nor"] for r in recs], [r["fu_nor"] for r in recs])
    boot = paired_bootstrap_eval(recs)

    return {
        "n_patients": len(pids),
        "n_positives": int(y_true.sum()),
        "n_controls": int((1 - y_true).sum()),
        "n_lesions": n_les,
        "point_official": {
            "stage1": {"auc": round(m_s1["auc"], 4), "s025": round(m_s1["sens"]["0.25"], 4), "s050": round(m_s1["sens"]["0.5"], 4), "rank_metric": round(m_s1["rank_metric"], 4)},
            "fusion": {"auc": round(m_fu["auc"], 4), "s025": round(m_fu["sens"]["0.25"], 4), "s050": round(m_fu["sens"]["0.5"], 4), "rank_metric": round(m_fu["rank_metric"], 4)},
        },
        "delong_top1": dl_top1,
        "delong_noisy_or": dl_nor,
        "paired_bootstrap": boot,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def main() -> None:
    t0 = time.time()
    r_m = run_cohort_v69m()
    r_r = run_cohort_v69r()

    # Holm-Bonferroni across 4 primary tests (DeLong Top-1 AUC & Paired Bootstrap rank_metric on both cohorts)
    primary_names = [
        "NODE21_734_DeLong_AUC_Top1",
        "NODE21_734_Boot_rank_metric",
        "PureJSRT_242_DeLong_AUC_Top1",
        "PureJSRT_242_Boot_rank_metric",
    ]
    raw_p = [
        r_m["delong_top1"]["p_value"],
        r_m["paired_bootstrap"]["delta_rank_metric"]["p_two_sided"],
        r_r["delong_top1"]["p_value"],
        r_r["paired_bootstrap"]["delta_rank_metric"]["p_two_sided"],
    ]
    adj_p = holm_adjust(raw_p)
    holm = {k: {"raw_p": rp, "holm_p": ap, "significant_005": ap < 0.05}
            for k, rp, ap in zip(primary_names, raw_p, adj_p)}

    report = {
        "experiment": "V6.9y-hypothesis-tests",
        "question": "Stage-1 Only vs Two-Stage Fusion (Stage-1 top-50 + Stage-2 Pure 1600D TDA, w=0.55) istatistiksel anlamlılık testleri",
        "methods": "Exact two-sided DeLong test (Sun & Xu 2014) + Stratified Paired Patient Bootstrap (B=2000, seed=42) + Holm-Bonferroni",
        "node21_locked_test_v69m": r_m,
        "pure_jsrt_242_loso_v69r": r_r,
        "holm_bonferroni_primary": holm,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print("V6.9y SUMMARY — STAGE-1 ONLY vs TWO-STAGE FUSION (PURE 1600 TDA)")
    print("=" * 92)
    for label, r in [("NODE21 Locked Test (734)", r_m), ("Pure JSRT LOSO (242)", r_r)]:
        dl1 = r["delong_top1"]
        dln = r["delong_noisy_or"]
        bt = r["paired_bootstrap"]
        print(f"\n>>> {label}:")
        print(f"  DeLong Top-1 AUC : {dl1['auc_stage1']:.4f} -> {dl1['auc_fusion']:.4f} | Δ={dl1['delta_auc']:+.4f} 95%CI={dl1['ci95_delong']} | z={dl1['z_stat']:.3f}, p={dl1['p_value']:.3e}")
        print(f"  DeLong Noisy-OR  : {dln['auc_stage1']:.4f} -> {dln['auc_fusion']:.4f} | Δ={dln['delta_auc']:+.4f} 95%CI={dln['ci95_delong']} | z={dln['z_stat']:.3f}, p={dln['p_value']:.3e}")
        print(f"  Boot Δrank_metric: mean={bt['delta_rank_metric']['mean_delta']:+.4f} 95%CI={bt['delta_rank_metric']['ci95']} | p={bt['delta_rank_metric']['p_two_sided']:.5f} (P>0={bt['delta_rank_metric']['prob_fusion_better']:.4f})")
        print(f"  Boot ΔS@0.25     : mean={bt['delta_s025']['mean_delta']:+.4f} 95%CI={bt['delta_s025']['ci95']} | p={bt['delta_s025']['p_two_sided']:.5f} (P>0={bt['delta_s025']['prob_fusion_better']:.4f})")
        print(f"  Boot ΔS@0.50     : mean={bt['delta_s050']['mean_delta']:+.4f} 95%CI={bt['delta_s050']['ci95']} | p={bt['delta_s050']['p_two_sided']:.5f}")
    print("\nHolm-Bonferroni (4 primary tests):")
    for k, v in holm.items():
        print(f"  {k:<32}: raw_p={v['raw_p']:.3e}, holm_p={v['holm_p']:.3e}, sig={v['significant_005']}")
    print(f"\nSaved to {OUT} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
