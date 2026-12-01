"""V6.9w — V6.9m (Saf 1.600 TDA) Kilitli Test Kaynak-Bazlı (Per-Source) ve Eşit-Ağırlıklı (Macro) Denetim.

AMACI
-----
Mühürlü kilitli test setinde (734 hasta: 172 pozitif, 562 kontrol) doğal kaynak dağılımı
büyük kaynakların (chestxray14: 89, padchest: 58) lehine ağırlık taşır. Bu betik,
**hiçbir yeni eğitim veya hiperparametre seçimi yapmadan**, zaten mühürlenmiş olan
`V6.9m` (saf 1.600 TDA + Foundation Stage-1) tahminlerini 4 kaynak (`chestxray14`,
`padchest`, `jsrt`, `openi`) bazında ayrıştırır ve **4 kaynak eşit ağırlıklı (macro-average)**
metrikleri + Aşama-1'e göre TDA kazancını raporlar.

Doğrulama: Tam küme füzyon metrikleri `v6_9m_pure1600_seal.json` ile birebir uyuşmalıdır
(`rank_metric = 0.9047`, `auc = 0.9661`, `S@0.25 = 0.7205`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import common  # noqa: E402
from v6_6_optimization_audit import iou, official_metric  # noqa: E402

ART = PROJECT_ROOT / "artifacts" / "v6_two_stage"
CACHE_TEST = ART / "_v6_9m_test_cache.npz"
SEAL_JSON = ART / "v6_9m_pure1600_seal.json"
BUNDLE_PATH = ART / "checkpoints" / "stage2_foundation_tda_hgb_pure1600.joblib"
OUT_JSON = ART / "v6_9w_per_source_macro.json"

BOX_HALF = 28.0  # 56x56 px (1024 uzayı)
SOURCES = ("chestxray14", "padchest", "jsrt", "openi")
SEEN = {"chestxray14", "padchest"}
UNSEEN = {"jsrt", "openi"}
FROC_PTS = (0.125, 0.25, 0.5)


def _auc(y, s) -> float:
    y, s = np.asarray(y, float), np.asarray(s, float)
    P, N = y.sum(), len(y) - y.sum()
    o = np.argsort(-s)
    yy = y[o]
    tpr = np.concatenate([[0.0], np.cumsum(yy) / P])
    fpr = np.concatenate([[0.0], np.cumsum(1.0 - yy) / N])
    return float(np.trapezoid(tpr, fpr))


def _flat(scores, pids, off, cx, cy):
    out = []
    for p_i in range(len(pids)):
        for i in range(off[p_i], off[p_i + 1]):
            out.append((float(scores[i]), str(pids[p_i]), float(cx[i]), float(cy[i]), 0.0))
    return out


def eval_per_source(scores: np.ndarray, pids: list[str], off: np.ndarray,
                    cx: np.ndarray, cy: np.ndarray, gts: dict[str, list[dict]],
                    src_map: dict[str, str]) -> dict:
    # Patient-level max score & global sorted candidate list
    pscore = {}
    flat = []
    for p_i, pid in enumerate(pids):
        a, b = int(off[p_i]), int(off[p_i + 1])
        if b > a:
            sc_p = scores[a:b]
            pscore[pid] = float(sc_p.max())
            for i in range(a, b):
                flat.append((float(scores[i]), pid, float(cx[i]), float(cy[i])))
        else:
            pscore[pid] = 0.0
    flat.sort(key=lambda t: -t[0])

    ctrl = [p for p in pids if not gts[p]]
    pos_by_src = {s: [] for s in SOURCES}
    for p in pids:
        if gts[p]:
            pos_by_src[src_map[p]].append(p)

    entities = {}
    for s in SOURCES:
        entities[s] = {"pids": pos_by_src[s]}
    entities["SEEN_union"] = {"pids": [p for s in ("chestxray14", "padchest") for p in pos_by_src[s]]}
    entities["UNSEEN_union"] = {"pids": [p for s in ("jsrt", "openi") for p in pos_by_src[s]]}
    entities["ALL_overall"] = {"pids": [p for p in pids if gts[p]]}

    member = {k: set(v["pids"]) for k, v in entities.items()}
    n_les = {k: sum(len(gts[p]) for p in v["pids"]) for k, v in entities.items()}

    # Global FROC sweep (FP rate over ALL 734 test images; TP counted per source)
    matched = {p: set() for p in pids}
    fp = 0
    tp = {k: 0 for k in entities}
    curves = {k: [(0.0, 0.0)] for k in entities}
    n_img = len(pids)

    for _sc, pid, x, y in flat:
        pbox = (x - BOX_HALF, y - BOX_HALF, x + BOX_HALF, y + BOX_HALF)
        best_j, best_v = -1, 0.0
        for j, g in enumerate(gts[pid]):
            if j in matched[pid]:
                continue
            gbox = (g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"])
            v = iou(pbox, gbox)
            if v > best_v:
                best_v, best_j = v, j
        if best_v >= 0.20 and best_j >= 0:
            matched[pid].add(best_j)
            for k in entities:
                if pid in member[k]:
                    tp[k] += 1
                    curves[k].append((fp / n_img, tp[k] / n_les[k]))
        else:
            fp += 1
            for k in entities:
                curves[k].append((fp / n_img, tp[k] / n_les[k]))

    def sens_at(curve, target_fp):
        best = 0.0
        for fpi, s in curve:
            if fpi <= target_fp + 1e-12:
                if s > best:
                    best = s
            else:
                break
        return best

    out = {}
    for k, v in entities.items():
        y_bin = [1] * len(v["pids"]) + [0] * len(ctrl)
        s_bin = [pscore[p] for p in v["pids"]] + [pscore[p] for p in ctrl]
        auc = _auc(y_bin, s_bin)
        sens = {str(pt): round(sens_at(curves[k], pt), 4) for pt in FROC_PTS}
        rm = 0.75 * auc + 0.25 * sens["0.25"]
        out[k] = {
            "n_patients": len(v["pids"]),
            "n_lesions": n_les[k],
            "auc": round(auc, 4),
            "sens": sens,
            "rank_metric": round(rm, 4),
        }

    # 4-source equal-weighted Macro-Average
    macro_auc = float(np.mean([out[s]["auc"] for s in SOURCES]))
    macro_sens = {str(pt): round(float(np.mean([out[s]["sens"][str(pt)] for s in SOURCES])), 4) for pt in FROC_PTS}
    macro_rm = float(np.mean([out[s]["rank_metric"] for s in SOURCES]))
    out["MACRO_4_SOURCES"] = {
        "n_sources": 4,
        "weights": "equal (0.25 each)",
        "auc": round(macro_auc, 4),
        "sens": macro_sens,
        "rank_metric": round(macro_rm, 4),
    }
    return out


def main() -> None:
    seal = json.loads(SEAL_JSON.read_text(encoding="utf-8"))
    z = np.load(CACHE_TEST, allow_pickle=True)
    bundle = joblib.load(BUNDLE_PATH)

    pids = [str(p) for p in z["te_pids"]]
    off = z["te_off"]
    cx = z["te_cx"]
    cy = z["te_cy"]
    s1 = z["te_s1"].astype(np.float32)
    X_tda = z["te_tda"].astype(np.float32)

    sc = bundle["scaler"]
    hgb = bundle["hgb"]
    p_tda = hgb.predict_proba(sc.transform(X_tda))[:, 1].astype(np.float32)

    ref = seal["fusion"]["z_ref_pure1600"]
    w = float(ref["w"])
    z_s1 = (s1 - ref["s1_mean"]) / ref["s1_std"]
    z_tda = (p_tda - ref["tda_mean"]) / ref["tda_std"]
    fused = 1.0 / (1.0 + np.exp(-(w * z_s1 + (1.0 - w) * z_tda)))

    gts = {p: common.load_gt(p) for p in pids}
    src_map = {
        p: str(json.loads((common.PATIENTS_DIR / p / "patient_info.json").read_text(encoding="utf-8")).get("source_dataset"))
        for p in pids
    }

    # Verify exact match with sealed V6.9m report
    gts_tuples = {p: [(g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]) for g in gts[p]] for p in pids}
    n_les_total = sum(len(gts[p]) for p in pids)
    is_nod = {p: bool(gts[p]) for p in pids}
    chk = official_metric(_flat(fused, pids, off, cx, cy), len(pids), n_les_total, gts_tuples, is_nod, pids, box_half=BOX_HALF)
    print(f"SEAL CHECK: rank={chk['rank_metric']:.4f} (expected 0.9047), auc={chk['auc']:.4f} (expected 0.9661), S@0.25={chk['sens']['0.25']:.4f} (expected 0.7205)")
    assert abs(chk["rank_metric"] - seal["arms"]["pure1600"]["fusion"]["rank_metric"]) < 1e-4, "Mismatch with sealed V6.9m!"

    res_s1 = eval_per_source(s1, pids, off, cx, cy, gts, src_map)
    res_tda = eval_per_source(p_tda, pids, off, cx, cy, gts, src_map)
    res_fus = eval_per_source(fused, pids, off, cx, cy, gts, src_map)

    gains = {}
    for k in res_fus:
        gains[k] = {
            "delta_auc": round(res_fus[k]["auc"] - res_s1[k]["auc"], 4),
            "delta_S025": round(res_fus[k]["sens"]["0.25"] - res_s1[k]["sens"]["0.25"], 4),
            "delta_rank": round(res_fus[k]["rank_metric"] - res_s1[k]["rank_metric"], 4),
        }

    report = {
        "experiment": "V6.9w-per-source-macro",
        "model": "V6.9m deployed pure-1600 TDA + Foundation Stage-1 (no retraining, no tuning)",
        "test_patients": len(pids),
        "test_controls": sum(1 for p in pids if not gts[p]),
        "test_positives": sum(1 for p in pids if gts[p]),
        "seal_check": {
            "rank_metric": round(chk["rank_metric"], 4),
            "auc": round(chk["auc"], 4),
            "S025": round(chk["sens"]["0.25"], 4),
            "S050": round(chk["sens"]["0.5"], 4),
        },
        "stage1_only": res_s1,
        "stage2_tda_only": res_tda,
        "fusion_w055": res_fus,
        "gain_fusion_minus_stage1": gains,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== V6.9m LOCKED TEST: PER-SOURCE & 4-SOURCE MACRO-AVERAGE ===")
    print(f"{'Group':<16} {'N(les)':<10} | {'S1 AUC':>7} {'Fus AUC':>7} {'ΔAUC':>7} | {'S1 S@25':>7} {'Fus S@25':>8} {'ΔS25':>7} | {'S1 Rank':>7} {'Fus Rank':>8} {'ΔRank':>7}")
    print("-" * 108)
    for k in ("chestxray14", "padchest", "jsrt", "openi", "SEEN_union", "UNSEEN_union", "ALL_overall", "MACRO_4_SOURCES"):
        a, b, g = res_s1[k], res_fus[k], gains[k]
        nstr = f"{b.get('n_patients', '-')}" + (f"({b.get('n_lesions')})" if "n_lesions" in b else "")
        print(f"{k:<16} {nstr:<10} | {a['auc']:7.4f} {b['auc']:7.4f} {g['delta_auc']:+7.4f} | {a['sens']['0.25']:7.4f} {b['sens']['0.25']:8.4f} {g['delta_S025']:+7.4f} | {a['rank_metric']:7.4f} {b['rank_metric']:8.4f} {g['delta_rank']:+7.4f}")
    print(f"\nSaved to {OUT_JSON}")


if __name__ == "__main__":
    main()
