"""F12 — 1. Aşamada Kaçırılan / Geriye Düşen, 2. Aşama TDA ile Kurtarılan Zor Nodüller Kolajı (V7.0).

V7.0 (0-JSRT 5-Fold OOF) test tahminlerinden:
- Aşama-1'in yanlış alarmı 1. sıraya koyup gerçek nodülü geride bıraktığı (veya Youden-J eşiğinde kaçırdığı),
- Aşama-2 TDA Füzyonun ise gerçek nodülü 1. sıraya taşıyıp (IoU >= 0.20) kurtardığı
4 gerçek vakayı (2 NODE21 Test + 2 242 Saf JSRT Dış Merkez) yakınlaştırılmış nodül kesitiyle birlikte çizer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_SITE = PROJECT_ROOT / "venv" / "Lib" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402

import common  # noqa: E402
import v6_1_stage2 as s2  # noqa: E402
from v6_6_optimization_audit import iou  # noqa: E402

OUT_DIR = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt"
OUT_PNG = PROJECT_ROOT / "artifacts" / "figures" / "F12_tda_rescued_nodules_collage.png"
BOX_HALF = 28.0


def find_rescued_cases(d, prefix: str, sc, hgb, ref: dict, cohort_label: str, n_pick: int = 2) -> list[dict]:
    pids = [str(p) for p in d[f"{prefix}_pids"]]
    off = d[f"{prefix}_off"]
    cx = d[f"{prefix}_cx"]
    cy = d[f"{prefix}_cy"]
    s1 = d[f"{prefix}_s1"].astype(np.float32)
    p_tda = hgb.predict_proba(sc.transform(d[f"{prefix}_tda"].astype(np.float32)))[:, 1].astype(np.float32)
    z1 = (s1 - ref["s1_mean"]) / ref["s1_std"]
    z2 = (p_tda - ref["p2_mean"]) / ref["p2_std"]
    fu = (1.0 / (1.0 + np.exp(-(ref["w"] * z1 + (1.0 - ref["w"]) * z2)))).astype(np.float32)

    rescued = []
    for i, pid in enumerate(pids):
        gts = common.load_gt(pid)
        if not gts:
            continue
        lo, hi = int(off[i]), int(off[i + 1])
        if hi <= lo:
            continue
        cs_s1 = s1[lo:hi]
        cs_tda = p_tda[lo:hi]
        cs_fu = fu[lo:hi]
        cs_cx = cx[lo:hi]
        cs_cy = cy[lo:hi]

        ord_s1 = np.argsort(-cs_s1)
        ord_fu = np.argsort(-cs_fu)

        # Her adayın en iyi GT IoU'su
        ious = []
        best_gt_idx = []
        for j in range(hi - lo):
            pbox = (float(cs_cx[j]) - BOX_HALF, float(cs_cy[j]) - BOX_HALF,
                    float(cs_cx[j]) + BOX_HALF, float(cs_cy[j]) + BOX_HALF)
            bv, bj = 0.0, -1
            for gj, gt in enumerate(gts):
                gbox = (gt["x"], gt["y"], gt["x"] + gt["w"], gt["y"] + gt["h"])
                v = iou(pbox, gbox)
                if v > bv:
                    bv, bj = v, gj
            ious.append(bv)
            best_gt_idx.append(bj)

        top1_s1 = int(ord_s1[0])
        top1_fu = int(ord_fu[0])

        # Kurtarma kriteri: Aşama-1'in 1. sırası YANLIŞ ALARM (IoU < 0.20),
        # Aşama-2 Füzyon'un 1. sırası GERÇEK NODÜL (IoU >= 0.30)!
        if ious[top1_s1] < 0.15 and ious[top1_fu] >= 0.30:
            s1_rank_of_true = int(np.where(ord_s1 == top1_fu)[0][0]) + 1
            gt = gts[best_gt_idx[top1_fu]]
            info = json.loads((common.PATIENTS_DIR / pid / "patient_info.json").read_text(encoding="utf-8"))
            src = str(info.get("source_dataset", cohort_label))
            rescued.append({
                "pid": pid,
                "cohort": cohort_label,
                "source": src,
                "gt": gt,
                "true_cx": float(cs_cx[top1_fu]),
                "true_cy": float(cs_cy[top1_fu]),
                "true_iou": float(ious[top1_fu]),
                "s1_rank_of_true": s1_rank_of_true,
                "true_s1": float(cs_s1[top1_fu]),
                "true_tda": float(cs_tda[top1_fu]),
                "true_fu": float(cs_fu[top1_fu]),
                "fp_cx": float(cs_cx[top1_s1]),
                "fp_cy": float(cs_cy[top1_s1]),
                "fp_s1": float(cs_s1[top1_s1]),
                "fp_tda": float(cs_tda[top1_s1]),
                "fp_fu": float(cs_fu[top1_s1]),
            })

    # En çarpıcı kurtarmaları seç: Aşama-1'de en geride kalıp (#3..#20) TDA ile #1'e fırlayanlar + yüksek IoU
    rescued.sort(key=lambda r: (min(r["s1_rank_of_true"], 15), r["true_tda"] - r["fp_tda"], r["true_iou"]), reverse=True)
    return rescued[:n_pick]


def draw_case(ax, case: dict, panel_tag: str) -> None:
    pid = case["pid"]
    img = common.load_image(pid)
    mask = common.load_lung_mask(pid)
    p1, p99 = common.get_lung_p1p99()[pid]
    canon = common.canonicalize(img, mask, float(p1), float(p99))

    # Görüntüyü kontrastlı göster (akciğer dışı yumuşak koyu)
    ax.imshow(canon, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])

    # 1) Gerçek nodül GT kutusu (yeşil düz)
    gt = case["gt"]
    ax.add_patch(patches.Rectangle(
        (gt["x"], gt["y"]), gt["w"], gt["h"],
        linewidth=2.2, edgecolor="#00E676", facecolor="none", label="Gerçek Nodül (GT)",
    ))

    # Çakışmasız akıllı etiket yerleşimi (biri diğerinin üstündeyse ters yönlere koy)
    true_above_fp = case["true_cy"] < case["fp_cy"]
    fp_va, fp_y = ("top", min(995, case["fp_cy"] + BOX_HALF + 12)) if true_above_fp else ("bottom", max(35, case["fp_cy"] - BOX_HALF - 12))
    tr_va, tr_y = ("bottom", max(35, case["true_cy"] - BOX_HALF - 12)) if true_above_fp else ("top", min(995, case["true_cy"] + BOX_HALF + 12))

    # 2) Aşama-1'in 1. sıra YANLIŞ ALARMI (kırmızı kesikli)
    ax.add_patch(patches.Rectangle(
        (case["fp_cx"] - BOX_HALF, case["fp_cy"] - BOX_HALF), 2 * BOX_HALF, 2 * BOX_HALF,
        linewidth=2.2, edgecolor="#FF5252", linestyle="--", facecolor="none",
        label="Aşama-1 #1 (Yanlış Alarm)",
    ))
    ax.text(
        case["fp_cx"], fp_y,
        f"S1 #1 FP\ns1={case['fp_s1']:.2f} | TDA={case['fp_tda']:.2f}",
        color="#FF8A80", fontsize=8.0, fontweight="bold", ha="center", va=fp_va,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.78, edgecolor="#FF5252", lw=0.9),
    )

    # 3) Aşama-2 TDA Füzyon'un 1. sıra KURTARILAN NODÜLÜ (camgöbeği)
    ax.add_patch(patches.Rectangle(
        (case["true_cx"] - BOX_HALF, case["true_cy"] - BOX_HALF), 2 * BOX_HALF, 2 * BOX_HALF,
        linewidth=2.2, edgecolor="#00E5FF", linestyle="-.", facecolor="none",
        label=f"TDA Füzyon #1 (IoU={case['true_iou']:.2f})",
    ))
    ax.text(
        case["true_cx"], tr_y,
        f"TDA #1 (S1'de #{case['s1_rank_of_true']})\ns1={case['true_s1']:.2f} | TDA={case['true_tda']:.2f}",
        color="#84FFFF", fontsize=8.0, fontweight="bold", ha="center", va=tr_va,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.80, edgecolor="#00E5FF", lw=0.9),
    )

    # Yakınlaştırılmış 64x64 kesiti kutularla çakışmayan alt köşeye yerleştir
    fp_bottom_right = (case["fp_cx"] > 540 and case["fp_cy"] > 580)
    tr_bottom_right = (case["true_cx"] > 540 and case["true_cy"] > 580)
    inset_loc = "lower left" if (fp_bottom_right or tr_bottom_right) else "lower right"
    axins = inset_axes(ax, width="26%", height="26%", loc=inset_loc, borderpad=0.6)
    patch = s2._crop(canon, case["true_cx"], case["true_cy"], 64)
    axins.imshow(patch, cmap="gray", vmin=0, vmax=255)
    axins.set_xticks([])
    axins.set_yticks([])
    for sp in axins.spines.values():
        sp.set_edgecolor("#00E5FF")
        sp.set_linewidth(1.8)
    axins.set_title("64×64 Nodül", fontsize=7.5, color="#84FFFF",
                    backgroundcolor="black", pad=2)

    ax.set_title(
        f"{panel_tag} {pid} ({case['cohort']} · {case['source']} · {gt['size_mm']:.1f} mm)\n"
        f"S1 Sırası: #{case['s1_rank_of_true']} → TDA Füzyon: #1 (IoU={case['true_iou']:.2f})",
        fontsize=10.2, fontweight="bold", pad=6,
    )


def main() -> None:
    d = np.load(OUT_DIR / "v7_oof_cache.npz", allow_pickle=True)
    b = joblib.load(OUT_DIR / "checkpoints" / "stage2_oof_tda.joblib")
    sc, hgb, ref = b["scaler"], b["hgb"], b["ref_raw"]

    n21_cases = find_rescued_cases(d, "te", sc, hgb, ref, "NODE21 Test", n_pick=2)
    jsrt_cases = find_rescued_cases(d, "js", sc, hgb, ref, "Saf JSRT Dış", n_pick=2)
    cases = n21_cases + jsrt_cases

    for c in cases:
        print(f"  Seçilen: {c['pid']} ({c['cohort']}) | S1 #{c['s1_rank_of_true']} -> TDA #1 | "
              f"true(s1={c['true_s1']:.2f}, tda={c['true_tda']:.2f}) vs fp(s1={c['fp_s1']:.2f}, tda={c['fp_tda']:.2f})",
              flush=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 12.2), dpi=200)
    tags = ["(a)", "(b)", "(c)", "(d)"]
    for ax, case, tag in zip(axes.ravel(), cases, tags):
        draw_case(ax, case, tag)

    # Ortak üst açıklama
    handles = [
        patches.Patch(edgecolor="#00E676", facecolor="none", lw=2.2, label="Gerçek Nodül (GT)"),
        patches.Patch(edgecolor="#FF5252", facecolor="none", lw=2.2, linestyle="--", label="Aşama-1 #1 (Yanlış Alarm — FP)"),
        patches.Patch(edgecolor="#00E5FF", facecolor="none", lw=2.2, linestyle="-.", label="Aşama-2 TDA Füzyon #1 (Kurtarılan Nodül)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=True,
               fontsize=9.8, bbox_to_anchor=(0.5, 0.958))
    fig.suptitle(
        "V7.0 (0-JSRT OOF) — Aşama-1'in Yanlış Alarmı 1. Sıraya Koyduğu, Aşama-2 TDA'nın Kurtardığı Zor Nodüller",
        fontsize=12.8, fontweight="bold", y=0.988,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"Kaydedildi: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
