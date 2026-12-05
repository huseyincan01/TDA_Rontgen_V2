"""F11 — Betti-0 & Betti-1 Eğri Karşılaştırması: Gerçek Nodül Kesiti vs. Normal / Zor-Negatif Kesit.

Topo-CXR (Ahmed et al., 2023) Figür 1 tarzında:
- x-ekseni: gri tonlama yoğunluk eşiği (0..255, c_lungref kanonik uzayı)
- y-ekseni: bağlantılı bileşen sayısı (Betti-0) veya topolojik döngü sayısı (Betti-1)
- Çizgi: medyan (p50), gölgeli bant: %40 güven bandı (p30–p70)
- Üst satır: NODE21 Kilitli Test (734 hasta) — Gerçek Nodül vs. Aşama-1 Zor-Negatif (Normal Kesit)
- Alt satır: 242 Saf JSRT Dış Test (0 JSRT eğitimli) — aynı ayrımın dış merkeze taşınması
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_SITE = PROJECT_ROOT / "venv" / "Lib" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import gudhi  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402
import v6_1_stage2 as s2  # noqa: E402

CACHE_NPZ = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt" / "v7_oof_cache.npz"
OUT_PNG = PROJECT_ROOT / "artifacts" / "figures" / "F11_betti_nodule_vs_hardneg.png"
GRID_T = np.arange(0, 256, dtype=np.float32)


def _betti_curves_for_patch(patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sublevel kübik kalıcı homoloji → (betti_0[256], betti_1[256])."""
    p = np.asarray(patch, dtype=np.float64)
    cc = gudhi.CubicalComplex(top_dimensional_cells=p)
    cc.compute_persistence()

    def _curve(dim: int) -> np.ndarray:
        ivals = cc.persistence_intervals_in_dimension(dim)
        if len(ivals) == 0:
            return np.zeros(256, dtype=np.float32)
        b = ivals[:, 0]
        d = np.where(np.isinf(ivals[:, 1]), 256.0, ivals[:, 1])
        # Vectorized count of b <= t < d
        alive = (b[:, None] <= GRID_T[None, :]) & (GRID_T[None, :] < d[:, None])
        return alive.sum(axis=0).astype(np.float32)

    return _curve(0), _curve(1)


def collect_cohort_betti(d, prefix: str, patch_size: int = 64, max_neg: int = 600) -> dict:
    pids = [str(p) for p in d[f"{prefix}_pids"]]
    off = d[f"{prefix}_off"]
    cx = d[f"{prefix}_cx"]
    cy = d[f"{prefix}_cy"]
    s1 = d[f"{prefix}_s1"]

    pos_jobs = []
    neg_jobs = []
    for i, pid in enumerate(pids):
        lo, hi = int(off[i]), int(off[i + 1])
        gts = common.load_gt(pid)
        cs = [(float(cx[j]), float(cy[j]), float(s1[j])) for j in range(lo, hi)]
        labs = s2._labels_for(cs, gts)
        for j, lb in enumerate(labs):
            if lb is not None:
                pos_jobs.append((pid, cs[j][0], cs[j][1], cs[j][2]))
            else:
                # Sağlıklı kontrol hastalarındaki en yüksek skorlu (en zor) sahte adaylar
                if len(gts) == 0:
                    neg_jobs.append((pid, cs[j][0], cs[j][1], cs[j][2]))

    # En zor (en yüksek Aşama-1 skorlu) normal kesitleri seç
    neg_jobs.sort(key=lambda t: -t[3])
    neg_jobs = neg_jobs[:max_neg]

    # Hasta başına görüntüyü bir kez yükle
    by_pid = {}
    for kind, lst in (("pos", pos_jobs), ("neg", neg_jobs)):
        for pid, x, y, _sc in lst:
            by_pid.setdefault(pid, []).append((kind, x, y))

    p1p99 = common.get_lung_p1p99()
    b0_pos, b1_pos, b0_neg, b1_neg = [], [], [], []
    for pid, items in by_pid.items():
        img = common.load_image(pid)
        mask = common.load_lung_mask(pid)
        p1, p99 = p1p99[pid]
        canon = common.canonicalize(img, mask, float(p1), float(p99))
        for kind, x, y in items:
            patch = s2._crop(canon, x, y, patch_size)
            b0, b1 = _betti_curves_for_patch(patch)
            if kind == "pos":
                b0_pos.append(b0)
                b1_pos.append(b1)
            else:
                b0_neg.append(b0)
                b1_neg.append(b1)

    return {
        "b0_pos": np.asarray(b0_pos), "b1_pos": np.asarray(b1_pos),
        "b0_neg": np.asarray(b0_neg), "b1_neg": np.asarray(b1_neg),
    }


def plot_panel(ax, neg_arr: np.ndarray, pos_arr: np.ndarray, title: str, ylabel: str) -> None:
    # Topo-CXR Figür 1 stili: medyan (p50) + %40 güven bandı (p30–p70)
    neg_med, neg_lo, neg_hi = np.percentile(neg_arr, [50, 30, 70], axis=0)
    pos_med, pos_lo, pos_hi = np.percentile(pos_arr, [50, 30, 70], axis=0)

    c_neg = "#4C72B0"  # mavi (Normal / Zor-Negatif)
    c_pos = "#DD8452"  # turuncu (Gerçek Nodül)

    ax.plot(GRID_T, neg_med, color=c_neg, lw=2.0, label=f"Normal / Zor-Negatif (n={len(neg_arr)})")
    ax.fill_between(GRID_T, neg_lo, neg_hi, color=c_neg, alpha=0.28, linewidth=0)

    ax.plot(GRID_T, pos_med, color=c_pos, lw=2.0, label=f"Gerçek Nodül (n={len(pos_arr)})")
    ax.fill_between(GRID_T, pos_lo, pos_hi, color=c_pos, alpha=0.30, linewidth=0)

    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("Gri Tonlama Eşiği (c_lungref, 0–255)", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_xlim(0, 255)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_facecolor("#F8F9FB")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.8)


def main() -> None:
    d = np.load(CACHE_NPZ, allow_pickle=True)
    print("NODE21 Test (734) Betti eğrileri hesaplanıyor (64x64)...", flush=True)
    n21 = collect_cohort_betti(d, "te", patch_size=64, max_neg=600)
    print("242 Saf JSRT Betti eğrileri hesaplanıyor (64x64)...", flush=True)
    jsrt = collect_cohort_betti(d, "js", patch_size=64, max_neg=400)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=220)
    plot_panel(axes[0, 0], n21["b0_neg"], n21["b0_pos"],
               "(a) NODE21 Test — Nodül vs. Normal Kesit (Betti-0)", "Bileşen Sayısı (Betti-0)")
    plot_panel(axes[0, 1], n21["b1_neg"], n21["b1_pos"],
               "(b) NODE21 Test — Nodül vs. Normal Kesit (Betti-1)", "Döngü Sayısı (Betti-1)")
    plot_panel(axes[1, 0], jsrt["b0_neg"], jsrt["b0_pos"],
               "(c) 242 Saf JSRT (Dış) — Nodül vs. Normal Kesit (Betti-0)", "Bileşen Sayısı (Betti-0)")
    plot_panel(axes[1, 1], jsrt["b1_neg"], jsrt["b1_pos"],
               "(d) 242 Saf JSRT (Dış) — Nodül vs. Normal Kesit (Betti-1)", "Döngü Sayısı (Betti-1)")

    fig.suptitle(
        "64×64 Yerel Kesitlerde Kübik Kalıcı Homoloji: Medyan Betti Eğrileri ve %40 Güven Bandı (p30–p70)",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Kaydedildi: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
