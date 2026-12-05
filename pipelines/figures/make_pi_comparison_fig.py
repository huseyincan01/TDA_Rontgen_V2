"""F13 — Persistence Image (PI) Popülasyon Karşılaştırması (Düzeltilmiş Filtrasyon ile).

Düzeltme: `ZoneTDAExtractor.prepare_filtration` içinde akciğer dışı pikseller artık `0` yerine `255`
bırakıldığı için sol üst köşedeki yapay `(birth=0, pers=220)` maske sınırı artefaktı ortadan kalkar.
Bu betik `v7_oof_cache.npz` aday koordinatlarından ham 64×64 kesitleri okuyup güncel `ZoneTDAExtractor`
ile yerinde PI hesaplar.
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

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402
import v6_1_stage2 as s2  # noqa: E402
from node21_tda.features.extractor import ZoneTDAExtractor  # noqa: E402

CACHE_NPZ = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt" / "v7_oof_cache.npz"
OUT_PNG = PROJECT_ROOT / "artifacts" / "figures" / "F13_persistence_image_nodule_vs_hardneg.png"


def collect_pi_fixed(d, prefix: str, ex: ZoneTDAExtractor, max_neg: int = 600) -> dict:
    pids = [str(p) for p in d[f"{prefix}_pids"]]
    off = d[f"{prefix}_off"]
    cx = d[f"{prefix}_cx"]
    cy = d[f"{prefix}_cy"]
    s1 = d[f"{prefix}_s1"]

    pos_jobs, neg_jobs = [], []
    for i, pid in enumerate(pids):
        lo, hi = int(off[i]), int(off[i + 1])
        gts = common.load_gt(pid)
        cs = [(float(cx[j]), float(cy[j]), float(s1[j])) for j in range(lo, hi)]
        labs = s2._labels_for(cs, gts)
        for k, lb in enumerate(labs):
            if lb is not None:
                pos_jobs.append((pid, cs[k][0], cs[k][1], cs[k][2]))
            elif len(gts) == 0:
                neg_jobs.append((pid, cs[k][0], cs[k][1], cs[k][2]))

    neg_jobs.sort(key=lambda t: -t[3])
    neg_jobs = neg_jobs[:max_neg]

    by_pid = {}
    for kind, lst in (("pos", pos_jobs), ("neg", neg_jobs)):
        for pid, x, y, _sc in lst:
            by_pid.setdefault(pid, []).append((kind, x, y))

    p1p99 = common.get_lung_p1p99()
    h0_pos, h1_pos, h0_neg, h1_neg = [], [], [], []
    for pid, items in by_pid.items():
        img = common.load_image(pid)
        mask = common.load_lung_mask(pid)
        p1, p99 = p1p99[pid]
        canon = common.canonicalize(img, mask, float(p1), float(p99))
        for kind, x, y in items:
            patch = s2._crop(canon, x, y, 64)
            vec, _ = ex.extract(patch)
            im0 = vec[:400].reshape(20, 20)
            im1 = vec[400:].reshape(20, 20)
            if kind == "pos":
                h0_pos.append(im0)
                h1_pos.append(im1)
            else:
                h0_neg.append(im0)
                h1_neg.append(im1)

    return {
        "n_pos": len(h0_pos),
        "n_neg": len(h0_neg),
        "h0_pos": np.mean(h0_pos, axis=0),
        "h0_neg": np.mean(h0_neg, axis=0),
        "h1_pos": np.mean(h1_pos, axis=0),
        "h1_neg": np.mean(h1_neg, axis=0),
    }


def main() -> None:
    d = np.load(CACHE_NPZ, allow_pickle=True)
    ranges = json.loads(str(d["ranges_json"]))
    ex = ZoneTDAExtractor(s2._settings(ranges))

    print("F13 (düzeltilmiş filtrasyon) NODE21 Test hesaplanıyor...", flush=True)
    n21 = collect_pi_fixed(d, "te", ex, max_neg=600)
    print("F13 (düzeltilmiş filtrasyon) 242 Saf JSRT hesaplanıyor...", flush=True)
    jsrt = collect_pi_fixed(d, "js", ex, max_neg=400)

    cols_spec = [
        ("NODE21 Test · H0 (Bileşenler)", n21["h0_neg"], n21["h0_pos"], n21["n_neg"], n21["n_pos"],
         ranges["h0_birth"], ranges["h0_pers"]),
        ("NODE21 Test · H1 (Döngüler)", n21["h1_neg"], n21["h1_pos"], n21["n_neg"], n21["n_pos"],
         ranges["h1_birth"], ranges["h1_pers"]),
        ("242 Saf JSRT · H0 (Bileşenler)", jsrt["h0_neg"], jsrt["h0_pos"], jsrt["n_neg"], jsrt["n_pos"],
         ranges["h0_birth"], ranges["h0_pers"]),
        ("242 Saf JSRT · H1 (Döngüler)", jsrt["h1_neg"], jsrt["h1_pos"], jsrt["n_neg"], jsrt["n_pos"],
         ranges["h1_birth"], ranges["h1_pers"]),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(15.5, 10.2), dpi=200)
    row_labels = [
        "Normal / Zor-Negatif\n(Ortalama PI)",
        "Gerçek Nodül\n(Ortalama PI)",
        "Fark Haritası\n(Nodül − Normal)",
    ]

    for c_i, (c_title, neg_im, pos_im, n_neg, n_pos, b_rng, p_rng) in enumerate(cols_spec):
        extent = [b_rng[0], b_rng[1], p_rng[0], p_rng[1]]
        vmax = float(max(neg_im.max(), pos_im.max()))
        diff = pos_im - neg_im
        dmax = float(np.max(np.abs(diff)))

        axes[0, c_i].imshow(neg_im, origin="lower", cmap="viridis", vmin=0, vmax=vmax,
                            extent=extent, aspect="auto")
        im1 = axes[1, c_i].imshow(pos_im, origin="lower", cmap="viridis", vmin=0, vmax=vmax,
                                  extent=extent, aspect="auto")
        im2 = axes[2, c_i].imshow(diff, origin="lower", cmap="RdBu_r", vmin=-dmax, vmax=dmax,
                                  extent=extent, aspect="auto")

        fig.colorbar(im1, ax=axes[1, c_i], fraction=0.046, pad=0.03)
        fig.colorbar(im2, ax=axes[2, c_i], fraction=0.046, pad=0.03)

        axes[0, c_i].set_title(c_title, fontsize=10.2, fontweight="bold", pad=8)
        axes[2, c_i].set_xlabel("Doğum Eşiği (birth, 0–255)", fontsize=8.8)

        axes[0, c_i].text(0.97, 0.94, f"n={n_neg}", transform=axes[0, c_i].transAxes, ha="right", va="top",
                          color="white", fontsize=8.5, fontweight="bold",
                          bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.55, lw=0))
        axes[1, c_i].text(0.97, 0.94, f"n={n_pos}", transform=axes[1, c_i].transAxes, ha="right", va="top",
                          color="white", fontsize=8.5, fontweight="bold",
                          bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.55, lw=0))
        axes[2, c_i].text(0.97, 0.94, "Kırmızı: Nodül >\nMavi: Normal >", transform=axes[2, c_i].transAxes,
                          ha="right", va="top", color="black", fontsize=7.6, fontweight="bold",
                          bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.82, lw=0.5))

    for r_i, rl in enumerate(row_labels):
        axes[r_i, 0].set_ylabel(f"{rl}\nKalıcılık (persistence)", fontsize=9.0, fontweight="bold")

    fig.suptitle(
        "64×64 Kesitlerde 20×20 Persistence Image (Düzeltilmiş Filtrasyon: Akciğer Dışı=255)",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"Kaydedildi: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
