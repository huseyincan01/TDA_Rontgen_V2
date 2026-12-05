"""F14 — 64×64 Kutu İçinde Konumsal (Uzamsal) Ortalama Doğum & Ölüm / Kalıcılık Haritası.

Kullanıcının sorusu: "Kutunun konumsal olarak piksellerin ortalama doğum–ölüm anını içeren bir görsel."
Her 64×64 kesitin (y, x) pikseli üzerinde, NODE21 Test (n=275 nodül vs. n=600 zor-negatif) ve
242 Saf JSRT için:
1. Satır: **Ortalama Piksel Doğum Eşiği (`Birth = 255 - I`)** — hangi piksel filtrasyona daha erken doğuyor?
   (Koyu/mavi = erken doğan parlak çekirdek, sarı = geç doğan karanlık çevre)
2. Satır: **H0 Topolojik Doğum Yoğunluğu (Kalıcılık Ağırlıklı)** — uzun ömürlü bileşenler kutunun neresinde doğuyor?
3. Satır: **H1 Döngü Kapanış / Ölüm Yoğunluğu (Kalıcılık Ağırlıklı)** — topolojik döngüler kutunun neresinde kapanıp ölüyor?
"""

from __future__ import annotations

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
from scipy.ndimage import gaussian_filter  # noqa: E402

import common  # noqa: E402
import v6_1_stage2 as s2  # noqa: E402

CACHE_NPZ = PROJECT_ROOT / "artifacts" / "v7_oof_nojsrt" / "v7_oof_cache.npz"
OUT_PNG = PROJECT_ROOT / "artifacts" / "figures" / "F14_spatial_birth_death_map.png"
PATCH = 64


def spatial_maps_for_patch(patch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(birth_map[64,64], h0_birth_pers[64,64], h1_death_pers[64,64]) döndürür."""
    scaled = np.clip(np.rint(patch), 0, 255).astype(np.float64)
    # Akciğer dışı (<=0) geç doğsun (255), akciğer içi parlak tepe erken doğsun (0)
    fil = np.where(scaled > 0, 255.0 - scaled, 255.0)

    cc = gudhi.CubicalComplex(dimensions=fil.shape, top_dimensional_cells=fil.ravel())
    cc.compute_persistence()
    cof = cc.cofaces_of_persistence_pairs()

    h0_map = np.zeros((PATCH, PATCH), dtype=np.float64)
    h1_map = np.zeros((PATCH, PATCH), dtype=np.float64)

    flat = fil.ravel()
    if len(cof[0]) > 0 and len(cof[0][0]) > 0:
        pairs0 = cof[0][0]
        b_idx = pairs0[:, 0]
        d_idx = pairs0[:, 1]
        pers = np.maximum(0.0, flat[d_idx] - flat[b_idx])
        by, bx = np.unravel_index(b_idx, (PATCH, PATCH))
        np.add.at(h0_map, (by, bx), pers)

    if len(cof[0]) > 1 and len(cof[0][1]) > 0:
        pairs1 = cof[0][1]
        b_idx = pairs1[:, 0]
        d_idx = pairs1[:, 1]
        pers = np.maximum(0.0, flat[d_idx] - flat[b_idx])
        dy, dx = np.unravel_index(d_idx, (PATCH, PATCH))
        np.add.at(h1_map, (dy, dx), pers)

    return fil, gaussian_filter(h0_map, sigma=1.8), gaussian_filter(h1_map, sigma=1.8)


def collect_spatial(d, prefix: str, max_neg: int = 600) -> dict:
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
    acc = {k: np.zeros((PATCH, PATCH), dtype=np.float64)
           for k in ("b_pos", "b_neg", "h0_pos", "h0_neg", "h1_pos", "h1_neg")}
    n_pos = n_neg = 0

    for pid, items in by_pid.items():
        img = common.load_image(pid)
        mask = common.load_lung_mask(pid)
        p1, p99 = p1p99[pid]
        canon = common.canonicalize(img, mask, float(p1), float(p99))
        for kind, x, y in items:
            patch = s2._crop(canon, x, y, PATCH)
            bm, h0m, h1m = spatial_maps_for_patch(patch)
            if kind == "pos":
                acc["b_pos"] += bm
                acc["h0_pos"] += h0m
                acc["h1_pos"] += h1m
                n_pos += 1
            else:
                acc["b_neg"] += bm
                acc["h0_neg"] += h0m
                acc["h1_neg"] += h1m
                n_neg += 1

    for k in ("b_pos", "h0_pos", "h1_pos"):
        acc[k] /= max(1, n_pos)
    for k in ("b_neg", "h0_neg", "h1_neg"):
        acc[k] /= max(1, n_neg)
    acc["n_pos"], acc["n_neg"] = n_pos, n_neg
    return acc


def main() -> None:
    d = np.load(CACHE_NPZ, allow_pickle=True)
    print("F14 konumsal doğum/ölüm haritası hesaplanıyor (NODE21 Test)...", flush=True)
    n21 = collect_spatial(d, "te", max_neg=600)

    cols = [
        ("Piksel Doğum Eşiği (255−I)\n(Düşük = Erken Doğan Parlak Tepe)",
         n21["b_neg"], n21["b_pos"], "viridis_r", "Doğum Eşiği"),
        ("H0 Doğum Konumu\n(Kalıcılık Ağırlıklı Tepe Doğumu)",
         n21["h0_neg"], n21["h0_pos"], "inferno", "H0 Ağırlığı"),
        ("H1 Ölüm / Kapanış Konumu\n(Kalıcılık Ağırlıklı Döngü Kapanışı)",
         n21["h1_neg"], n21["h1_pos"], "magma", "H1 Ağırlığı"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(12.2, 10.6), dpi=200)
    row_labels = [
        f"Normal / Zor-Negatif\n(n={n21['n_neg']})",
        f"Gerçek Nodül\n(n={n21['n_pos']})",
        "Fark Haritası\n(Nodül − Normal)",
    ]

    for c_i, (c_title, neg_m, pos_m, cmap, cbar_lbl) in enumerate(cols):
        vmin = float(min(neg_m.min(), pos_m.min()))
        vmax = float(max(neg_m.max(), pos_m.max()))
        diff = pos_m - neg_m
        dmax = float(np.max(np.abs(diff)))

        axes[0, c_i].imshow(neg_m, cmap=cmap, vmin=vmin, vmax=vmax)
        im1 = axes[1, c_i].imshow(pos_m, cmap=cmap, vmin=vmin, vmax=vmax)
        im2 = axes[2, c_i].imshow(diff, cmap="RdBu_r", vmin=-dmax, vmax=dmax)

        fig.colorbar(im1, ax=axes[1, c_i], fraction=0.046, pad=0.04, label=cbar_lbl)
        fig.colorbar(im2, ax=axes[2, c_i], fraction=0.046, pad=0.04, label="Δ (Nodül − Normal)")

        axes[0, c_i].set_title(c_title, fontsize=9.8, fontweight="bold", pad=8)
        axes[2, c_i].set_xlabel("Kutu X Pikseli (64×64)", fontsize=8.8)

        for r_i in range(3):
            ax = axes[r_i, c_i]
            ax.axhline(31.5, color="white", ls=":", lw=0.7, alpha=0.6)
            ax.axvline(31.5, color="white", ls=":", lw=0.7, alpha=0.6)
            ax.set_xticks([0, 16, 32, 48, 63])
            ax.set_yticks([0, 16, 32, 48, 63])

    for r_i, rl in enumerate(row_labels):
        axes[r_i, 0].set_ylabel(f"{rl}\nKutu Y Pikseli", fontsize=9.0, fontweight="bold")

    fig.suptitle(
        "64×64 Kutu İçinde Konumsal Doğum & Ölüm Haritası (NODE21 Test): Pikseller Nerede Doğuyor ve Kapanıyor?",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"Kaydedildi: {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
