"""V8.0 — Colab G4 için Kör Kasa (Blind-Vault) 518x518 Geliştirme Paketi (.npz).

* KESİNLİKLE yalnızca `0-JSRT` `train (3.246)` + `val (693)` = `3.939` hastayı paketler.
* `242 Saf JSRT` ve `734 NODE21 Test` hastaları bu pakete HİÇ GİRMEZ (sıfır sızıntı garantisi).
* `V7.0` ile birebir aynı `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` katlarını
  kaydeder (`fold = 0..4` train için, `-1` val693 için).
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "pipelines" / "v6_two_stage"))

import benchmark_v6_0_phase2 as p2  # noqa: E402
import common  # noqa: E402
import v6_9r_true_jsrt_external as r69  # noqa: E402

OUT_NPZ = PROJECT_ROOT / "artifacts" / "v8_raddino" / "v8_colab_dev_518.npz"
IMG_SIZE = 518
SEED = 42


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    t0 = time.time()
    print("=== V8.0 Colab Kör Kasa .npz Paketleyici (Sadece 0-JSRT Train + Val693) ===", flush=True)

    jsrt_pos_sp, jsrt_neg_sp = r69.jsrt_cohorts()
    jsrt_all = set(p for v in jsrt_pos_sp.values() for p in v) | set(p for v in jsrt_neg_sp.values() for p in v)

    sp = common.split_patients()
    test_734 = set(sp["test"])

    tr_pos = [p for p in p2._nodule_pids("train") if p not in jsrt_all]
    tr_neg = [p for p in p2._control_pids("train") if p not in jsrt_all]
    va_693 = [p for p in sp["val"] if p not in jsrt_all]

    tr_all = tr_pos + tr_neg
    tr_y = np.array([1] * len(tr_pos) + [0] * len(tr_neg), dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_map = {}
    for f, (_tr_idx, oof_idx) in enumerate(skf.split(tr_all, tr_y)):
        for i in oof_idx:
            fold_map[tr_all[i]] = f

    all_pids = tr_all + va_693
    assert len(set(all_pids) & jsrt_all) == 0, "JSRT sızıntısı!"
    assert len(set(all_pids) & test_734) == 0, "test734 sızıntısı!"
    assert len(all_pids) == len(set(all_pids)) == 3939, f"Beklenen 3939, gelen {len(all_pids)}"

    p1p99 = common.get_lung_p1p99()

    def _one(pid: str):
        img = common.load_image(pid)
        mask = common.load_lung_mask(pid)
        p1, p99 = p1p99[pid]
        canon = common.canonicalize(img, mask, float(p1), float(p99))
        im = Image.fromarray(np.clip(np.rint(canon), 0, 255).astype(np.uint8))
        c518 = np.asarray(im.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
        gts = common.load_gt(pid)
        boxes = [(float(g["x"]), float(g["y"]), float(g["w"]), float(g["h"])) for g in gts]
        return pid, c518, boxes

    n = len(all_pids)
    imgs = np.empty((n, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    is_val = np.zeros(n, dtype=bool)
    is_pos = np.zeros(n, dtype=bool)
    folds = np.full(n, -1, dtype=np.int8)
    box_off = np.zeros(n + 1, dtype=np.int32)
    all_boxes = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, (pid, c518, boxes) in enumerate(pool.map(_one, all_pids)):
            imgs[idx] = c518
            iv = pid not in fold_map
            is_val[idx] = iv
            is_pos[idx] = len(boxes) > 0
            folds[idx] = -1 if iv else fold_map[pid]
            all_boxes.extend(boxes)
            box_off[idx + 1] = len(all_boxes)
            if (idx + 1) % 500 == 0:
                print(f"    paketlenen {idx + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)

    boxes_arr = np.asarray(all_boxes, dtype=np.float32) if all_boxes else np.zeros((0, 4), dtype=np.float32)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        pids=np.asarray(all_pids),
        is_val=is_val,
        is_pos=is_pos,
        fold=folds,
        imgs=imgs,
        box_off=box_off,
        boxes=boxes_arr,
    )
    mb = OUT_NPZ.stat().st_size / (1024 * 1024)
    print(f"\nTamamlandı ({time.time() - t0:.1f}s): {OUT_NPZ}", flush=True)
    print(f"Boyut: {mb:.1f} MB | Toplam hasta: {n} (train={int((~is_val).sum())}, val={int(is_val.sum())}) | "
          f"Kutu sayısı: {len(boxes_arr)} | JSRT örtüşme: 0 | test734 örtüşme: 0", flush=True)


if __name__ == "__main__":
    main()
