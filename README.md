[English](#en) | [Türkçe](#tr)

---

<a id="en"></a>
# NODE21 — Two-Stage Pulmonary Nodule Detection (Deep Learning + Topological Data Analysis)

A two-stage detection system that **locates** pulmonary nodule candidates in chest radiographs (CXR) and **re-ranks** them via **topological shape analysis** to suppress false positives.

* **Stage 1 (Localization):** A CenterNet detector built on a CXR foundation backbone (`torchxrayvision` `resnet50-res512-all`) identifies the top 50 suspicious locations per radiograph and produces fixed `56×56` candidate boxes.
* **Stage 2 (Shape):** Around each candidate, `32×32` (core) and `64×64` (context) patches are cropped; a 1,600-dimensional pure topological representation is extracted via **cubical persistent homology** and scored by a gradient-boosted classifier (`HistGradientBoostingClassifier`).
* **Late Fusion:** Standardized scores from both stages are combined with fixed weights:
  `S = σ(0.55 · z(s₁) + 0.45 · z(p_TDA))`.

---

## Architecture and Design Rationale

```mermaid
flowchart LR
    A["Input Radiograph (.mha)<br/>1024×1024, 12-bit"] --> B["Preprocessing<br/>PSPNet lung mask + dilation<br/>Lung p1–p99 canonicalization<br/>c_lungref → [0, 255]"]
    B --> C["Stage 1 — Localization<br/>FoundationCenterNet<br/>(xrv resnet50-res512-all)"]
    C --> D["3 scales (0.9 / 1.0 / 1.1) × flip TTA<br/>3×3 peak + 8 px distance-NMS<br/>Top-50 candidates (cx, cy, s₁)"]
    D -- "coordinates only (cx, cy)" --> E["Stage 2 — Shape<br/>32×32 core + 64×64 context<br/>H0 + H1 cubical persistent homology<br/>20×20 Persistence Image"]
    E --> F["1,600-D pure TDA vector<br/>(2 patches × 2 homologies × 20×20)"]
    F --> G["HistGradientBoosting<br/>(NO s₁ input)"]
    D -- "s₁ score" --> H["z(s₁)"]
    G -- "p_TDA score" --> I["z(p_TDA)"]
    H --> J{"Late Fusion<br/>0.55·z(s₁) + 0.45·z(p_TDA)"}
    I --> J
    J --> K["Scored boxes (56×56)<br/>+ patient probability"]
```

![Two-Stage Detection and Topological Signature Overview](artifacts/figures/pipeline_overview.png)
*End-to-end visual example on a locked NODE21 test radiograph (`n1066`): Stage-1 `56×56` localization with `32×32` / `64×64` crop (left), real `20×20` `H₀/H₁` Persistence Images (middle), and Stage-1, Stage-2 TDA, and Late Fusion scores comparing the true nodule against the top hard-negative false positive (right).*

Key architectural decisions and their rationale:

1. **Division of labor between stages (localization vs. shape):**
   The Stage-1 detector locates lesions with high recall (`Recall@K50 = 99.1%` on validation, `95.3%` on external JSRT), but remains vulnerable to false positives at tight false-positive budgets and across unseen hospitals. Conversely, cubical TDA in Stage 2 does not directly encode pixel coordinates and therefore cannot localize boxes on its own (e.g., on external JSRT it reaches `0.970` patient-level AUC alone, yet only `2.7%` `S@0.25`), while strongly distinguishing whether the intensity topology inside a candidate patch belongs to a true nodule. Thus, the two stages solve "where is it?" and "is its shape consistent with a nodule?" separately.
2. **Withholding the Stage-1 score from Stage 2 (bias isolation):**
   Stage 1 passes only candidate coordinates `(cx, cy)` to Stage 2; the Stage-1 confidence/heatmap score `s₁` is **never** included as an input feature to the Stage-2 classifier (`stage1_score_included = False`). Because the two stages operate on fundamentally different feature spaces (Stage 1: CNN texture/context, Stage 2: topological persistence), feeding `s₁` into Stage 2 causes the tree ensemble to inherit and amplify Stage 1's false-positive bias. Computing both scores independently and merging them only at the final z-score fusion keeps inter-branch correlation low (`r(p_TDA, s₁) ≈ 0.22`) and preserves fusion gain.
3. **Whole-lung canonicalization instead of local patch min–max (`c_lungref`):**
   Stretching each `32×32` or `64×64` patch independently to `[0, 255]` artificially inflates minor background noise in healthy parenchyma to nodule-like contrast. Instead, intensity normalization is performed once across the patient's entire lung mask using `p1–p99` percentiles. This step also eliminates quantization collapse where 12-bit radiographs divided by a 16-bit ceiling (`65535`) were effectively compressed to ~4 bits.
4. **Dual scale (`32×32` + `64×64`) and pure topological representation (1,600-D):**
   The `32×32` patch captures the core topology of the candidate, while the `64×64` patch captures its contrast against surrounding parenchyma and vessels. While a small CNN operating on raw pixels of the exact same patches stays at `0.652` AUC, `H0/H1` Persistence Images achieve `0.926` AUC on the same candidates. Four auxiliary spatial-position columns were dropped after showing no measurable patient-level gain in-domain; patch-level radial, Euclidean distance transform (EDT), and Vietoris-Rips graph filtrations were also evaluated, but proved sensitive to box-centering shifts on external sites, so the main architecture remains on the simplest and best-generalizing **pure 1,600-D** representation.
5. **Fixed box size and frozen fusion parameters:**
   Fusion z-score reference statistics (`mean/std`) and weights (`0.55 / 0.45`) are frozen once on the validation split and never re-tuned on test or external data. Box size is kept fixed at `56×56 px` (a learned dynamic radius head did not improve the official `IoU > 0.20` metric).

---

## Results

### In-Domain (NODE21 — `56×56` boxes, official `IoU > 0.20` matching)

**Test split — 734 patients / 229 lesions (final reported configuration: V7.3, Arm C):**

| Metric | Value |
| :--- | ---: |
| Patient AUC (top-1) | **0.9814** *(Platt: 0.9825)* |
| `rank_metric` (`0.75·AUC + 0.25·S@0.25`) | **0.9142** |
| S@0.25 | **72.1%** |

*Earlier sealed reference (V6.9m pure-1600): Patient AUC **0.9661**, `rank_metric` **0.9047**, S@0.125 **60.7%**, S@0.25 **72.1%**, S@0.50 **76.4%**.*

> ⚠️ **Test-split usage ledger / selection-effect note.** The NODE21 test split has been evaluated at least **10 times** during development: V6.4 seal → V6.9 seal → V6.9f → V6.9i → V6.9m seal → V6.9v (6th declared use) → V7.0 → V7.1 → V7.2 → V7.3. Therefore **in-domain NODE21 test numbers are selection-biased** and should not be read as an untouched final test score. The unbiased generalization evidence is **Pure JSRT zero-shot** and **VinDr-CXR** below.

**Validation split — 734 patients / 231 lesions:** Fusion Patient AUC **0.9836**, `rank_metric` **0.9304**, S@0.25 **77.1%**, S@0.50 **79.7%**. Stage-1 candidate recall: **Recall@K20 `0.9827` · Recall@K50 `0.9913`**.

### External Validation (Unseen Hospitals)

| Cohort | Zero-Shot | Site Calibration (`N=160` local labels) |
| :--- | :--- | :--- |
| **Pure JSRT** *(Japan, 149 nodule + 93 control = 242, 12-bit `.mha`)* | Recall@K10 **86.6%** · K50 **95.3%** · AUC **0.9197** (top-1) / **0.9652** (noisy-OR) · S@0.25 **52.4%** · `rank_metric` **0.8206** | AUC **0.9662** · S@0.25 **56.4%** · S@0.50 **66.4%** · `rank_metric` **0.8656** |
| **VinDr-CXR** *(Vietnam, 400 images, 8-bit JPEG)* | AUC **0.6376** | AUC **0.7935** |

> On the lossless 12-bit external site (JSRT), zero-shot performance starts strong and reaches in-domain test levels with a small number of local labels. On the lower-quality 8-bit JPEG site (VinDr), zero-shot starts lower, while the relative gain from site calibration is larger.

### V7.0 — Leak-Free 5-Fold OOF (0-JSRT) + Feature Attribution & Calibration

To eliminate Stage-1→Stage-2 in-sample proposal bias while keeping **100% of JSRT (149 positives + 93 healthy controls = 242 patients)** isolated from training, PI range fitting, and validation calibration, we trained a 5-fold stratified OOF Stage-1 ensemble with dynamic 1:1 control resampling (`v7_0_oof_nojsrt_master.py`) and benchmarked pure 1,600-D TDA against 92-D classical radiomics (`GLCM`, `HOG`, `LoG`, `Sobel`, center-ring & intensity stats) on the exact same `153,186` OOF proposals:

| Cohort (`V7.0`, 0-JSRT Trained) | Stage-1 Only (5-Fold Ens) | S1 + Classical Radiomics (`92D`) | **S1 + Pure TDA (`1,600D`)** | DeLong `p` (TDA vs. Rad) |
| :--- | ---: | ---: | ---: | ---: |
| **242 Pure JSRT (Zero-Shot External)** — `rank_metric` | 0.7635 | 0.8236 | **0.8416** *(Platt: **0.8479**)* | — |
| **242 Pure JSRT** — Patient AUC (Top-1 / Noisy-OR) | 0.8547 / 0.8851 | 0.9258 / 0.9644 | **0.9431 / 0.9802** *(Platt: **0.9762 / 0.9891**)* | **0.0213 / 0.0013** |
| **242 Pure JSRT** — Stage-2 Only AUC (TDA vs. Rad) | — | 0.9510 | **0.9799** | **0.0019** |
| **734 NODE21 Test** — `rank_metric` / 4-Source Macro | 0.8747 / 0.8531 | 0.9029 / 0.8881 | **0.9069 / 0.9055** | — |
| **734 NODE21 Test** — Patient AUC (Top-1 / Noisy-OR) | 0.9407 / 0.9522 | 0.9651 / 0.9819 | **0.9748 / 0.9922** *(Platt: **0.9869 / 0.9957**)* | **0.0049 / 0.0049** |
| **734 NODE21 Test** — Stage-2 Only AUC (TDA vs. Rad) | — | 0.9543 | **0.9854** | **4.61e-6** |

* **Post-hoc Platt calibration:** Reduced candidate-level `ECE` from `0.2049 → 0.0010` (`Brier 0.0931 → 0.0078`) on NODE21 test and `0.3603 → 0.0087` (`Brier 0.2198 → 0.0152`) on 242 JSRT.
* **Per-patient latency (RTX 4050 + 8-thread CPU):** Stage-1 `297 ms` (single) / `1.3 s` (5-fold ensemble); Stage-2 TDA **`~0.8 s/patient`** (3× faster than 92-D classical radiomics at `~2.4 s/patient`).
* **V7.1 Mask-border fix (`border=255`) & L2 check (`v7_1_mask_border_fix_ablation.py`, `v7_1b_l2_reg_check.py`):** Setting outside-lung filtration pixels to `255` eliminated the artificial `(birth=0, pers=220)` corner spike with no significant performance drop (`NODE21 rank 0.9061`, `DeLong p = 0.439`; `JSRT Platt rank 0.8478`, `p = 0.118`), confirming gains come from true topology. Adding `VarianceThreshold(1e-6)` + `l2_regularization=1.0` lifted NODE21 to `0.9076` and JSRT to `0.8358`.
* **V7.2 Discrete Morse Critical Points + Ridge Skeleton (`v7_2_morse_ablation.py`, +36D):** Adding 36 spatial Discrete Morse & center-ridge features (`1,636D`) to `V7.1` Pure PI doubled Stage-2-only localization (`S@0.25: 9.6% → 20.5%`), setting a new **NODE21 test record (`rank_metric 0.9119`, `AUC 0.9786`, `Noisy-OR 0.9927`, `S@0.25 71.2%`; DeLong vs. Pure PI `p = 0.0095`)** and lifting **242 Pure JSRT** to `rank_metric 0.8350` (`S@0.25 52.4%`, Platt `rank 0.8457`).
* **V7.3 Multi-View Gradient Filtration + Topological Summaries (`v7_3_multiview_summary_ablation.py`):** Adding Gaussian gradient-magnitude (`σ = 1.0`) cubical PH summaries (`+48D` total with intensity summaries, `Arm B`) achieved **`rank_metric 0.9142`, `S@0.25 72.1%`** on NODE21 test and **`0.8371`, `S@0.25 53.0%`** on 242 Pure JSRT; adding compact `10×10` gradient Persistence Images (`Arm C`, `1,946` active features, best `val693` gate `0.9376`) further lifted NODE21 Top-1 AUC to **`0.9814`** (`Platt: 0.9825`, **DeLong vs. V7.2 `p = 0.0173`**) while keeping JSRT above V7.2 (`rank 0.8356`, `AUC 0.9396`, `Noisy-OR 0.9789`) at `~1.4 s/patient` CPU (still faster than `~2.4 s` radiomics).

---

## Setup and Expected Data Layout

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

Core dependencies: `torch`, `torchxrayvision`, `gudhi`, `scikit-learn`, `SimpleITK`, `scipy`.

Expected data paths (NODE21 public training set — not included in the repository):

| Path | Contents |
| :--- | :--- |
| `dataset_node21/cxr_images/proccessed_data/images/{pid}.mha` | `1024×1024` uint16 radiographs (4,882 patients) |
| `data/processed/zones/patients/{pid}/mask_5zones.mha` | Lung masks (PSPNet output) |
| `data/processed/splits_v2/patient_splits.csv` | Patient-level train / val / test split (`3,414 / 734 / 734`) |
| `data/processed/features_v5_1/lung_p1p99.json` | Per-patient lung `p1–p99` intensity bounds |

Model checkpoints and large caches (`artifacts/v6_two_stage/checkpoints/`) are excluded from version control and are reproduced via the commands below.

---

## Usage

### 1) Scientific Pipeline (Reproducing Reported Results)

```powershell
# Stage-1 detector training (18 epochs: 5 frozen + 13 differential fine-tuning)
python pipelines/v6_two_stage/v6_6_train_foundation.py
# -> artifacts/v6_two_stage/checkpoints/M5_foundation.pt

# Stage-2 candidate + PI cache and pure 1,600-D HGB bundle
python pipelines/v6_two_stage/v6_9l_spatial_ablation.py
python pipelines/v6_two_stage/v6_9m_pure1600_seal.py
# -> artifacts/v6_two_stage/checkpoints/stage2_foundation_tda_hgb_pure1600.joblib
# -> artifacts/v6_two_stage/v6_9m_pure1600_seal.json
```

### 2) Single-Image Inference and Docker Container

```powershell
# Build full-data deployment bundle and freeze contract
python pipelines/v6_two_stage/v6_7_train_fulldata.py
python pipelines/v6_two_stage/v6_7_build_fulldata_stage2.py
python pipelines/v6_two_stage/v6_7_freeze_config.py

# Single-image inference / quick smoke test
python pipelines/v6_two_stage/v6_7_submission_infer.py --image <radiograph.mha>
python pipelines/v6_two_stage/v6_7_submission_infer.py --smoke
```

For the offline (`--network=none`) Grand-Challenge container setup and I/O contract, see [`submission_docker/README.md`](submission_docker/README.md).

---

## Repository Structure

```text
pipelines/v6_two_stage/     Training, inference, and ablation scripts for the two-stage pipeline
src/node21_tda/             TDA feature extractor, lung segmentation, and data utilities
artifacts/v6_two_stage/     JSON evaluation logs (checkpoints and caches are gitignored)
artifacts/v7_oof_nojsrt/    V7.0 0-JSRT 5-fold OOF JSON report (checkpoints/caches gitignored)
submission_docker/          Grand-Challenge Docker container (Dockerfile, process.py)
data/, dataset_node21/      Data directories (excluded from version control)
```

---

## Limitations and Known Constraints

1. **Pretraining source overlap:** NODE21 is compiled from public CXR corpora, and the foundation backbone (`xrv resnet50-res512-all`) saw part of those corpora (82.9% of positives) during box-free classification pretraining. The official evaluation metric is bounding-box based; additional controls were run with a non-overlapping backbone and on the fully isolated JSRT cohort (242 patients).
2. **Fixed box geometry:** With a fixed `56×56` box, a small fraction of very large/small lesions (`1.7%` in test, `4.3%` in validation) cannot geometrically satisfy `IoU > 0.20`.
3. **Internal test split reuse:** The NODE21 internal test split was evaluated multiple times across development iterations and should be interpreted as a reused internal evaluation split rather than a single-use untouched test set.
4. **Deployment container difference:** While the scientific pipeline uses the pure 1,600-D TDA vector, the full-data container (`submission_fulldata`) packages the 1,604-D Stage-2 bundle containing 4 spatial columns (test AUC `0.9687` vs. `0.9661`, `rank_metric` `0.9045` vs. `0.9047`).
5. **External calibration requirement:** The site-calibration column in the external validation table reflects a deployment scenario where labeled examples from the target hospital are available, and should be interpreted separately from zero-shot results.

### Planned Improvements (Roadmap)

* ✅ **Out-of-Fold (OOF) Stage-1 proposals (`V7.0`):** Completed with 5-fold stratified OOF + dynamic 1:1 control resampling (0 JSRT in train/val), lifting 242 Pure JSRT `rank_metric` to `0.8416` (`0.8479` Platt) and NODE21 test to `0.9069` (`AUC 0.9748`).
* ✅ **Matched-proposal feature attribution (`V7.0`):** Completed on identical `153,186` OOF proposals; pure 1,600-D TDA significantly outperformed 92-D classical radiomics on both 242 JSRT (`p = 0.0019` Stage-2, `p = 0.0213` fusion) and 734 NODE21 (`p = 4.61e-6` Stage-2, `p = 0.0049` fusion).
* ✅ **Probability calibration & latency audit (`V7.0`):** Post-hoc Platt scaling reduced `ECE` by >97% (`0.2049 → 0.0010` NODE21, `0.3603 → 0.0087` JSRT); measured TDA CPU latency is `~0.8 s/patient`.
* ✅ **Mask-edge artifact fix (`V7.1`) & Spatially-aware Discrete Morse TDA (`V7.2`):** Fixed outside-lung filtration (`0 → 255`, `p = 0.439`) and added 36-D Discrete Morse critical-point & center-ridge skeleton features, doubling Stage-2-only `S@0.25` (`9.6% → 20.5%`) and reaching a new **NODE21 test record (`rank_metric 0.9119`, `AUC 0.9786`, DeLong vs. Pure PI `p = 0.0095`)**.
* 🔲 **Domain-shift & 8-bit JPEG resilience:** Introduce uncertainty-gated late fusion (and 8-bit/JPEG domain randomization) so lossy external sites (`V6.9x` VinDr-CXR) do not degrade Stage-1 ranking when topological signal quality drops.
* 🔲 **Transformer + CNN ensemble, box refinement & early-exit gating:** Pair `ResNet50` with a modern CXR Transformer/Attention detector (`RAD-DINO` / `RT-DETR`) for dynamic boxes + backbone-agnostic TDA validation, and add Stage-1 early-exit gating to skip CPU PH on clear negatives.

---

## Related Documents

* Technical methodology and mathematical details: [`TECHNICAL_METHOD.md`](TECHNICAL_METHOD.md)
* Grand-Challenge container guide: [`submission_docker/README.md`](submission_docker/README.md)

---
---

<a id="tr"></a>
# NODE21 — İki Aşamalı Akciğer Nodülü Tespiti (Derin Öğrenme + Topolojik Veri Analizi)

Göğüs röntgenlerinde (CXR) akciğer nodülü adaylarını **tespit eden** ve bu adayları **topolojik şekil analiziyle** yeniden sıralayıp yanlış alarmları eleyen iki aşamalı bir tespit sistemi.

* **1. Aşama (Konum):** CXR vakıf omurgalı (`torchxrayvision` `resnet50-res512-all`) bir CenterNet dedektörü, her röntgende en olası 50 şüpheli noktayı belirler ve `56×56` sabit aday kutuları üretir.
* **2. Aşama (Şekil):** Her adayın etrafından `32×32` (çekirdek) ve `64×64` (çevre) yamalar kırpılır; **kübik kalıcı homoloji (cubical persistent homology)** ile 1.600 boyutlu saf topolojik bir temsil çıkarılır ve gradient-boosting (`HistGradientBoostingClassifier`) ile puanlanır.
* **Geç Füzyon:** İki aşamanın standartlaştırılmış puanları sabit ağırlıklarla birleştirilir:
  `S = σ(0,55 · z(s₁) + 0,45 · z(p_TDA))`.

---

## Mimari ve Tasarım Mantığı

```mermaid
flowchart LR
    A["Girdi Röntgen (.mha)<br/>1024×1024, 12-bit"] --> B["Ön İşleme<br/>PSPNet akciğer maskesi + dilasyon<br/>Akciğer p1–p99 kanonikleştirme<br/>c_lungref → [0, 255]"]
    B --> C["1. Aşama — Konum<br/>FoundationCenterNet<br/>(xrv resnet50-res512-all)"]
    C --> D["3 ölçek (0.9 / 1.0 / 1.1) × flip TTA<br/>3×3 tepe + 8 px mesafe-NMS<br/>En iyi 50 aday (cx, cy, s₁)"]
    D -- "yalnız koordinat (cx, cy)" --> E["2. Aşama — Şekil<br/>32×32 çekirdek + 64×64 çevre<br/>H0 + H1 kübik kalıcı homoloji<br/>20×20 Kalıcılık İmgesi"]
    E --> F["1.600 boyutlu saf TDA vektörü<br/>(2 yama × 2 homoloji × 20×20)"]
    F --> G["HistGradientBoosting<br/>(s₁ girdisi YOK)"]
    D -- "s₁ skoru" --> H["z(s₁)"]
    G -- "p_TDA skoru" --> I["z(p_TDA)"]
    H --> J{"Geç Füzyon<br/>0,55·z(s₁) + 0,45·z(p_TDA)"}
    I --> J
    J --> K["Skorlu kutular (56×56)<br/>+ hasta olasılığı"]
```

![İki Aşamalı Tespit ve Topolojik İmza Özeti](artifacts/figures/pipeline_overview.png)
*Kilitli NODE21 test kümesinden gerçek bir örnek (`n1066`): 1. aşama `56×56` kutu tespiti ve `32×32` / `64×64` yama kırpıntısı (sol), gerçek `20×20` `H₀/H₁` Kalıcılık İmgeleri (orta) ve gerçek nodül ile en güçlü zor-negatif yanlış alarmın 1. aşama, 2. aşama TDA ve geç füzyon puanları (sağ).*

Mimariyi şekillendiren temel tasarım kararları ve gerekçeleri:

1. **İki aşamanın görev ayrımı (konum vs. şekil):**
   1. aşama dedektörü lezyonların yerini yüksek yakalama oranıyla bulur (`Recall@K50 = %99,1` doğrulama, `%95,3` dış JSRT), ancak düşük yanlış-alarm bütçelerinde ve yeni hastanelerde sahte pozitiflere açıktır. 2. aşamadaki kübik TDA ise piksel koordinatına doğrudan bakmadığı için tek başına kutu konumlandırmada zayıftır (ör. dış JSRT'de tek başına hasta AUC `0,970` iken `S@0,25` yalnızca `%2,7`), fakat bir kutunun içindeki yoğunluk topolojisinin gerçek bir nodüle ait olup olmadığını güçlü biçimde ayırt eder. İki aşama bu yüzden "nerede?" ve "şekli tutarlı mı?" sorularını ayrı ayrı çözer.
2. **1. aşama skorunun 2. aşamaya verilmemesi (önyargı izolasyonu):**
   1. aşama, 2. aşamaya yalnızca aday koordinatlarını `(cx, cy)` iletir; 1. aşamanın olasılık/ısı skoru `s₁` **hiçbir zaman** 2. aşama sınıflandırıcısının girdi sütunlarına eklenmez (`stage1_score_included = False`). İki katman farklı özellik uzaylarına (1. aşama: CNN doku/bağlam, 2. aşama: topolojik kalıcılık) baktığından, `s₁`'i 2. aşamaya girdi olarak vermek ağaç modelinin 1. aşamanın yanlış-pozitif önyargısını kopyalamasına yol açar. İki skorun ayrı üretilip yalnızca son z-füzyonda birleştirilmesi iki dal arasındaki korelasyonu düşük tutar (`r(p_TDA, s₁) ≈ 0,22`) ve füzyon kazancını korur.
3. **Yerel yama yerine akciğer-geneli kanonikleştirme (`c_lungref`):**
   Her `32×32` veya `64×64` yamayı kendi min–max değerine göre `[0, 255]` aralığına germek, homojen sağlıklı dokudaki küçük gürültüleri bile yapay olarak nodül kontrastına çıkarır. Bunun yerine normalizasyon hastanın tüm akciğer maskesi içindeki `p1–p99` yüzdelikleriyle tek seferde yapılır. Bu adım aynı zamanda 12-bit röntgenlerin 16-bit (`65535`) tavanına bölünerek ~4-bit'e sıkışması sorununu da giderir.
4. **Çift ölçek (`32×32` + `64×64`) ve saf topolojik temsil (1.600 boyut):**
   `32×32` yama adayın çekirdek yapısını, `64×64` yama ise çevre parankim ve damar bağlamıyla kontrastını taşır. Aynı yamaları ham piksel olarak inceleyen küçük bir CNN `0,652` AUC'de kalırken, `H0/H1` Kalıcılık İmgeleri (Persistence Image) aynı adaylarda `0,926` AUC üretir. Ek uzamsal konum sütunları (4 özellik) kurum içinde ek kazanç getirmediği için çıkarılmış; kutu-içi radyal, uzaklık dönüşümü (EDT) ve Vietoris-Rips graf filtrasyonları da sınanmış, ancak dış hastanede kutu-merkezleme farkına duyarlı oldukları görüldüğünden ana mimari en sade ve genellenebilir olan **saf 1.600** temsilde bırakılmıştır.
5. **Sabit kutu ve dondurulmuş füzyon parametreleri:**
   Füzyon z-referansı (`mean/std`) ve ağırlıklar (`0,55 / 0,45`) doğrulama kümesinde bir kez sabitlenir; testte veya harici veride yeniden ayarlanmaz. Kutu boyutu sabit `56×56 px` olarak kullanılır (öğrenilmiş dinamik yarıçap kafası resmî `IoU > 0,20` metriğinde ek artış sağlamamıştır).

---

## Sonuçlar

### Kurum İçi (NODE21 — 56×56 kutu, resmî `IoU > 0,20` eşleşmesi)

**Test kümesi — 734 hasta / 229 lezyon (nihai raporlanan konfigürasyon: V7.3, Arm C):**

| Ölçüt | Değer |
| :--- | ---: |
| Hasta AUC (top-1) | **0,9814** *(Platt: 0,9825)* |
| `rank_metric` (`0,75·AUC + 0,25·S@0,25`) | **0,9142** |
| S@0,25 | **%72,1** |

*Önceki mühürlü referans (V6.9m pure-1600): Hasta AUC **0,9661**, `rank_metric` **0,9047**, S@0,125 **%60,7**, S@0,25 **%72,1**, S@0,50 **%76,4**.*

> ⚠️ **Test bölmesi kullanım defteri / seçim etkisi notu.** NODE21 test bölmesi geliştirme sırasında en az **10 kez** değerlendirilmiştir: V6.4 mührü → V6.9 mührü → V6.9f → V6.9i → V6.9m mührü → V6.9v (6. beyan edilen kullanım) → V7.0 → V7.1 → V7.2 → V7.3. Bu nedenle **kurum içi NODE21 test sayıları seçim yanlılığı taşır** ve dokunulmamış nihai test skoru olarak okunmamalıdır. Yanlılıksız genelleme kanıtı aşağıdaki **Saf JSRT sıfır-eğitim** ve **VinDr-CXR** sonuçlarıdır.

**Doğrulama kümesi — 734 hasta / 231 lezyon:** Füzyon Hasta AUC **0,9836**, `rank_metric` **0,9304**, S@0,25 **%77,1**, S@0,50 **%79,7**. 1. aşama aday yakalama: **Recall@K20 `0,9827` · Recall@K50 `0,9913`**.

### Dış Doğrulama (Eğitimde Hiç Görülmemiş Hastaneler)

| Kohort | Sıfır-Eğitim (Zero-Shot) | Yerel Etiketle Kalibrasyon (`N=160`) |
| :--- | :--- | :--- |
| **Saf JSRT** *(Japonya, 149 nodüllü + 93 sağlıklı = 242, 12-bit `.mha`)* | Recall@K10 **%86,6** · K50 **%95,3** · AUC **0,9197** (top-1) / **0,9652** (noisy-OR) · S@0,25 **%52,4** · `rank_metric` **0,8206** | AUC **0,9662** · S@0,25 **%56,4** · S@0,50 **%66,4** · `rank_metric` **0,8656** |
| **VinDr-CXR** *(Vietnam, 400 görüntü, 8-bit JPEG)* | AUC **0,6376** | AUC **0,7935** |

> Kayıpsız 12-bit dış merkezde (JSRT) sıfır-eğitim performansı yüksek başlamakta ve az sayıda yerel etiketle kurum içi test düzeyine ulaşmaktadır. Düşük kaliteli 8-bit JPEG merkezde (VinDr) sıfır-eğitim düşük başlamakta, ancak yerel kalibrasyonun sağladığı göreli artış daha büyük olmaktadır.

### V7.0 — Sızıntısız 5-Katlı OOF (0-JSRT) + Özellik Ayrıştırma ve Kalibrasyon

Aşama-1 → Aşama-2 eğitim dağılım kaymasını (*in-sample proposal bias*) gidermek ve **242 JSRT hastasının tamamını (149 nodüllü + 93 sağlıklı kontrol)** eğitim, PI aralıkları ve doğrulama kalibrasyonundan %100 izole tutmak için dinamik 1:1 kontrol örneklemeli 5-fold OOF Aşama-1 topluluğu eğitildi (`v7_0_oof_nojsrt_master.py`). Birebir aynı `153.186` OOF adayı üzerinde saf 1.600D TDA ile 92D klasik radyomik (`GLCM`, `HOG`, `LoG`, `Sobel`, merkez-halka ve yoğunluk istatistikleri) kıyaslandı:

| Kohort (`V7.0`, 0-JSRT Eğitimli) | Yalnız Aşama-1 (5-Fold Ens) | A1 + Klasik Radyomik (`92D`) | **A1 + Saf TDA (`1.600D`)** | DeLong `p` (TDA vs. Rad) |
| :--- | ---: | ---: | ---: | ---: |
| **242 Saf JSRT (Sıfır-Eğitim Dış)** — `rank_metric` | 0,7635 | 0,8236 | **0,8416** *(Platt: **0,8479**)* | — |
| **242 Saf JSRT** — Hasta AUC (Top-1 / Noisy-OR) | 0,8547 / 0,8851 | 0,9258 / 0,9644 | **0,9431 / 0,9802** *(Platt: **0,9762 / 0,9891**)* | **0,0213 / 0,0013** |
| **242 Saf JSRT** — Yalnız Aşama-2 AUC (TDA vs. Rad) | — | 0,9510 | **0,9799** | **0,0019** |
| **734 NODE21 Test** — `rank_metric` / 4-Kaynak Makro | 0,8747 / 0,8531 | 0,9029 / 0,8881 | **0,9069 / 0,9055** | — |
| **734 NODE21 Test** — Hasta AUC (Top-1 / Noisy-OR) | 0,9407 / 0,9522 | 0,9651 / 0,9819 | **0,9748 / 0,9922** *(Platt: **0,9869 / 0,9957**)* | **0,0049 / 0,0049** |
| **734 NODE21 Test** — Yalnız Aşama-2 AUC (TDA vs. Rad) | — | 0,9543 | **0,9854** | **4,61e-6** |

* **Post-hoc Platt kalibrasyonu:** Aday düzeyi `ECE` hatasını NODE21 testte `0,2049 → 0,0010` (`Brier 0,0931 → 0,0078`), 242 JSRT'de `0,3603 → 0,0087` (`Brier 0,2198 → 0,0152`) düzeyine indirdi.
* **Hasta başı çıkarım süresi (RTX 4050 + 8 iş parçacığı CPU):** Aşama-1 `297 ms` (tek model) / `1,3 sn` (5-fold ensemble); Aşama-2 TDA **`~0,8 sn/hasta`** (92D klasik radyomikten `~2,4 sn/hasta` 3× hızlı).
* **V7.1 Maske sınırı düzeltmesi (`border=255`) ve L2 kontrolü (`v7_1_mask_border_fix_ablation.py`, `v7_1b_l2_reg_check.py`):** Akciğer dışı piksellerin `255` yapılması sol üst `(birth=0, pers=220)` artefaktını istatistiksel kayıp olmadan temizledi (`NODE21 rank 0,9061`, `DeLong p = 0,439`; `JSRT Platt rank 0,8478`, `p = 0,118`). `VarianceThreshold(1e-6)` + `l2_regularization=1.0` NODE21'i `0,9076`, JSRT'yi `0,8358` yaptı.
* **V7.2 Ayrık Morse Kritik Noktalar + Sırt İskeleti (`v7_2_morse_ablation.py`, +36D):** `V7.1` Saf PI'ya 36 konumsal Ayrık Morse ve merkez sırt iskeleti özelliği (`1.636D`) eklemek, yalnız Aşama-2 lokalizasyonunu (`S@0,25`) 2 katına çıkardı (`%9,6 → %20,5`), **NODE21 testinde yeni rekor (`rank_metric 0,9119`, `AUC 0,9786`, `Noisy-OR 0,9927`, `S@0,25 %71,2`; Saf PI'ya göre DeLong `p = 0,0095`)** kırdı ve **242 Saf JSRT**'yi `rank_metric 0,8350`'ye (`S@0,25 %52,4`, Platt `0,8457`) taşıdı.
* **V7.3 Çoklu-Görünüm Gradyan Filtrasyonu + Topolojik Özetler (`v7_3_multiview_summary_ablation.py`):** Gauss gradyan büyüklüğü (`σ = 1,0`) kübik PH özetlerinin eklenmesi (yoğunluk özetleriyle toplam `+48B`, `Kol B`) NODE21 testinde **`rank_metric 0,9142`, `S@0,25 %72,1`** ve 242 Saf JSRT'de **`0,8371`, `S@0,25 %53,0`** elde etti; kompakt `10×10` gradyan PI'larının eklenmesi (`Kol C`, `1.946` aktif öznitelik, en yüksek `val693` kapısı `0,9376`) NODE21 Top-1 AUC'yi **`0,9814`**'e çıkardı (`Platt: 0,9825`, **V7.2'ye karşı DeLong `p = 0,0173`**) ve JSRT'yi V7.2 üzerinde korudu (`rank 0,8356`, `AUC 0,9396`, `Noisy-OR 0,9789`; CPU `~1,4 sn/hasta`, klasik radyomikten `~2,4 sn` hâlâ hızlı).

---

## Kurulum ve Veri Düzeni

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

Temel bağımlılıklar: `torch`, `torchxrayvision`, `gudhi`, `scikit-learn`, `SimpleITK`, `scipy`.

Beklenen veri yolları (NODE21 halka açık eğitim kümesi — depoda yer almaz):

| Yol | İçerik |
| :--- | :--- |
| `dataset_node21/cxr_images/proccessed_data/images/{pid}.mha` | `1024×1024` uint16 röntgenler (4.882 hasta) |
| `data/processed/zones/patients/{pid}/mask_5zones.mha` | Akciğer maskeleri (PSPNet çıktısı) |
| `data/processed/splits_v2/patient_splits.csv` | Hasta düzeyi train / val / test bölünmesi (`3.414 / 734 / 734`) |
| `data/processed/features_v5_1/lung_p1p99.json` | Hasta başına akciğer `p1–p99` yoğunluk sınırları |

Model ağırlıkları ve büyük önbellekler (`artifacts/v6_two_stage/checkpoints/`) sürüm kontrolü dışındadır; aşağıdaki komutlarla yeniden üretilir.

---

## Kullanım

### 1) Bilimsel Hat (Raporlanan Sonuçların Yeniden Üretimi)

```powershell
# 1. Aşama dedektör eğitimi (18 epoch: 5 donuk + 13 diferansiyel ince ayar)
python pipelines/v6_two_stage/v6_6_train_foundation.py
# -> artifacts/v6_two_stage/checkpoints/M5_foundation.pt

# 2. Aşama aday + PI önbelleği ve saf 1.600 HGB paketinin üretimi
python pipelines/v6_two_stage/v6_9l_spatial_ablation.py
python pipelines/v6_two_stage/v6_9m_pure1600_seal.py
# -> artifacts/v6_two_stage/checkpoints/stage2_foundation_tda_hgb_pure1600.joblib
# -> artifacts/v6_two_stage/v6_9m_pure1600_seal.json
```

### 2) Tek Görüntü Çıkarımı ve Docker Konteyneri

```powershell
# %100 veriyle dağıtım paketini üret ve sözleşmeyi dondur
python pipelines/v6_two_stage/v6_7_train_fulldata.py
python pipelines/v6_two_stage/v6_7_build_fulldata_stage2.py
python pipelines/v6_two_stage/v6_7_freeze_config.py

# Tek görüntü çıkarımı / hızlı öz-test
python pipelines/v6_two_stage/v6_7_submission_infer.py --image <rontgen.mha>
python pipelines/v6_two_stage/v6_7_submission_infer.py --smoke
```

Çevrimdışı (`--network=none`) Grand-Challenge konteyner kurulumu ve girdi/çıktı sözleşmesi için bkz. [`submission_docker/README.md`](submission_docker/README.md).

---

## Depo Yapısı

```text
pipelines/v6_two_stage/     İki aşamalı hattın eğitim, çıkarım ve ablasyon betikleri
src/node21_tda/             TDA özellik çıkarıcı, akciğer segmentasyonu ve veri yardımcıları
artifacts/v6_two_stage/     JSON ölçüm kayıtları (ağırlık ve önbellekler gitignore altında)
artifacts/v7_oof_nojsrt/    V7.0 0-JSRT 5-fold OOF JSON raporu (ağırlık/önbellek gitignore)
submission_docker/          Grand-Challenge Docker konteyneri (Dockerfile, process.py)
data/, dataset_node21/      Veri dizinleri (sürüm kontrolü dışı)
```

---

## Sınırlar ve Bilinen Kısıtlar

1. **Ön-eğitim kaynak örtüşmesi:** NODE21 açık kaynaklı CXR veri setlerinden derlenmiştir ve kullanılan vakıf omurga (`xrv resnet50-res512-all`) bu korpusların bir kısmını (pozitiflerin `%82,9`'u) kutusuz sınıflandırma ön-eğitiminde görmüştür. Resmî ölçüt kutu tabanlıdır; ayrıca ilgili veri setlerini görmemiş temiz omurga ve tam izole JSRT (242 hasta) deneyleriyle kontrol edilmiştir.
2. **Sabit kutu geometrisi:** `56×56` sabit kutu ile çok büyük/küçük lezyonların küçük bir kısmı (testte `%1,7`, doğrulamada `%4,3`) geometrik olarak `IoU > 0,20` sınırına ulaşamaz.
3. **Test kümesi kullanımı:** NODE21 iç test bölmesi geliştirme döngüsü boyunca birden fazla kez değerlendirilmiştir; tek seferlik "dokunulmamış" testten ziyade yeniden kullanılan iç değerlendirme bölmesi olarak okunmalıdır.
4. **Dağıtım konteyneri farkı:** Bilimsel hat saf 1.600 TDA vektörünü kullanırken, tam-veriyle paketlenmiş konteyner (`submission_fulldata`) 4 uzamsal sütun içeren 1.604 boyutlu 2. aşama paketini kullanır (testte AUC `0,9687` vs `0,9661`, `rank_metric` `0,9045` vs `0,9047`).
5. **Harici kalibrasyon koşulu:** Dış doğrulama tablosundaki kalibrasyon sütunu hedef hastaneden etiketli örnek temin edilebildiği senaryoyu yansıtır; sıfır-eğitim sütunundan ayrı değerlendirilmelidir.

### Planlanan İyileştirmeler (Yol Haritası)

* ✅ **Out-of-Fold (OOF) 1. Aşama aday üretimi (`V7.0`):** 5-fold stratifike OOF + dinamik 1:1 kontrol örneklemesi (0-JSRT) ile tamamlandı; 242 Saf JSRT `rank_metric` `0,8416`'ya (`0,8479` Platt), NODE21 test `0,9069`'a (`AUC 0,9748`) yükseldi.
* ✅ **Eşleştirilmiş adaylarda özellik ayrıştırma ablasyonu (`V7.0`):** Birebir aynı `153.186` OOF adayında saf 1.600D TDA, 92D klasik radyomiği hem 242 JSRT'de (`p = 0,0019` Aşama-2, `p = 0,0213` füzyon) hem 734 NODE21'de (`p = 4,61e-6` Aşama-2, `p = 0,0049` füzyon) istatistiksel olarak geçti.
* ✅ **Olasılık kalibrasyonu ve çıkarım süresi ölçümü (`V7.0`):** Post-hoc Platt ölçekleme `ECE`'yi >%97 düşürdü (`0,2049 → 0,0010` NODE21, `0,3603 → 0,0087` JSRT); TDA CPU süresi `~0,8 sn/hasta` ölçüldü.
* ✅ **Maske kenarı düzeltmesi (`V7.1`) ve Uzamsal Duyarlı Ayrık Morse TDA (`V7.2`):** Akciğer dışı filtrasyon düzeltildi (`0 → 255`, `p = 0,439`) ve 36D Ayrık Morse kritik nokta + merkez sırt iskeleti özellikleri eklendi; yalnız Aşama-2 `S@0,25` 2 katına çıktı (`%9,6 → %20,5`) ve **NODE21 testinde yeni rekor (`rank_metric 0,9119`, `AUC 0,9786`, Saf PI'ya göre DeLong `p = 0,0095`)** elde edildi.
* 🔲 **8-bit JPEG ve domain-shift dayanıklılığı:** Kayıplı dış merkezlerde (`V6.9x` VinDr-CXR) topolojik sinyal zayıfladığında 1. aşama sıralamasını bozmamak için güven-kapılı geç füzyon (*uncertainty-gated fusion*) ve 8-bit/JPEG alan rastgeleleştirme (*domain randomization*) eklemek.
* 🔲 **Transformer + CNN ensemble, kutu iyileştirme ve erken eleme:** `ResNet50`'yi modern CXR Transformer/Attention dedektörüyle (`RAD-DINO` / `RT-DETR`) birleştirerek dinamik kutu + omurga-bağımsız TDA doğrulaması yapmak ve bariz negatiflerde CPU PH atlayan erken eleme (*early-exit gating*) eklemek.

---

## İlgili Belgeler

* Yöntem ve matematiksel ayrıntılar: [`TECHNICAL_METHOD.md`](TECHNICAL_METHOD.md)
* Grand-Challenge konteyner kılavuzu: [`submission_docker/README.md`](submission_docker/README.md)
