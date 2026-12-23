# GSE10072 Lung Adenocarcinoma Classification

A reproducible, leakage-aware machine-learning baseline for distinguishing lung
adenocarcinoma from non-tumour lung tissue using public microarray gene-expression
data from NCBI GEO (`GSE10072`).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![CI](https://github.com/morgan254917/geo-lung-cancer-ml/actions/workflows/ci.yml/badge.svg)

## Research question

Do genome-wide transcriptomic measurements from the `GSE10072` lung cancer
cohort separate lung adenocarcinoma samples from non-tumour lung tissue with
strong held-out performance while recovering biologically coherent lung and
tumour-associated gene signatures? This project answers that question with a
leakage-aware scikit-learn pipeline, strict label auditing, and biological
marker evaluation.

## Dataset

- **GEO accession:** [GSE10072](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE10072)
- **Study:** Landi MT, Dracheva T, Rotunno M, et al. *Gene expression signature
  of cigarette smoking and its role in lung adenocarcinoma development and
  survival.* PLoS ONE. 2008;3(2):e1651.
- **Samples:** 107 (58 lung adenocarcinoma, 49 non-tumour lung) spanning 74
  unique patients (`GTxxxxx` IDs: 33 matched tumour/normal pairs, 41 unpaired)
- **Platform:** Affymetrix Human Genome U133A (`GPL96`), 22,283 probes
- **Data type:** Gene-expression microarray (log2-scale; max observed value 15.2)

The raw series matrix (`GSE10072_family.soft.gz`) is downloaded at run time and
excluded from version control.

## Methods

1. **Download and label extraction.** The `GSE10072` family SOFT archive is
   fetched from NCBI GEO (HTTPS streaming download with `GEOparse.get_GEO`
   fallback) and parsed with `GEOparse`. Expression values are pivoted to a
   samples × probes matrix. Sample labels are parsed from `title`,
   `source_name_ch1`, `characteristics_ch1`, and `description`, checking
   non-tumour patterns (`normal`, `non-tumor`, `non-tumour`, `non-tumors`,
   `non-cancer`, `control`, `healthy`, `adjacent`) **before** tumour patterns
   (`tumor`, `tumour`, `tumors`, `tumours`, `adenocarcinoma`, `carcinoma`,
   `cancer`, `malignant`) so phrases like `"non-tumor lung tissue"` cannot
   false-match the tumour regex. Every retained sample is logged to
   `outputs/label_audit.csv`, and an error is raised if either class has fewer
   than 5 samples. Probe-to-gene-symbol annotations are extracted from `GPL96`
   (21,225 mappings).
2. **Preprocessing.** Values are checked for scale (`max > 50` triggers
   `log2(clip(x, lower=1.0))`); `GSE10072` has max expression `15.2` and is
   kept on its log scale. Probes with `>50%` missing values or variance `< 0.01`
   are removed, retaining 22,246 / 22,283 probes.
3. **Train/test split.** Stratified 75/25 holdout (`n_train = 80`,
   `n_test = 27`), fixed `random_state = 42`.
4. **Leakage-aware pipelines.** Four `scikit-learn` pipelines place
   `SimpleImputer(strategy="median")` and `SelectKBest(f_classif, k=500)`
   **inside** the pipeline so imputation and feature selection never see
   validation or test folds:
   - **L2 logistic regression** (`StandardScaler`, balanced class weights)
   - **L1 logistic regression** (`StandardScaler`, `liblinear`, balanced class weights)
   - **Random forest** (500 trees, balanced class weights)
   - **Histogram gradient boosting** (`max_iter=300`, `learning_rate=0.05`)
5. **Cross-validation.** Repeated stratified 5-fold CV (5 repeats, 25 folds)
   on the training set only. Models are ranked by mean CV ROC AUC.
6. **Held-out test evaluation.** Each model is refit on the full training set
   and evaluated once on the held-out test set. Bootstrap 95% confidence
   intervals (1,000 resamples, seed 42) are computed for ROC AUC, PR AUC,
   balanced accuracy, and accuracy of the top-ranked model.
7. **Biological interpretation.** Model-internal importances (`feature_importances_`
   or `|coef_|`, with permutation importance fallback) are extracted for the
   500 selected probes, mapped to HGNC gene symbols from `GPL96`, and checked
   against a curated panel of 21 known lung adenocarcinoma markers spanning
   alveolar/surfactant identity, proliferation, and extracellular matrix (ECM)
   remodelling.

## Results

Run on `GSE10072` (107 samples: 58 tumour, 49 non-tumour; 22,246 probes after
QC; Python 3.12.4, `scikit-learn` 1.10.0, `random_state=42`):

| Model | CV ROC AUC | Test ROC AUC | Test Bal. Acc. | Test F1 |
|-------|-----------|--------------|----------------|---------|
| random_forest | 1.000 +/- 0.000 | 1.000 | 1.000 | 1.000 |
| logistic_l2 | 0.999 +/- 0.003 | 1.000 | 1.000 | 1.000 |
| logistic_l1 | 0.999 +/- 0.004 | 1.000 | 1.000 | 1.000 |
| gradient_boosting | 0.933 +/- 0.057 | 0.883 | 0.883 | 0.903 |

Best model by CV ROC AUC: **random_forest**

Bootstrap 95% CIs (best model, test set):

| Metric | Mean | 95% CI |
|--------|------|--------|
| roc_auc | 1.000 | [1.000, 1.000] |
| pr_auc | 1.000 | [1.000, 1.000] |
| balanced_accuracy | 1.000 | [1.000, 1.000] |
| accuracy | 1.000 | [1.000, 1.000] |

*Note on `gradient_boosting`:* `HistGradientBoostingClassifier` uses default
`min_samples_leaf=20`, which is conservative for 64 training samples per CV
fold and explains its lower performance relative to random forest and
regularized logistic regression.

### Top 10 predictive probes (`random_forest`)

| Probe ID | Gene Symbol | Importance |
|----------|-------------|------------|
| `208982_at` | `PECAM1` | 0.0300 |
| `205779_at` | `RAMP2` | 0.0298 |
| `207761_s_at` | `METTL7A` | 0.0259 |
| `206701_x_at` | `EDNRB` | 0.0238 |
| `212097_at` | `CAV1` | 0.0234 |
| `209555_s_at` | `CD36` | 0.0222 |
| `200878_at` | `EPAS1` | 0.0221 |
| `206481_s_at` | `LDB2` | 0.0217 |
| `204677_at` | `CDH5` | 0.0217 |
| `205357_s_at` | `AGTR1` | 0.0201 |

### Known lung adenocarcinoma markers found among the 500 selected probes

| Probe ID | Gene Symbol | Importance | Role |
|----------|-------------|------------|------|
| `214387_x_at` | `SFTPC` | 0.0117 | Surfactant / AT2 identity |
| `205982_x_at` | `SFTPC` | 0.0099 | Surfactant / AT2 identity |
| `215454_x_at` | `SFTPC` | 0.0080 | Surfactant / AT2 identity |
| `211735_x_at` | `SFTPC` | 0.0039 | Surfactant / AT2 identity |
| `201291_s_at` | `TOP2A` | 0.0020 | Cell proliferation |
| `214199_at` | `SFTPD` | 0.0001 | Surfactant / AT2 identity |
| `209875_s_at` | `SPP1` | 0.0000 | ECM / osteopontin |
| `214710_s_at` | `CCNB1` | 0.0000 | Cell proliferation (G2/M) |
| `201292_at` | `TOP2A` | 0.0000 | Cell proliferation |

*(Five unique panel genes across nine probes appeared in the top 500
ANOVA-selected features.)*

## Biological interpretation

In bulk lung adenocarcinoma versus non-tumour lung transcriptomics, strong
separation is expected from two complementary biological axes: (1) **loss of
normal alveolar and vascular differentiation** — surfactant and lung-identity
genes (`SFTPC`, `SFTPA1`, `SFTPA2`, `SFTPB`, `SFTPD`, `SCGB1A1`, `NAPSA`,
`NKX2-1`) and normal capillary/stromal markers are typically downregulated in
solid tumours — and (2) **tumour proliferation and ECM remodelling**, where
cell-cycle genes (`MKI67`, `TOP2A`, `CCNB1`, `CDK1`), matrix genes (`COL1A1`,
`COL1A2`, `SPP1`, `MMP2`), and epithelial/EMT markers (`CEACAM5`, `CEACAM6`,
`KRT19`, `VIM`, `FN1`) are typically upregulated.

The empirical `random_forest` results reflect this biology clearly. Nine of the
top ten probes represent microvascular, endothelial, and alveolar-integrity
genes characteristic of healthy lung parenchyma (`PECAM1`, `RAMP2`, `EDNRB`,
`CAV1`, `CD36`, `EPAS1`, `LDB2`, `CDH5`, `AGTR1`) alongside `METTL7A`, which
is repeatedly reported as downregulated in lung adenocarcinoma. In addition,
five curated marker genes — **surfactant genes** (`SFTPC` across 4 probes,
`SFTPD`), **proliferation genes** (`TOP2A` across 2 probes, `CCNB1`), and an
**ECM marker** (`SPP1`) — were selected within the top 500 features. Because
bulk tissue compares tumour cells against vascularized alveolar parenchyma,
these associations reflect tissue-composition and tumour-vs-normal biology
rather than proof of causal driver mechanisms.

## Limitations

- **Single dataset:** Results are from `GSE10072` only (Affymetrix U133A
  microarray). External validation on an independent cohort (e.g., TCGA-LUAD
  RNA-seq or an independent GEO series) is required before generalizing.
- **Matched patient pairing not yet grouped:** Audit of `outputs/label_audit.csv`
  identifies **74 unique patients** (`GTxxxxx`), including **33 matched
  tumour/normal pairs**. The current stratified random split can place a
  patient's tumour and normal samples in opposite splits; a natural next step
  is patient-grouped splitting (`GroupShuffleSplit` / `StratifiedGroupKFold`).
- **Probe-to-gene ambiguity:** Affymetrix `GPL96` annotations can map multiple
  probes to one gene (as seen for `SFTPC` and `TOP2A`) or one probe to multiple
  symbols (split on `"///"`, first symbol kept).
- **Small test set and ceiling metrics:** With `n_test = 27`, perfect separation
  yields degenerate bootstrap intervals (`[1.000, 1.000]`). A single unseen
  sample error would noticeably shift metrics.
- **Model-internal importance bias:** Random forest Gini importance can favor
  correlated features and spread importance across duplicate probes (e.g.,
  `SFTPC`), while probes with strong univariate signal may receive zero Gini
  splits once redundant markers are chosen.
- **Not a clinical diagnostic tool:** This repository is a reproducible
  research and educational baseline, not a medical device or clinical test.

## Reproducibility

- Fixed `random_state = 42` across train/test split, CV folds, models, and
  bootstrap resampling (configured in `config/default.yaml`).
- Exact runtime versions, OS, platform, and config snapshot are written to
  `outputs/environment.txt` on every run.
- `requirements-lock.txt` records a tested reference pin set; `pyproject.toml`
  declares compatible version ranges (including `six>=1.16` for `GEOparse`).
- `models.py` supports both `scikit-learn` 1.3–1.7 (`penalty`/`C`) and 1.8–1.10+
  (`l1_ratio`/`alpha`) APIs automatically.

## Setup

```bash
git clone https://github.com/morgan254917/geo-lung-cancer-ml.git
cd geo-lung-cancer-ml
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## How to run

Run unit tests and linting:

```bash
pytest -v
ruff check src tests
```

Run the quick smoke pipeline (1 CV repeat, 100 bootstrap resamples):

```bash
python -m geo_lung_cancer --quick
```

Run the full pipeline (5×5 repeated stratified CV, 1,000 bootstrap resamples):

```bash
python -m geo_lung_cancer
# or via the installed console script:
geo-lung-cancer --config config/default.yaml --output-dir outputs
```

## Outputs

All generated artifacts are written to `outputs/` (gitignored):

| File | Description |
|------|-------------|
| `model_metrics.csv` | CV and held-out test metrics for all four models |
| `cv_results.csv` | Per-metric CV mean and SD across all repeats/folds |
| `bootstrap_ci.csv` | Bootstrap 95% CIs for the best model on the test set |
| `top_probes.csv` | Importance scores and gene symbols for all 500 selected probes |
| `known_markers_in_top_probes.csv` | Curated lung adenocarcinoma markers present among selected probes |
| `label_audit.csv` | Per-sample GSM ID, assigned label, and raw metadata text |
| `run_summary.txt` | Plain-text summary of dataset, metrics, CIs, and top probes |
| `summary_table.md` | Markdown results tables suitable for reports |
| `environment.txt` | Timestamp, Python version, library versions, and config |
| `class_distribution.png` | Sample count bar plot by class |
| `roc_curves.png` | ROC curves for all four models on the test set |
| `pr_curves.png` | Precision-recall curves for all four models on the test set |
| `confusion_matrix.png` | Confusion matrix for the best model |
| `calibration.png` | Calibration curve for the best model |
| `top_probes.png` | Bar chart of the top 20 predictive probes with gene symbols |
| `cv_comparison.png` | Mean ± SD CV ROC AUC comparison across models |

## Author

**Morgan Karichu, PhD**
University of Nairobi | Kenya Agricultural and Livestock Research Organization (KALRO)
Email: karichumorgan@gmail.com

## Citation

If you use this software, please cite it using [CITATION.cff](CITATION.cff) and
cite the underlying dataset:

> Landi MT, Dracheva T, Rotunno M, et al. Gene expression signature of cigarette
> smoking and its role in lung adenocarcinoma development and survival. *PLoS
> ONE*. 2008;3(2):e1651.

## License

MIT License — see [LICENSE](LICENSE).
