# Classifying spinal pathology from spino-pelvic radiographic parameters

## 1. Background and motivation
Disc herniation and spondylolisthesis (one vertebra slipping forward over the one below) are common causes of low-back pain. Surgeons describe the sagittal (side-view) alignment of the pelvis and lumbar spine with a few angles and distances measured on a lateral radiograph, such as pelvic incidence, sacral slope and lumbar lordosis. This project asks how much diagnostic information those six numbers carry on their own. It also asks which classical ML model uses that information best when the data set is small and moderately imbalanced.

## 2. Research question
> Using only six spino-pelvic parameters, how well can a supervised classifier tell **Normal**, **Disk hernia** and **Spondylolisthesis** patients apart, and how much of that performance depends on the one feature that partly defines a diagnosis (`degree_spondylolisthesis`)?

## 3. Dataset

| Item              | Detail                                                                                                                                     |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| Kaggle            | <https://www.kaggle.com/datasets/uciml/biomechanical-features-of-orthopedic-patients> (files `column_3C_weka.csv`, `column_2C_weka.csv`)   |
| Original source   | UCI ML Repository, *Vertebral Column*, Barreto & Neto, doi:[10.24432/C5K89B](https://doi.org/10.24432/C5K89B)                              |
| Data collector    | Dr Henrique da Mota, Group of Applied Research in Orthopaedics (GARO), Centre Médico-Chirurgical de Réadaptation des Massues, Lyon, France |
| Licence           | CC BY 4.0 at UCI (attribution required). The Kaggle copy is a CSV conversion of the UCI Weka ARFF.                                         |
| Size              | 310 patients × 6 numeric features + 1 label. No missing values.                                                                            |
| Classes           | Normal 100 (32%), Disk hernia 60 (19%), Spondylolisthesis 150 (48%)                                                                        |
| Real or synthetic | **Real** clinical measurements. No demographics (age, sex) and no collection dates are provided.                                           |

**Features** (angles in degrees, pelvic radius in mm): pelvic incidence (PI), pelvic tilt (PT), lumbar lordosis angle, sacral slope (SS), pelvic radius, grade (degree) of spondylolisthesis.

**Data-quality audit (results/data_audit.json)**

| Check                           | Finding                                                                                                                             | Action                                                                            |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| Missing values / duplicate rows | 0 / 0                                                                                                                               | none                                                                              |
| Row order                       | The file is **sorted by class** (DH → SL → NO).                                                                                     | All splits are shuffled and stratified. Un-shuffled K-fold would be badly biased. |
| Collinearity                    | **PI = PT + SS exactly** (max residual 1e-8). This is a known geometric identity.                                                   | PI dropped from the model features. Ablation with PI kept shows no difference.    |
| Extreme values                  | One SL patient has `degree_spondylolisthesis` = 418.5 (next largest 148.8) and sacral slope 121.4. This is probably an entry error. | Kept (it is a real record). Ablation with it removed shows no difference.         |
| Negative values                 | PT < 0 in 8 rows; degree < 0 in 58 rows                                                                                             | Physiologically plausible (retroversion, retrolisthesis), so kept                 |
| Class imbalance                 | Disk hernia is 19% of patients                                                                                                      | Balanced class weights, macro metrics                                             |

**Limitations of the data:** a single centre, 310 patients, no demographics, unknown selection criteria (it is a case series, not a screening population), and no inter-observer measurement information.

## 4. ML problem definition
* **Type:** supervised multiclass classification (3 classes). A binary "abnormal vs normal" screening view is derived from the same model as P(DH) + P(SL).
* **Input:** PT, lumbar lordosis angle, SS, pelvic radius, degree of spondylolisthesis (5 features).
* **Target:** diagnosis ∈ {NO, DH, SL}.

## 5. Methodology

```
310 patients ── stratified, shuffled 75/25 split (seed 42)
   ├── train (232) ── GridSearchCV, 5-fold × 5 repeats ── 1-SE rule ──> final model
   └── test (78)   ── touched once: metrics + bootstrap 95% CI + explainability
Full data ── nested CV (outer 5-fold × 3 repeats, inner 5-fold) ── less split-dependent estimate for every model
Ablations (nested CV): no degree_spondylolisthesis · PI kept · outlier removed · Normal vs Disk hernia only
```

* **Preprocessing:** `StandardScaler` for the scale-sensitive models, fitted inside each `Pipeline` so the test folds never inform the scaling (no leakage). Tree models are unscaled. No imputation was needed.
* **Model selection rule:** the simplest model whose mean CV macro-F1 is within one standard error of the best one. Ties go to the more interpretable model.

## 6. Algorithms and why

| Model                           | Why it was included                                                                                            |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Dummy (majority / stratified)   | Floor that every model must beat                                                                               |
| Multinomial logistic regression | Interpretable, well calibrated, strong on small tabular data                                                   |
| k-NN                            | Non-parametric reference                                                                                       |
| SVM (RBF kernel)                | Flexible decision boundary that still behaves well at n ≈ 300                                                  |
| Random forest                   | Non-linear, robust to outliers                                                                                 |
| XGBoost                         | Gradient boosting. Included because it is a common strong tabular baseline, not because the data set is large. |

All models except k-NN and the dummies use balanced class weights (sample weights for XGBoost).

## 7. Evaluation metrics and why
* **Macro-F1** (primary) and **balanced accuracy**: every class counts equally, so the 19% disk-hernia class cannot be ignored. Plain accuracy would reward a model that neglects it.
* **Per-class sensitivity and specificity**: the clinically meaningful error rates.
* **One-vs-rest ROC-AUC and PR-AUC**: threshold-free ranking quality. PR-AUC is read against each class's prevalence.
* **MCC**, a confusion matrix, and **bootstrap 95% CIs** (2,000 resamples), because the test set is only 78 patients.

## 8. Results (actual run, seed 42; see `results/`)

**Model selection on the training set** (macro-F1, mean ± SD over 25 folds): SVM-RBF 0.845 ± 0.045 · logistic regression 0.833 ± 0.048 · random forest 0.807 · XGBoost 0.797 · k-NN 0.785 · dummy 0.217–0.359.
LR fell just outside 1 SE of the SVM (0.833 vs 0.836), so the **SVM (C = 10, γ = 0.01)** was selected.

**Nested CV, full data (15 outer folds)**: a less split-dependent estimate

| Model               | Macro-F1          | Balanced acc. | Macro AUC |
| ------------------- | ----------------- | ------------- | --------- |
| Logistic regression | **0.819 ± 0.039** | 0.826         | 0.961     |
| SVM (RBF)           | 0.807 ± 0.026     | 0.809         | 0.959     |
| Random forest       | 0.794 ± 0.046     | 0.802         | 0.949     |
| XGBoost             | 0.776 ± 0.053     | 0.781         | 0.941     |
| k-NN                | 0.755 ± 0.044     | 0.757         | 0.933     |
| Dummy (majority)    | 0.217             | 0.333         | 0.500     |

**Hold-out test set (n = 78), final SVM:**

| Metric                                        | Value [95% bootstrap CI]  |
| --------------------------------------------- | ------------------------- |
| Macro-F1                                      | 0.743 [0.628 – 0.839]     |
| Balanced accuracy                             | 0.738 [0.628 – 0.838]     |
| Accuracy                                      | 0.795 [0.705 – 0.885]     |
| MCC                                           | 0.672 [0.533 – 0.798]     |
| Macro ROC-AUC (OvR)                           | 0.947 [0.909 – 0.979]     |
| Macro PR-AUC                                  | 0.869 [0.781 – 0.946]     |
| Abnormal vs normal: sensitivity / specificity | 0.811 / 0.760 (AUC 0.910) |

| Class             | Sensitivity | Specificity | PPV   | n   |
| ----------------- | ----------- | ----------- | ----- | --- |
| Normal            | 0.760       | 0.811       | 0.655 | 25  |
| Disk hernia       | **0.533**   | 0.937       | 0.667 | 15  |
| Spondylolisthesis | 0.921       | 0.950       | 0.946 | 38  |

Confusion matrix (rows = true NO/DH/SL): `[[19,4,2],[7,8,0],[3,0,35]]`.

**Ablations (nested CV, macro-F1):**

| Setting                            | LR    | SVM   | RF    |
| ---------------------------------- | ----- | ----- | ----- |
| 5 features (main)                  | 0.819 | 0.807 | 0.794 |
| Without `degree_spondylolisthesis` | 0.706 | 0.735 | 0.709 |
| PI kept (6 features)               | –     | 0.808 | –     |
| Extreme outlier removed            | –     | 0.812 | –     |
| Binary Normal vs Disk hernia (AUC) | 0.889 | 0.875 | 0.825 |

**Explainability:** SHAP and permutation importance agree that `degree_spondylolisthesis` dominates, with sacral slope and pelvic radius next. Permutation importances for the remaining features are close to zero and noisy on 78 test patients (some are slightly negative).

## 9. Interpretation
* All models beat the dummy baselines by a wide margin. The six parameters carry real signal.
* **Spondylolisthesis is easy and partly circular.** Its sensitivity is 0.92, but that rests largely on `degree_spondylolisthesis`, the measured slip that defines the diagnosis. Removing that feature drops macro-F1 by roughly 0.07–0.11. A model is not needed to recognise a slip that has already been measured.
* **The clinically harder problem is Normal vs Disk hernia** (AUC ≈ 0.89 in nested CV, test sensitivity for DH only 0.53). Herniation is a soft-tissue diagnosis that pelvic geometry reflects only indirectly. Most of the errors are DH predicted as Normal.
* **The model ranking is not robust.** On the test set XGBoost happened to score highest (macro-F1 0.83), yet it ranked 4th in both training CV and nested CV. With 78 test patients, differences of about 0.05 are within noise. Picking the model by test score would be test-set overfitting, so the pre-registered choice (SVM) is reported. Logistic regression performs as well as the SVM and is easier to interpret, so it is a defensible alternative.
* These are **predictive associations** within one referral sample. They do not show that pelvic geometry causes either condition.

## 10. Limitations
Single-centre, small (n = 310) case series with unknown selection, so prevalences do not reflect any real population. No demographics, so bias across age and sex cannot be assessed. No external validation. The measurements come from manually annotated radiographs, and their error is unknown. Repeated-CV standard errors understate uncertainty because the folds overlap. **Not a diagnostic tool:** the results suit education and methodological research only.

## 11. Future work
External validation on another centre's data. Add demographics and symptoms. Calibrate probabilities and tune class-specific thresholds (DH sensitivity can be raised at the cost of specificity). Use cost-sensitive evaluation. Measure the parameters automatically from radiographs.

## 12. Reproduce
**Notebook:** `jupyter notebook project1.ipynb`. Set `DATA_DIR` in the Configuration cell, then use *Kernel → Restart & Run All* (≈7 min). The notebook runs the same code as the script; it was executed here and reproduced the script's metrics exactly.

**Script:**
```bash
pip install -r requirements.txt
# Option A (Kaggle): attach "uciml/biomechanical-features-of-orthopedic-patients", then
python project1.py                    # finds /kaggle/input/**/column_3C_weka.csv
# Option B (local): download https://archive.ics.uci.edu/static/public/212/vertebral+column.zip,
# unzip into ./data, then
python project1.py --data-dir data    # accepts column_3C_weka.csv, column_3C.dat or .arff
```
Runtime is about 7 minutes on 2 CPU cores. Outputs go to `results/` (`/kaggle/working/results` on Kaggle). `--quick` runs a 2-minute smoke test.

**What was tested:** the full script ran end-to-end here (Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54). Kaggle blocks direct downloads from this environment, so the run used the original UCI Weka ARFF written out in the Kaggle CSV format. The Kaggle file is a conversion of that same ARFF. The loader normalises column names and labels, and both the CSV and `.dat` layouts were tested. Note that the UCI `.dat` file rounds values to 2 decimals, so numbers from it can differ very slightly.
