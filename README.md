# Explainable and Generalizable Machine Learning for Cardiovascular Disease Prediction

**A comparative study across three publicly available datasets: UCI Heart Disease, Kaggle Cardiovascular Disease and the Framingham Heart Study.**

## Team

| Name | Roll number | Responsibilities |
|---|---|---|
| **Riyan Shahid** (team lead) | 25k-8033 | Project proposal ; explainability analysis (SHAP, LIME, Logistic Regression coefficients, feature importance, cross-dataset comparison of risk factors); medical research validation of the findings; model comparison charts and ROC curves; reproducibility check; `requirements.txt`; README report |
| **Umar Hussain** | 26k-8043 | Data cleaning and preprocessing of all three datasets; exploratory data analysis (EDA); feature engineering (BMI, pulse pressure); shared pipeline and evaluation code (`utils.py`); model training and comparison; hyperparameter tuning; cross-hospital generalization test (`uci.ipynb`, `kaggle.ipynb`, `framingham.ipynb`) |
| **Bilal Asif** | 26k-8001 | Dataset research (finding and evaluating the three public datasets); literature review; research gap analysis; project presentation |

---

## Table of contents

1. [Introduction](#1-introduction)
2. [Objectives and research questions](#2-objectives-and-research-questions)
3. [Datasets](#3-datasets)
4. [Methodology](#4-methodology)
5. [Results: model comparison](#5-results-model-comparison)
6. [Results: generalization to other hospitals](#6-results-generalization-to-other-hospitals)
7. [Results: explainability](#7-results-explainability)
8. [Answers to the research questions](#8-answers-to-the-research-questions)
9. [Changes from the proposal and limitations](#9-changes-from-the-proposal-and-limitations)
10. [Repository structure and how to run](#10-repository-structure-and-how-to-run)
11. [References](#11-references)

---

## 1. Introduction

Cardiovascular diseases (CVDs) are the leading cause of death globally, taking an estimated **17.9 million lives each year**, and over three quarters of these deaths occur in low- and middle-income countries [1]. Many of these deaths could be prevented if high-risk patients were identified early.

Machine learning is widely used for heart disease prediction, and ensemble models dominate published studies on structured clinical data [13]. Two weaknesses limit how useful those results are in practice:

- **Lack of generalization:** most studies train and test on a single small dataset. A model that works on patients from one hospital may perform worse on patients from another.
- **Lack of explainability:** the best-performing models are often "black boxes". A doctor cannot act on a prediction without knowing which risk factors produced it.

This project addresses both: it compares six models across three public datasets, tests how well models trained on one hospital perform on three other hospitals, and uses SHAP and LIME to explain which risk factors drive the predictions.

### Research gap

| Gap in existing studies | Evidence | How this project addresses it |
|---|---|---|
| **Results come from a single dataset**, often a small benchmark, so reported accuracy may not hold for other patients | A 2025 systematic review found that ensemble models dominate heart disease prediction on structured data and achieve high benchmark accuracy, but that significant challenges remain for clinical translation [13] | Models are compared on **three datasets**, and generalization is measured directly by training on one hospital and testing on three others |
| **Weak validation** inflates reported performance | A systematic review of clinical prediction studies found potential bias in the validation procedures of 68% of studies [12] | All preprocessing is inside a pipeline fitted on training data only, with 5-fold CV, a hold-out test set and an external (other-hospital) test |
| **Complex models are assumed to be better** | The same review found no evidence that machine learning outperforms logistic regression when comparisons are at low risk of bias [12] | Logistic Regression is compared with ensembles under identical conditions (research question 5) |
| **Predictions are not explained**, or explained with one method only | Black-box ensembles are hard for clinicians to trust or act on | Four importance methods (SHAP, XGBoost, Random Forest, Logistic Regression) plus LIME are compared, and the top risk factors are compared **across datasets** |
| **Calibration is rarely evaluated** | Calibration was not addressed in 79% of the reviewed studies [12] | Not addressed in this project either; listed as a limitation (section 9) |

## 2. Objectives and research questions

**Objectives**

1. Collect, clean and prepare three public cardiovascular datasets.
2. Train and compare several classification models on each dataset with consistent evaluation metrics.
3. Measure generalization by training on one hospital and testing on different hospitals.
4. Identify the most influential risk factors, globally and for individual patients.
5. Check whether the important risk factors are consistent across datasets and agree with medical knowledge.
6. Present the results visually.

**Research questions**

1. Which machine learning model gives the best predictive performance on each dataset?
2. How much does performance drop when a model trained on one hospital's patients is tested on another hospital's patients?
3. Which features contribute most to predictions?
4. Are the most important features consistent across datasets and populations?
5. Can a simpler, interpretable model perform close to a complex one?

## 3. Datasets

| Dataset | Source | Records used | Features | Target | Positive rate |
|---|---|---|---|---|---|
| **UCI Heart Disease** | UCI Machine Learning Repository [2, 3] | 920 from 4 hospitals (Cleveland 303, Hungarian 294, Switzerland 123, Long Beach VA 200) | 10 clinical features after cleaning | Presence of heart disease (0 vs 1–4) | 46% in Cleveland |
| **Cardiovascular Disease** | Kaggle [4] | 68,566 of 70,000 after cleaning | 11 (examination and lifestyle) | Presence of cardiovascular disease | 49.5% |
| **Framingham Heart Study** | Kaggle [5] | 4,240 | 16 risk factors | Coronary heart disease within 10 years | 15.2% |

**Data quality issues and how they were handled**

| Dataset | Issue | Handling |
|---|---|---|
| UCI | `ca`, `thal`, `slope` mostly missing outside Cleveland | Dropped |
| UCI | Cholesterol and resting BP recorded as 0 (impossible) | Treated as missing, then imputed |
| UCI | 5-level target (0–4) | Converted to binary (0 = no disease, 1–4 = disease) |
| Kaggle | Age stored in days | Converted to years |
| Kaggle | Impossible blood pressure values (negative, extremely high, diastolic above systolic) | Kept only 70–250 / 40–200 mmHg with systolic > diastolic |
| Kaggle | Height and weight outliers | Kept plausible ranges; derived BMI (12–60) and dropped height and weight |
| Kaggle | Duplicate rows | Removed (1,434 rows removed in total) |
| Framingham | Missing glucose, education, BP medication, etc. | Median / most-frequent imputation inside the pipeline |
| Framingham | Class imbalance (15% positive) | Class weights (see section 9) |

The three datasets record **different features**, so a model trained on one cannot be applied to another. The cross-hospital generalization test is therefore done **within UCI**, whose four hospitals share the same features. The other two datasets are used to compare model performance and risk factors across different populations.

## 4. Methodology

**Preprocessing** (in `utils.py`, shared by all notebooks)
- Median imputation and standardization for numerical features; most-frequent imputation for binary features; most-frequent imputation and one-hot encoding for categorical features.
- All preprocessing is inside a scikit-learn `Pipeline`, fitted on **training data only**, so no information leaks from the test data.

**Exploratory data analysis:** disease rates by age group, sex and cholesterol level; correlation of each feature with the target.

**Feature engineering:** pulse pressure (systolic − diastolic BP) for Kaggle and Framingham; BMI for Kaggle; age groups for exploratory analysis.

**Models**

| Type | Models |
|---|---|
| Interpretable baselines | Logistic Regression, Decision Tree |
| Ensemble methods | Random Forest, XGBoost |
| Other | Support Vector Machine (SVM), K-Nearest Neighbours (KNN) |

Random Forest and XGBoost were also tuned with randomized search and 5-fold stratified cross-validation.

**Evaluation**
- Metrics: accuracy, precision, recall, F1, ROC-AUC and confusion matrices. **Recall** is given special weight, because missing a true patient is the most costly error.
- Internal validation: stratified 5-fold cross-validation and an 80/20 stratified train-test split.
- Generalization test: train on Cleveland, test on Hungarian, Switzerland and Long Beach. **Generalization gap = internal CV score − external score.**

**Explainability**
- **SHAP** (TreeExplainer on XGBoost) for global importance and individual patient explanations [6].
- **LIME** for a local explanation of a single high-risk patient [7].
- **Logistic Regression coefficients** and **Random Forest / XGBoost built-in importance** for comparison.
- Comparison of the top-ranked risk factors across the three datasets, and validation against established medical evidence.

**Tools:** Python, Jupyter (VS Code), pandas, NumPy, scikit-learn [8], XGBoost [9], SHAP, LIME, Matplotlib, Seaborn.

## 5. Results: model comparison

**5-fold cross-validation results** (from `results/uci_internal_cv.csv`, `results/cardio_cv.csv`, `results/fram_cv.csv`; best value per column in bold)

**UCI Heart Disease (Cleveland)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.782 | 0.783 | 0.734 | 0.756 | **0.883** |
| Decision Tree | 0.756 | 0.727 | **0.747** | 0.736 | 0.756 |
| Random Forest | **0.786** | **0.792** | 0.734 | **0.758** | 0.864 |
| XGBoost | 0.756 | 0.761 | 0.691 | 0.721 | 0.830 |
| SVM | 0.782 | 0.786 | 0.727 | 0.754 | 0.855 |
| KNN | 0.763 | 0.753 | 0.720 | 0.735 | 0.817 |

**Kaggle Cardiovascular Disease**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.728 | 0.754 | 0.667 | 0.708 | 0.791 |
| Decision Tree | 0.730 | **0.763** | 0.660 | 0.707 | 0.791 |
| Random Forest | 0.699 | 0.698 | **0.692** | 0.695 | 0.758 |
| XGBoost | **0.735** | 0.753 | 0.691 | **0.721** | **0.802** |
| KNN | 0.706 | 0.708 | 0.689 | 0.699 | 0.758 |

SVM was evaluated on a 10,000-patient sample because of its training time (hold-out ROC-AUC 0.804; `results/cardio_holdout_all_models.csv`).

**Framingham Heart Study** (models use class weights; accuracy is misleading here because predicting "no disease" for everyone scores about 85%)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.669 | 0.266 | **0.668** | **0.380** | **0.722** |
| Decision Tree | 0.655 | 0.245 | 0.606 | 0.348 | 0.663 |
| Random Forest | 0.826 | 0.374 | 0.210 | 0.268 | 0.693 |
| XGBoost | 0.694 | 0.249 | 0.502 | 0.332 | 0.676 |
| SVM | 0.686 | 0.262 | 0.590 | 0.363 | 0.692 |
| KNN | **0.841** | **0.390** | 0.075 | 0.125 | 0.653 |

Tuning Random Forest and XGBoost changed little: on Kaggle both reached a hold-out ROC-AUC of 0.801; on Framingham they reached 0.679 and 0.666, still below Logistic Regression.

![Model comparison, 5-fold CV](results/model_comparison/model_comparison_cv.png)

**ROC curves on the 20% test set**

![ROC curves](results/model_comparison/roc_curves.png)

**Key findings**
- **Logistic Regression is the best or near-best model on all three datasets** (best ROC-AUC on UCI and Framingham, 0.011 behind XGBoost on Kaggle).
- **Kaggle:** all models plateau around 73% accuracy and 0.80 ROC-AUC. With only basic check-up features, the choice of model matters little.
- **Framingham** is the hardest task (best ROC-AUC 0.72), because it predicts disease 10 years ahead. Random Forest and KNN reach high accuracy only by predicting "no disease" for most patients, which gives very low recall (0.21 and 0.08).
- **UCI** test-set ROC curves look very high (up to 0.96), but the test set has only 61 patients; the 5-fold CV results are the more reliable estimate.

Confusion matrices for Logistic Regression and XGBoost on each dataset are in `results/explainability/*_confusion_matrices.png`.

## 6. Results: generalization to other hospitals

Models were trained on **Cleveland only** and tested on the three other UCI hospitals.

**ROC-AUC: Cleveland (internal 5-fold CV) vs other hospitals** (from `results/uci_internal_cv.csv` and `results/uci_external.csv`)

| Model | Cleveland (CV) | Hungarian | Switzerland | Long Beach |
|---|---|---|---|---|
| Logistic Regression | 0.883 | 0.878 | 0.758 | 0.739 |
| Decision Tree | 0.756 | 0.764 | 0.660 | 0.647 |
| Random Forest | 0.864 | 0.886 | 0.803 | 0.745 |
| XGBoost | 0.830 | 0.856 | 0.753 | 0.715 |
| SVM | 0.855 | 0.859 | 0.830 | 0.739 |
| KNN | 0.817 | 0.848 | 0.811 | 0.732 |

**Average generalization gap in ROC-AUC** (internal − external; positive = performance dropped)

| Test hospital | Average gap |
|---|---|
| Hungarian | −0.014 (no drop) |
| Switzerland | 0.065 |
| Long Beach | 0.115 |

![F1: same hospital vs other hospitals](results/uci_f1_internal_vs_external.png)

**Key findings**
- **Hungarian:** no drop. These patients appear similar enough to Cleveland's for the models to transfer well.
- **Long Beach and Switzerland:** ROC-AUC drops by about 0.07–0.12 on average. This shows that **accuracy reported on a single hospital overstates real-world performance**.
- **F1 is misleading here:** F1 is actually *higher* in Switzerland and Long Beach than in Cleveland, because most of their patients have the disease (about 75% in Long Beach [3], and over 90% in this Switzerland sample), which inflates precision. ROC-AUC does not depend on the disease rate, so it shows the real drop.
- **Switzerland results are less reliable:** with very few patients without disease, its specificity and ROC-AUC are based on a handful of cases.

## 7. Results: explainability

All plots are in `results/explainability/` (produced by `explainability.ipynb`).

**Global SHAP importance: which risk factors matter most overall**

| UCI (Cleveland) | Kaggle | Framingham |
|---|---|---|
| ![UCI SHAP](results/explainability/uci_shap_summary.png) | ![Kaggle SHAP](results/explainability/kaggle_shap_summary.png) | ![Framingham SHAP](results/explainability/fram_shap_summary.png) |

**Top 5 risk factors per dataset (mean |SHAP|)**

| Rank | UCI (Cleveland) | Kaggle | Framingham |
|---|---|---|---|
| 1 | Chest pain type (`cp`) | Systolic BP (`ap_hi`) | Age |
| 2 | Age | Age | Cigarettes per day |
| 3 | Sex | Cholesterol | Male sex |
| 4 | ST depression (`oldpeak`) | BMI | Pulse pressure |
| 5 | Cholesterol | Diastolic BP (`ap_lo`) | Systolic BP |

**Rank of shared risk factors in each dataset** (1 = most important; `results/explainability/shared_risk_factor_ranks.csv`)

| Risk factor | UCI (Cleveland) | Kaggle | Framingham |
|---|---|---|---|
| Age | 2 of 10 | 2 of 11 | 1 of 16 |
| Sex (male) | 3 of 10 | 11 of 11 | 3 of 16 |
| Blood pressure | 8 of 10 | 1 of 11 | 4 of 16 |
| Cholesterol | 5 of 10 | 3 of 11 | 7 of 16 |
| Blood sugar | 10 of 10 | 7 of 11 | 9 of 16 |
| Smoking | not recorded | 9 of 11 | 2 of 16 |
| BMI | not recorded | 4 of 11 | 6 of 16 |

**Explaining individual patients**

SHAP waterfall plots show how each risk factor pushed one patient's prediction up or down; LIME gives a second, independent local explanation. Example for the highest-risk UCI patient in the test sample:

| SHAP (individual patient) | LIME (same patient) |
|---|---|
| ![SHAP patient](results/explainability/uci_shap_patient_high_risk.png) | ![LIME patient](results/explainability/uci_lime_high_risk.png) |

The same plots for a low-risk patient and for the other two datasets are in `results/explainability/`.

**Comparing explanation methods**

SHAP, XGBoost importance, Random Forest importance and Logistic Regression coefficients usually agree on the top risk factors but differ in exact order (`results/explainability/*_feature_importance.csv`):
- **Random Forest's built-in importance ranks BMI first on Kaggle**, while SHAP ranks it 4th. Impurity-based importance is known to favour continuous features with many distinct values [10].
- **Logistic Regression gives large coefficients to rare conditions** (`prevalentStroke`, `BPMeds` in Framingham), but SHAP shows small overall influence: a large effect for a few patients is not the same as high importance across the population.
- In Framingham, `currentSmoker` has zero SHAP importance because `cigsPerDay` already carries the same information.

SHAP gave the most consistent ranking, so it is used for the cross-dataset comparison.

### Medical validation of the findings

To check that the models learned medically sensible patterns rather than artefacts of the data, the most important risk factors were compared with established clinical evidence.

| Finding from the models | Established medical evidence | Agreement |
|---|---|---|
| **Age** is among the top two factors in all three datasets | Age is a core input of the Framingham general cardiovascular risk score [11] | ✅ Agrees |
| **Systolic blood pressure** is the top factor in Kaggle and in the top five in Framingham | Systolic blood pressure and treatment for hypertension are inputs of the Framingham risk score [11] | ✅ Agrees |
| **Cholesterol** ranks in the upper half in all three datasets | Total and HDL cholesterol are inputs of the Framingham risk score [11] | ✅ Agrees |
| **Cigarettes per day** is the second factor in Framingham | Smoking is an input of the Framingham risk score [11]; tobacco use is one of the main behavioural risk factors for CVD [1] | ✅ Agrees |
| **Chest pain type, age and sex** are the top three factors in UCI | The classic pre-test probability of coronary artery disease is estimated from age, sex and chest-pain (symptom) classification [14]; the original UCI study built its diagnostic algorithm on clinical and exercise-test variables [3] | ✅ Agrees |
| **Male sex** is in the top three in UCI and Framingham | The Framingham risk score uses separate equations for men and women because risk differs by sex [11] | ✅ Agrees |
| **Blood sugar / diabetes** ranks low in all three datasets | Diabetes is an input of the Framingham risk score [11] | ⚠️ Partly disagrees |
| **Lifestyle factors** (smoking, alcohol, physical activity) rank low in Kaggle | Tobacco, physical inactivity and harmful alcohol use are recognised behavioural risk factors [1] | ⚠️ Partly disagrees |

**Why some factors rank lower than expected.** Low SHAP importance does not mean a factor is not a medical risk factor. It means the factor adds little *extra* information in these data, beyond what other features already provide:
- **Blood sugar** is recorded coarsely: a yes/no flag (fasting blood sugar > 120 mg/dl) in UCI and three levels in Kaggle. In Framingham, few patients have diabetes, and glucose overlaps with other measurements.
- **Kaggle lifestyle factors** are self-reported yes/no answers, which are noisy.

**Conclusion.** The models' main risk factors agree with established clinical knowledge, which supports trusting the explanations. The disagreements are explained by how the data were recorded, not by new medical findings. SHAP shows which features the model *uses*; it does not prove that a factor *causes* heart disease.

## 8. Answers to the research questions

**RQ1: Which model performs best on each dataset?**
By 5-fold CV ROC-AUC: **Logistic Regression** on UCI (0.883) and Framingham (0.722), **XGBoost** on Kaggle (0.802). Differences between the top models are small (within about 0.02–0.03).

**RQ2: How much does performance drop on another hospital's patients?**
It depends on the hospital: almost **no drop for Hungarian**, but an average ROC-AUC drop of **0.065 for Switzerland** and **0.115 for Long Beach**. Single-hospital accuracy overstates real-world performance.

**RQ3: Which features contribute most?**
UCI: chest pain type, age, sex, ST depression. Kaggle: systolic blood pressure (by a wide margin), age, cholesterol. Framingham: age, cigarettes per day, male sex, blood pressure.

**RQ4: Are the important features consistent across datasets?**
**Partly.** Age is in the top two in all three datasets, and cholesterol ranks in the upper half everywhere. Blood pressure is the top factor in Kaggle and 4th in Framingham but only 8th in UCI, where chest pain and exercise-test features carry more information. Sex matters in UCI and Framingham but not in Kaggle, and blood sugar ranks low everywhere. The differences come mainly from what each dataset records and who its patients are (referred cardiac patients, general check-ups, or a 10-year community cohort). The top factors agree with established clinical risk factors (see *Medical validation* in section 7).

**RQ5: Can a simpler, interpretable model perform close to a complex one?**
**Yes.** Logistic Regression is the best model on two datasets and within 0.011 ROC-AUC of XGBoost on the third, while being fully interpretable through its coefficients. This agrees with a systematic review that found no performance benefit of machine learning over logistic regression for clinical prediction models [12].

## 9. Changes from the proposal and limitations

**Changes from the proposal**
- **Class imbalance (Framingham):** class weights were used instead of SMOTE. Both were options in the proposal; class weights are simpler and cannot leak synthetic data into the test set.
- **SVM on Kaggle:** trained on a 10,000-patient sample, and left out of the Kaggle 5-fold CV and ROC curves, because SVM training time grows rapidly with the number of patients.
- **UCI features:** `ca`, `thal` and `slope` were dropped because they are mostly missing outside Cleveland.
- **Tuning:** randomized search was applied to Random Forest and XGBoost, the models with the most hyperparameters.
- **Dashboard:** the optional Tableau / Power BI dashboard was not built; results are presented with charts in this README.

**Limitations**
- UCI is small (303 patients in Cleveland), so results vary between splits.
- The Switzerland sample has very few patients without disease, so its scores are unreliable.
- Kaggle lifestyle features are self-reported and noisy.
- On Framingham, precision is low (about 0.25–0.39): many patients flagged as high risk do not develop CHD within 10 years.
- Calibration (whether predicted probabilities match real risk) was not evaluated.
- The generalization test is only possible within UCI, because the three datasets have different features.

**Reproducibility check:** all three dataset notebooks were re-run with Python 3.14 and scikit-learn 1.9. Logistic Regression, Decision Tree, Random Forest, XGBoost and KNN reproduced the saved results exactly; SVM differed by at most 0.02 because of library version changes.

## 10. Repository structure and how to run

```
HeartDiseaseDetection/
├── README.md                  # this report
├── requirements.txt           # library versions
├── utils.py                   # shared preprocessing, models and evaluation functions
├── uci.ipynb                  # UCI: cleaning, EDA, model comparison, cross-hospital test
├── kaggle.ipynb               # Kaggle: cleaning, EDA, model comparison, tuning
├── framingham.ipynb           # Framingham: cleaning, EDA, imbalance handling, model comparison
├── explainability.ipynb       # SHAP, LIME, coefficients, importance, cross-dataset comparison
├── model_comparison.ipynb     # CV bar charts and ROC curves
├── data/                      # original datasets (+ cleaned copies)
└── results/                   # all result tables and charts
    ├── explainability/
    └── model_comparison/
```

**How to run** (tested with Python 3.14.8 on Windows)

```bash
git clone https://github.com/k258033/HeartDiseaseDetection.git
cd HeartDiseaseDetection
python -m venv venv
venv\Scripts\activate          # on macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Then open the notebooks in Jupyter or VS Code and run them in this order:
1. `uci.ipynb`, `kaggle.ipynb`, `framingham.ipynb` (each saves its results to `results/`)
2. `explainability.ipynb`
3. `model_comparison.ipynb`

## 11. References

1. World Health Organization. *Cardiovascular diseases (CVDs)*, fact sheet. https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)
2. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/45/heart+disease
3. Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Schmid, J.-J., Sandhu, S., Guppy, K. H., Lee, S., & Froelicher, V. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *The American Journal of Cardiology*, 64(5), 304–310. https://doi.org/10.1016/0002-9149(89)90524-9
4. Ulianova, S. *Cardiovascular Disease dataset* [Dataset]. Kaggle. https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
5. *Framingham Heart Study dataset* [Dataset]. Kaggle. https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset
6. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 4765–4774. https://arxiv.org/abs/1705.07874
7. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144. https://doi.org/10.1145/2939672.2939778
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
9. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. https://doi.org/10.1145/2939672.2939785
10. Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). Bias in random forest variable importance measures: Illustrations, sources and a solution. *BMC Bioinformatics*, 8, 25. https://doi.org/10.1186/1471-2105-8-25
11. D'Agostino, R. B., Vasan, R. S., Pencina, M. J., Wolf, P. A., Cobain, M., Massaro, J. M., & Kannel, W. B. (2008). General cardiovascular risk profile for use in primary care: The Framingham Heart Study. *Circulation*, 117(6), 743–753. https://doi.org/10.1161/CIRCULATIONAHA.107.699579
12. Christodoulou, E., Ma, J., Collins, G. S., Steyerberg, E. W., Verbakel, J. Y., & Van Calster, B. (2019). A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models. *Journal of Clinical Epidemiology*, 110, 12–22. https://doi.org/10.1016/j.jclinepi.2019.02.004
13. Banerjee, T., & Paçal, İ. (2025). A systematic review of machine learning in heart disease prediction. *Turkish Journal of Biology*, 49(5), 600–634. https://doi.org/10.55730/1300-0152.2766
14. Diamond, G. A., Forrester, J. S., Hirsch, M., Staniloff, H. M., Vas, R., Berman, D. S., & Swan, H. J. C. (1980). Application of conditional probability analysis to the clinical diagnosis of coronary artery disease. *Journal of Clinical Investigation*. https://www.jci.org/articles/view/109776