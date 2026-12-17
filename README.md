# Diabetes Risk Profiling with K-Means and Random Forest

An end-to-end data mining project on the CDC's 2015 **Behavioral Risk Factor Surveillance System (BRFSS)** survey (253,680 respondents, 21 health indicators). The goal is to find hidden risk groups in the population and to predict diabetes status (**Healthy / Pre-diabetic / Diabetic**) despite heavy class imbalance.

The pipeline combines:
- a **Star Schema** data model (1 fact table + 3 dimension tables)
- **K-Means clustering** for unsupervised risk profiling
- **Random Forest** classification with **Random Undersampling**
- **decision threshold analysis** for the diabetic class

---

## Key Results

| Model (Class 2.0 – Diabetic) | Precision | Recall | F1 |
|---|---|---|---|
| Random Forest – raw training data | 0.60 | **0.10** | 0.18 |
| Random Forest – Random Undersampling | 0.33 | **0.64** | **0.44** |

- The raw model reaches 85% accuracy but misses 90% of diabetic patients, because healthy samples make up 84% of the data.
- With undersampling on the training set, diabetic recall rises from **0.10 to 0.64** and F1 from **0.18 to 0.44**, on the same untouched, real-world-distribution test set.
- Stratified 5-fold cross-validation gives stable results across folds (Class 2.0 F1 ≈ 0.44–0.45).
- K-Means (K=3) finds a clear **high-risk cluster** where 31.5% of people are diabetic, compared with 6.3% in the low-risk cluster. Diagnosis labels were not used to form the clusters.

---

## Dataset

[Diabetes Health Indicators Dataset (Kaggle)](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) is a cleaned version of the CDC BRFSS 2015 survey.

File used: `diabetes_012_health_indicators_BRFSS2015.csv`

| Type | Attributes |
|---|---|
| Binary (14) | HighBP, HighChol, CholCheck, Smoker, Stroke, HeartDiseaseorAttack, PhysActivity, Fruits, Veggies, HvyAlcoholConsump, AnyHealthcare, NoDocbcCost, DiffWalk, Sex |
| Ordinal (4) | GenHlth (1–5), Age (13 brackets), Education (1–6), Income (1–8) |
| Numeric (3) | BMI (continuous), MentHlth & PhysHlth (0–30 days) |
| Target | Diabetes_012: 0 = Healthy (84.2%), 1 = Pre-diabetic (1.8%), 2 = Diabetic (13.9%) |

There are no missing values. The two main challenges are **severe class imbalance** and **extreme BMI outliers** (max 98).

---

## Methodology

### 1. Preprocessing
- **Outliers:** BMI was capped with the IQR rule (upper limit 41.5). Capping was used instead of deletion so that all 253,680 records stay in the data.
- **Scaling:** Min-Max normalization was applied to numeric and ordinal attributes so that no single feature dominates Euclidean distances in K-Means. Binary attributes and the target were not scaled.
- **Keys:** a synthetic `Patient_ID` links the fact table and the dimension tables.

<img src="images/bmi_capping.png" width="600">

### 2. Star Schema
- **Fact table:** Patient_ID, GenHlth, MentHlth, PhysHlth, Diabetes_012, Cluster_ID
- **Dim_Demographics:** Sex, Age, Education, Income, AnyHealthcare, NoDocbcCost
- **Dim_Nutrition_Lifestyle:** Fruits, Veggies, HvyAlcoholConsump, Smoker
- **Dim_Clinical_Metrics:** BMI, HighBP, HighChol, Stroke, DiffWalk, HeartDiseaseorAttack, PhysActivity, CholCheck

<img src="images/star_schema.png" width="600">

### 3. Unsupervised Risk Profiling (K-Means)
K was chosen with the Elbow method and Silhouette scores over K = 2–9. **K = 3** was selected because it balances lower inertia with clinical interpretability. The target column was excluded from clustering.

<img src="images/elbow_method.png" width="450">

| Cluster | Profile | Mean BMI | HighBP | HighChol | Diabetic share |
|---|---|---|---|---|---|
| 0 | High risk | 30.3 | 82% | 73% | 31.5% |
| 1 | Low risk | 26.8 | 24% | 28% | 6.3% |
| 2 | Moderate risk | 28.1 | 37% | 37% | 10.8% |

<img src="images/cluster_heatmap.png" width="600">

### 4. Classification (Random Forest)
- 80/20 stratified train–test split.
- Two models with the same hyperparameters (`n_estimators=100, max_depth=12, min_samples_leaf=50`): one trained on raw data and one trained on randomly undersampled data.
- Both models are evaluated on the **same untouched test set**.
- Cluster IDs are added as one-hot features.

<img src="images/results_table.png" width="750">

The top predictors are **GenHlth, HighBP, BMI, high-risk cluster membership, Age and HighChol**.

<img src="images/feature_importance.png" width="600">

### 5. Decision Threshold Analysis
Probability thresholds between 0.30 and 0.50 were scanned for the diabetic class on the undersampled model. As the threshold increases, precision rises (0.46 → 0.65) but recall drops sharply (0.45 → 0.09). The best F1 (≈ 0.45) is at the lowest threshold.

<img src="images/threshold_tuning.png" width="600">

> **Note:** In the current implementation, the threshold only re-labels samples that were *already* predicted as diabetic. It cannot add new diabetic predictions, so it can only trade recall for precision. A full threshold scan (applying `P(diabetic) ≥ t` to all samples) is a planned improvement.

---

## Limitations & Future Work
- **Mixed data types:** Euclidean K-Means treats binary flags like continuous values. **K-Prototypes** would handle mixed data better.
- **Pre-diabetic class:** this class is only 1.8% of the data and overlaps with both neighbouring classes (F1 = 0.05). Methods such as **SMOTE-ENN** or other synthetic resampling could help.
- **Models:** gradient boosting (**XGBoost / LightGBM**) and **cost-sensitive learning** that penalizes missed diagnoses more heavily.

---

## How to Run

```bash
git clone https://github.com/berkayaryindogan/diabetes-risk-profiling.git
cd diabetes-risk-profiling
pip install -r requirements.txt
```

1. Download `diabetes_012_health_indicators_BRFSS2015.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset).
2. Put it in the project root, next to the notebook.
3. Open `diabetes_risk_profiling.ipynb` and run all cells.

## Repository Structure

```
diabetes-risk-profiling/
├── diabetes_risk_profiling.ipynb   # full analysis
├── images/                         # figures used in this README
├── requirements.txt
├── .gitignore
└── README.md
```

## Tech Stack
Python · pandas · NumPy · scikit-learn · imbalanced-learn · Matplotlib · Seaborn

## References
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Centers for Disease Control and Prevention (2015). *Behavioral Risk Factor Surveillance System Survey Data.*
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proc. 5th Berkeley Symposium*, 1, 281–297.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
