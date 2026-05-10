# Heart Disease Statlog – Data Analysis Project

A full data analysis pipeline applied to the **Heart Disease Statlog** dataset from the UCI Machine Learning Repository. The project covers data collection, preprocessing, exploratory data analysis, inferential statistics, and machine learning modeling — all deployed as an interactive Streamlit dashboard.

**Dataset:** [Heart Disease Statlog – Kaggle](https://www.kaggle.com/datasets/ritwikb3/heart-disease-statlog)  
**270 patients · 14 clinical features · Binary target (heart disease yes/no)**

---

## Project Structure

```
├── app.py                                      # Streamlit dashboard
├── Heart_disease_statlog.csv                   # Dataset
├── lab1_part1_data_exploration.ipynb           # Reading, filtering, sorting, plotting
├── lab1_part2_descriptive_statistics.ipynb     # Descriptive statistics
├── inferential_statistics_heart_disease.ipynb  # Probability, hypothesis testing
├── lab5_linear_regression.ipynb                # Linear & logistic regression
└── README.md
```

---

## Dataset Description

| Column | Type | Description |
|---|---|---|
| age | Numeric | Patient age in years |
| sex | Nominal | 0 = Female, 1 = Male |
| cp | Nominal | Chest pain type (0–3) |
| trestbps | Numeric | Resting blood pressure (mmHg) |
| chol | Numeric | Serum cholesterol (mg/dl) |
| fbs | Nominal | Fasting blood sugar > 120 mg/dl (0/1) |
| restecg | Nominal | Resting ECG result (0–2) |
| thalach | Numeric | Maximum heart rate achieved |
| exang | Nominal | Exercise-induced angina (0/1) |
| oldpeak | Numeric | ST depression induced by exercise |
| slope | Nominal | Slope of peak exercise ST segment |
| ca | Nominal | Number of major vessels coloured (0–3) |
| thal | Nominal | Thalassemia type |
| target | Nominal | 0 = No disease, 1 = Heart disease |

---

## Step 1 – Data Collection

The dataset was obtained directly from Kaggle's Heart Disease Statlog page. It originates from the UCI Machine Learning Repository and contains clinical measurements from 270 patients tested at the Cleveland Clinic. No scraping was required since the data is available as a structured CSV. The file contains no missing values and requires minimal preprocessing before analysis.

---

## Step 2 – Preprocessing (`lab1_part1_data_exploration.ipynb`)

The dataset arrived in a clean state, so preprocessing focused on understanding the structure rather than fixing errors:

- **Missing values:** Zero missing values across all 14 columns
- **Duplicates:** No duplicate rows found
- **Data types:** All columns stored as `int64`. Several are semantically categorical (sex, cp, fbs, restecg, exang, slope, ca, thal, target) and treated accordingly during analysis
- **Outliers:** Detected using the IQR rule. Cholesterol has the most outliers (several patients above 400 mg/dl), and oldpeak has a few extreme values. No outliers were removed because they represent real clinical observations
- **Scaling:** StandardScaler applied to continuous numeric features before regression modeling to ensure coefficients are comparable

**Conclusion:** The dataset is production-quality and required no cleaning. The main preprocessing step was correctly identifying which columns are continuous vs categorical.

---

## Step 3 – Exploratory Data Analysis (`lab1_part2_descriptive_statistics.ipynb`)

### Descriptive Statistics

| Feature | Mean | Std | Min | Max |
|---|---|---|---|---|
| age | 54.4 | 9.1 | 29 | 77 |
| chol | 249.7 | 51.8 | 126 | 564 |
| thalach | 149.7 | 22.6 | 71 | 202 |
| trestbps | 131.3 | 17.9 | 94 | 200 |
| oldpeak | 1.05 | 1.15 | 0 | 6.2 |

**Distribution shapes:**
- `age` is roughly symmetric (skew ≈ -0.2)
- `chol` has mild right skew (skew ≈ 1.1) due to high-outlier patients
- `oldpeak` is strongly right-skewed (skew ≈ 1.3) — most patients have low ST depression but a few have very high values

**Group comparisons (HD vs No HD):**
- Max heart rate (`thalach`): 158 bpm vs 139 bpm — strongest group difference
- ST depression (`oldpeak`): 0.6 vs 1.6 — nearly 3× higher in HD patients
- Age: 51 vs 57 — HD patients are on average 6 years older
- Cholesterol: almost no meaningful difference between groups

**Correlation highlights:**
- Strongest features correlated with `target`: `cp` (r=0.43), `thalach` (r=-0.42), `exang` (r=0.44), `oldpeak` (r=0.43), `ca` (r=0.47), `thal` (r=0.52)
- Cholesterol has almost no correlation with target (r≈0.08) despite common assumptions

---

## Step 4 – Inferential Statistics (`inferential_statistics_heart_disease.ipynb`)

| Test | Variables | Result |
|---|---|---|
| Basic Probability | target | 55.6% of patients have HD |
| Conditional Probability | sex, target | P(HD\|Male) = 63%, P(HD\|Female) = 26% |
| Z-Test | chol vs population mean | p > 0.05 — no significant difference |
| T-Test | age of exang=1 group | p < 0.05 — exercise-angina patients are significantly older |
| Chi-Square GoF | cp distribution | p < 0.05 — not uniformly distributed |
| Chi-Square Independence | sex vs target | p < 0.05 — significant association |
| Chi-Square Independence | fbs vs target | p > 0.05 — no significant association |
| Central Limit Theorem | thalach | Demonstrated with n=5,20,50,100 |
| 95% Confidence Interval | chol | CI captures true mean in ~95% of trials |

**Key finding:** Cholesterol does not significantly distinguish HD patients from healthy ones in this dataset — both the z-test and the correlation analysis confirm this. Despite its prominence in public health messaging, cholesterol alone is a weak predictor for this sample.

---

## Step 5 – Linear Regression Modeling (`lab5_linear_regression.ipynb`)

### Model 1 – Simple Linear Regression (Age → thalach)

- **Equation:** thalach = 200.67 − 0.93 × age
- **R² = 0.17** — age alone explains about 17% of the variance in max heart rate
- **RMSE ≈ 21 bpm**
- **Interpretation:** Every additional year of age is associated with a decrease of approximately 1 bpm in maximum heart rate. This is clinically consistent — cardiac output capacity declines with age.

### Model 2 – Multiple Linear Regression (8 features → thalach)

- **R² = 0.40** — adding sex, chest pain type, blood pressure, cholesterol, exercise angina, ST depression, and disease status explains 40% of variance
- **RMSE ≈ 17 bpm**
- **5-Fold CV R² ≈ 0.38** — model generalises well with no overfitting
- **Most impactful features:** `exang` (negative), `target` (negative), `oldpeak` (negative), `cp` (positive)
- **Interpretation:** Patients who experience exercise-induced angina and ST depression tend to have significantly lower max heart rates. The model confirms that heart disease severity suppresses peak cardiovascular performance.
- **Residuals** are centered at ≈ 0, confirming no systematic bias. The remaining ~60% of unexplained variance likely reflects individual physiological factors not captured in this dataset (fitness level, medication, genetics).

### Model 3 – Logistic Regression (All features → target)

- **Accuracy: 83%** on unseen test patients
- **5-Fold CV Accuracy: 82% ± 3%** — stable and not overfitting
- **Precision (HD class): 85%** — when the model predicts HD, it is right 85% of the time
- **Recall (HD class): 86%** — the model catches 86% of actual HD cases
- **Most predictive features (positive):** `cp`, `thal`, `ca`, `oldpeak`, `exang`
- **Most predictive features (negative):** `thalach`, `slope`
- **Interpretation:** The logistic regression model is a strong binary classifier for this dataset. Chest pain type, thalassemia type, number of coloured vessels, and ST depression are the strongest drivers of a positive heart disease prediction. High max heart rate acts as a protective factor.

### Overall Modeling Conclusions

The models confirm and quantify what the EDA suggested: heart disease in this dataset is strongly associated with lower cardiovascular capacity (thalach, slope), greater exercise-induced stress (exang, oldpeak), and structural/vascular factors (ca, thal, cp). Cholesterol and fasting blood sugar, which are often highlighted in public health contexts, show weak predictive power in this specific sample.

---

## Running the Dashboard

```bash
# Clone the repository
git clone <repo-url>
cd <repo-folder>

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn streamlit scipy statsmodels

# Launch the dashboard
streamlit run app.py
```

Place `Heart_disease_statlog.csv` in the same folder before running.

---

## Requirements

- Python 3.8+
- pandas · numpy · matplotlib · seaborn
- scikit-learn · scipy · statsmodels
- streamlit
