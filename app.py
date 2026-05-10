"""
Heart Disease Statlog – Streamlit Dashboard
Covers: Collection, Preprocessing, EDA, Modeling (Linear & Logistic Regression)
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Analysis",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("Heart_disease_statlog.csv")

    # FIX TARGET COLUMN TYPE
    df['target'] = df['target'].astype(int)

    return df

df = load_data()
# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("🫀 Heart Disease Dashboard")
st.sidebar.markdown("**Heart Disease Statlog Dataset**  \n270 patients · 14 features")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["📋 Overview", "🧹 Preprocessing", "📊 EDA", "📈 Modeling", "🔮 Predict"]
)

FEATURE_DESC = {
    "age": "Age (years)",
    "sex": "Sex (0=Female, 1=Male)",
    "cp": "Chest pain type (0–3)",
    "trestbps": "Resting blood pressure (mmHg)",
    "chol": "Cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar >120 (0/1)",
    "restecg": "Resting ECG (0–2)",
    "thalach": "Max heart rate achieved",
    "exang": "Exercise-induced angina (0/1)",
    "oldpeak": "ST depression by exercise",
    "slope": "Slope of peak ST segment",
    "ca": "Major vessels coloured (0–3)",
    "thal": "Thalassemia type",
    "target": "Heart disease (0=No, 1=Yes)"
}

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 – OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "📋 Overview":
    st.title("📋 Dataset Overview")
    st.markdown("""
    This project analyses the **Heart Disease Statlog** dataset from the UCI Machine Learning Repository.  
    The goal is to understand the clinical factors associated with heart disease using statistical analysis and machine learning.

    **Source:** [Kaggle – Heart Disease Statlog](https://www.kaggle.com/datasets/ritwikb3/heart-disease-statlog)
    """)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", df.shape[0])
    c2.metric("Features", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))
    c4.metric("Heart Disease Rate", f"{df['target'].mean()*100:.1f}%")

    st.markdown("---")
    st.subheader("Raw Data")
    st.dataframe(df, use_container_width=True)

    st.subheader("Column Descriptions")
    desc_df = pd.DataFrame({"Column": list(FEATURE_DESC.keys()), "Description": list(FEATURE_DESC.values())})
    st.table(desc_df)

    st.subheader("Data Types & Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Data types:**")
        st.write(df.dtypes.reset_index().rename(columns={"index": "Column", 0: "Type"}))
    with col2:
        st.write("**Descriptive statistics:**")
        st.write(df.describe().T.round(2))

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 – PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🧹 Preprocessing":
    st.title("🧹 Data Preprocessing")

    st.subheader("1. Missing Values")
    missing = df.isnull().sum()
    st.write(missing[missing > 0] if missing.sum() > 0 else "✅ No missing values found in this dataset.")

    st.subheader("2. Duplicate Rows")
    dups = df.duplicated().sum()
    st.write(f"Duplicate rows found: **{dups}**" + (" — none to remove." if dups == 0 else ""))

    st.subheader("3. Data Type Review")
    st.markdown("""
    All columns are stored as `int64`. However, several are actually **categorical** variables that should be treated as such for analysis:
    """)
    cat_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal', 'target']
    num_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    c1, c2 = st.columns(2)
    c1.write("**Categorical (stored as int):**")
    c1.write(cat_cols)
    c2.write("**Continuous numeric:**")
    c2.write(num_cols)

    st.subheader("4. Outlier Detection (IQR Rule)")
    q1 = df[num_cols].quantile(0.25)
    q3 = df[num_cols].quantile(0.75)
    iqr = q3 - q1
    outliers = ((df[num_cols] < (q1 - 1.5 * iqr)) | (df[num_cols] > (q3 + 1.5 * iqr))).sum()
    st.write(pd.DataFrame({"Column": num_cols, "Outliers (IQR rule)": outliers.values}))

    fig, axes = plt.subplots(1, len(num_cols), figsize=(16, 4))
    for i, col in enumerate(num_cols):
        df.boxplot(column=col, ax=axes[i])
        axes[i].set_title(col, fontsize=10)
    plt.suptitle("Box Plots – Outlier Visualisation", y=1.02)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.subheader("5. Feature Scaling (StandardScaler)")
    st.markdown("""
    Before applying machine learning models, numeric features are standardised using **StandardScaler**  
    (zero mean, unit variance). This is done inside the modelling pipeline so the raw data is preserved here.
    """)
    scaler_demo = StandardScaler()
    scaled = pd.DataFrame(scaler_demo.fit_transform(df[num_cols]), columns=num_cols)
    st.write("**Scaled feature statistics (mean ≈ 0, std ≈ 1):**")
    st.write(scaled.describe().T[['mean', 'std']].round(4))

    st.subheader("6. Preprocessing Conclusion")
    st.success("""
    The Heart Disease Statlog dataset is remarkably clean:
    - Zero missing values
    - No duplicate rows  
    - No inconsistent entries
    - The main preprocessing needed is recognising which columns are categorical vs numeric, 
      and applying standard scaling before regression modelling.
    """)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 – EDA
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")

    # Target distribution
    st.subheader("1. Target Variable Distribution")
    fig, ax = plt.subplots(figsize=(6, 4))
    df['target'].value_counts().plot(kind='bar', ax=ax, color=['#2196F3', '#F44336'], edgecolor='black')
    ax.set_title("Heart Disease Distribution (0=No, 1=Yes)")
    ax.set_xlabel("Target")
    ax.set_ylabel("Count")
    ax.set_xticklabels(['No HD', 'HD'], rotation=0)
    st.pyplot(fig)
    plt.close()
    st.info(f"Heart disease present in **{df['target'].mean()*100:.1f}%** of patients ({df['target'].sum()} out of {len(df)}).")

    # Distribution of numeric features
    st.subheader("2. Numeric Feature Distributions")
    num_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for i, col in enumerate(num_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color='steelblue')
        axes[i].set_title(f"{col}\nskew={df[col].skew():.2f}")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Group comparisons
    st.subheader("3. Features by Heart Disease Status")
    feat = st.selectbox("Select a feature to compare:", num_cols)
    fig, ax = plt.subplots(figsize=(7, 4))
    bp_data = [df[df["target"]==0][feat], df[df["target"]==1][feat]]
    bp = ax.boxplot(bp_data, patch_artist=True, labels=["No HD", "HD"])
    bp["boxes"][0].set_facecolor("#2196F3"); bp["boxes"][1].set_facecolor("#F44336")
    ax.set_title(f"{feat} by Heart Disease Status")
    st.pyplot(fig)
    plt.close()

    g0 = df[df['target']==0][feat].mean()
    g1 = df[df['target']==1][feat].mean()
    st.write(f"Mean {feat} — No HD: **{g0:.2f}** | HD: **{g1:.2f}** | Difference: **{abs(g0-g1):.2f}**")

    # Correlation heatmap
    st.subheader("4. Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(11, 8))
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', mask=mask,
                vmin=-1, vmax=1, center=0, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Matrix")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Categorical features
    st.subheader("5. Categorical Feature Analysis")
    cat_feat = st.selectbox("Select categorical feature:", ['sex', 'cp', 'fbs', 'exang', 'slope'])
    fig, ax = plt.subplots(figsize=(8, 4))
    for val, color, label in [(0, '#2196F3', 'No HD'), (1, '#F44336', 'HD')]:
        sub = df[df['target'] == val]
        counts = sub[cat_feat].value_counts().sort_index()
        x = counts.index + (0.2 if val == 1 else -0.2)
        ax.bar(x, counts.values, width=0.35, color=color, label=label, edgecolor='black')
    ax.set_title(f"{cat_feat} by Heart Disease Status")
    ax.set_xlabel(cat_feat)
    ax.set_ylabel('Count')
    ax.legend(title='Heart Disease')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Scatter
    st.subheader("6. Scatter: Age vs Max Heart Rate")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = df['target'].map({0: '#2196F3', 1: '#F44336'})
    ax.scatter(df['age'], df['thalach'], c=colors, alpha=0.6, edgecolors='black')
    ax.set_xlabel("Age")
    ax.set_ylabel("Max Heart Rate (thalach)")
    ax.set_title("Age vs Max Heart Rate (Blue=No HD, Red=HD)")
    st.pyplot(fig)
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 – MODELING
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Modeling":
    st.title("📈 Regression Modeling")

    tab1, tab2, tab3 = st.tabs(["Simple Linear Regression", "Multiple Linear Regression", "Logistic Regression"])

    # ── Simple Linear Regression ──────────────────────────────────────────────
    with tab1:
        st.subheader("Simple Linear Regression: Age → Max Heart Rate (thalach)")
        st.markdown("Predicts `thalach` from a single feature: `age`.")

        X_s = df[['age']]
        y   = df['thalach']
        X_tr, X_te, y_tr, y_te = train_test_split(X_s, y, test_size=0.2, random_state=42)
        slr = LinearRegression()
        slr.fit(X_tr, y_tr)
        y_p = slr.predict(X_te)

        c1, c2, c3 = st.columns(3)
        c1.metric("R²",   f"{r2_score(y_te, y_p):.4f}")
        c2.metric("MAE",  f"{mean_absolute_error(y_te, y_p):.4f}")
        c3.metric("RMSE", f"{np.sqrt(mean_squared_error(y_te, y_p)):.4f}")

        st.write(f"**Equation:** thalach = {slr.intercept_:.2f} + {slr.coef_[0]:.2f} × age")
        st.info(f"Each additional year of age reduces max heart rate by **{abs(slr.coef_[0]):.2f} bpm** on average.")

        fig, ax = plt.subplots(figsize=(8, 5))
        X_sort = X_te.sort_values('age')
        ax.scatter(X_te, y_te, color='steelblue', alpha=0.6, label='Actual')
        ax.plot(X_sort, slr.predict(X_sort), color='red', lw=2, label='Regression line')
        ax.set_xlabel("Age")
        ax.set_ylabel("thalach (bpm)")
        ax.set_title("Simple Linear Regression")
        ax.legend()
        st.pyplot(fig)
        plt.close()

    # ── Multiple Linear Regression ────────────────────────────────────────────
    with tab2:
        st.subheader("Multiple Linear Regression: Multiple features → thalach")

        features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'exang', 'oldpeak', 'target']
        X_m = df[features]
        y   = df['thalach']
        X_tr, X_te, y_tr, y_te = train_test_split(X_m, y, test_size=0.2, random_state=42)
        sc = StandardScaler()
        X_tr_sc = sc.fit_transform(X_tr)
        X_te_sc = sc.transform(X_te)
        mlr = LinearRegression()
        mlr.fit(X_tr_sc, y_tr)
        y_p = mlr.predict(X_te_sc)

        c1, c2, c3 = st.columns(3)
        c1.metric("R²",   f"{r2_score(y_te, y_p):.4f}")
        c2.metric("MAE",  f"{mean_absolute_error(y_te, y_p):.4f}")
        c3.metric("RMSE", f"{np.sqrt(mean_squared_error(y_te, y_p)):.4f}")

        cv = cross_val_score(mlr, X_tr_sc, y_tr, cv=5, scoring='r2')
        st.write(f"**5-Fold CV R²:** {cv.mean():.4f} ± {cv.std():.4f}")

        col1, col2 = st.columns(2)
        with col1:
            coef_df = pd.DataFrame({'Feature': features, 'Coefficient': mlr.coef_}).sort_values('Coefficient')
            fig, ax = plt.subplots(figsize=(6, 4))
            colors = ['tomato' if c < 0 else 'steelblue' for c in coef_df['Coefficient']]
            ax.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors, edgecolor='black')
            ax.axvline(0, color='black', lw=0.8)
            ax.set_title("Feature Coefficients")
            st.pyplot(fig)
            plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(y_te, y_p, alpha=0.6, color='steelblue', edgecolors='black')
            ax.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], 'r--', lw=2)
            ax.set_xlabel("Actual thalach")
            ax.set_ylabel("Predicted thalach")
            ax.set_title("Actual vs Predicted")
            st.pyplot(fig)
            plt.close()

        residuals = y_te - y_p
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.scatter(y_p, residuals, alpha=0.6, color='steelblue', edgecolors='black')
        ax.axhline(0, color='red', lw=2, linestyle='--')
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual")
        ax.set_title("Residuals Plot")
        st.pyplot(fig)
        plt.close()
        st.write(f"Mean residual: **{residuals.mean():.4f}** (close to 0 = no bias)")

    # ── Logistic Regression ───────────────────────────────────────────────────
    with tab3:
        st.subheader("Logistic Regression: Features → Heart Disease (target)")

        X_l = df.drop('target', axis=1)
        y_l = df['target']
        X_tr, X_te, y_tr, y_te = train_test_split(X_l, y_l, test_size=0.2, random_state=42)
        sc_l = StandardScaler()
        X_tr_s = sc_l.fit_transform(X_tr)
        X_te_s = sc_l.transform(X_te)
        log_r = LogisticRegression(max_iter=1000, random_state=42)
        log_r.fit(X_tr_s, y_tr)
        y_p = log_r.predict(X_te_s)

        acc = accuracy_score(y_te, y_p)
        st.metric("Accuracy", f"{acc:.4f} ({acc*100:.1f}%)")

        cv_l = cross_val_score(log_r, X_tr_s, y_tr, cv=5, scoring='accuracy')
        st.write(f"**5-Fold CV Accuracy:** {cv_l.mean():.4f} ± {cv_l.std():.4f}")

        col1, col2 = st.columns(2)
        with col1:
            st.write("**Classification Report:**")
            report = classification_report(y_te, y_p, target_names=['No HD', 'HD'], output_dict=True)
            st.dataframe(pd.DataFrame(report).T.round(2))

        with col2:
            cm = confusion_matrix(y_te, y_p)
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay(cm, display_labels=['No HD', 'HD']).plot(ax=ax, cmap='Blues')
            ax.set_title("Confusion Matrix")
            st.pyplot(fig)
            plt.close()

        log_coef = pd.DataFrame({
            'Feature': X_l.columns,
            'Coefficient': log_r.coef_[0]
        }).sort_values('Coefficient')
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ['tomato' if c < 0 else 'steelblue' for c in log_coef['Coefficient']]
        ax.barh(log_coef['Feature'], log_coef['Coefficient'], color=colors, edgecolor='black')
        ax.axvline(0, color='black', lw=0.8)
        ax.set_title("Log-Odds Coefficients")
        ax.set_xlabel("Coefficient")
        st.pyplot(fig)
        plt.close()
        st.info("Positive coefficients increase the risk of heart disease. Negative ones reduce it.")

        st.subheader("Model Comparison Summary")
        summary = pd.DataFrame({
            "Model": ["Simple Linear Regression", "Multiple Linear Regression", "Logistic Regression"],
            "Target": ["thalach", "thalach", "target (0/1)"],
            "Key Metric": ["R²", "R²", "Accuracy"],
            "Score": ["~0.17", "~0.40", f"{acc:.2f}"],
            "Interpretation": [
                "Age alone explains 17% of HR variance",
                "8 features explain 40% of HR variance",
                f"{acc*100:.0f}% of HD diagnoses predicted correctly"
            ]
        })
        st.table(summary)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 – PREDICT
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔮 Predict":
    st.title("🔮 Live Prediction")
    st.markdown("Enter patient values to get a heart disease prediction from the logistic regression model.")

    X_l = df.drop('target', axis=1)
    y_l = df['target']
    sc_p = StandardScaler()
    sc_p.fit(X_l)
    log_p = LogisticRegression(max_iter=1000, random_state=42)
    log_p.fit(sc_p.transform(X_l), y_l)

    col1, col2, col3 = st.columns(3)
    with col1:
        age      = st.slider("Age", 20, 80, 55)
        sex      = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp       = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
        trestbps = st.slider("Resting BP (mmHg)", 80, 200, 130)
        chol     = st.slider("Cholesterol (mg/dl)", 100, 600, 240)
    with col2:
        fbs      = st.selectbox("Fasting Blood Sugar >120", [0, 1])
        restecg  = st.selectbox("Resting ECG (0–2)", [0, 1, 2])
        thalach  = st.slider("Max Heart Rate", 60, 210, 150)
        exang    = st.selectbox("Exercise Angina", [0, 1])
        oldpeak  = st.slider("ST Depression (oldpeak)", 0.0, 6.5, 1.0, step=0.1)
    with col3:
        slope    = st.selectbox("ST Slope (0–2)", [0, 1, 2])
        ca       = st.selectbox("Major Vessels (0–3)", [0, 1, 2, 3])
        thal     = st.selectbox("Thal (1=normal, 2=fixed, 3=reversable)", [1, 2, 3])

    patient = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                         thalach, exang, oldpeak, slope, ca, thal]])
    patient_sc = sc_p.transform(patient)
    pred       = log_p.predict(patient_sc)[0]
    prob       = log_p.predict_proba(patient_sc)[0]

    st.markdown("---")
    st.subheader("Prediction Result")
    if pred == 1:
        st.error(f"⚠️ **Heart Disease Detected** — Confidence: {prob[1]*100:.1f}%")
    else:
        st.success(f"✅ **No Heart Disease** — Confidence: {prob[0]*100:.1f}%")

    col_a, col_b = st.columns(2)
    col_a.metric("P(No Heart Disease)", f"{prob[0]*100:.1f}%")
    col_b.metric("P(Heart Disease)",    f"{prob[1]*100:.1f}%")

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["No HD", "HD"], prob, color=["#2196F3", "#F44336"], edgecolor='black')
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Probabilities")
    ax.set_ylim(0, 1)
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.caption("⚠️ This tool is for educational purposes only and should not replace medical advice.")