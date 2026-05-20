# =========================================================
# 🩺 Breast Cancer Prediction using LightGBM
# Streamlit Web App
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------------

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.stButton>button {
    background-color: #ff4b4b;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    border: none;
}

.stButton>button:hover {
    background-color: #e63946;
    color: white;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# TITLE
# ---------------------------------------------------------

st.title("🩺 Breast Cancer Prediction System")
st.write("### Predict whether the tumor is Benign or Malignant")
st.write("Fill the details below and click on Predict.")

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

df = pd.read_csv("Breast_cancer_data.csv")

# ---------------------------------------------------------
# DATA PREPROCESSING
# ---------------------------------------------------------

# Drop unnecessary columns if available
if 'id' in df.columns:
    df = df.drop('id', axis=1)

# Encode diagnosis column
le = LabelEncoder()
df['diagnosis'] = le.fit_transform(df['diagnosis'])

# Features and Target
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------------
# MODEL TRAINING
# ---------------------------------------------------------

model = lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.header("📊 Model Information")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.sidebar.success(f"Model Accuracy: {accuracy*100:.2f}%")

st.sidebar.write("""
### About Project
This AI system predicts:
- ✅ Benign Tumor
- ❌ Malignant Tumor

Built using:
- Streamlit
- LightGBM
- Machine Learning
""")

# ---------------------------------------------------------
# USER INPUTS
# ---------------------------------------------------------

st.subheader("🔍 Enter Tumor Details")

input_data = {}

cols = st.columns(3)

for i, column in enumerate(X.columns):
    with cols[i % 3]:
        input_data[column] = st.number_input(
            f"{column}",
            value=float(X[column].mean())
        )

# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

if st.button("🔮 Predict Cancer Type"):

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    st.write("## Prediction Result")

    if prediction == 0:
        st.markdown(
            """
            <div class="result-box" style="background-color:#d4edda; color:#155724;">
            ✅ BENIGN (Non-Cancerous)
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div class="result-box" style="background-color:#f8d7da; color:#721c24;">
            ❌ MALIGNANT (Cancerous)
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("### Prediction Probability")

    st.write(f"Benign Probability : {probability[0]*100:.2f}%")
    st.write(f"Malignant Probability : {probability[1]*100:.2f}%")

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.markdown("---")
st.markdown(
    "<center>Developed using ❤️ Streamlit & LightGBM</center>",
    unsafe_allow_html=True
)