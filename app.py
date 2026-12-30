import streamlit as st
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🩺",
    layout="wide"
)

st.title("Breast Cancer Classification")
st.subheader("Using Logistic Regression")

st.write(
    "This application uses Machine Learning "
    "to classify breast cancer data."
)

# Load dataset
data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

# 1 = Malignant, 0 = Benign
y = (data.target == 0).astype(int)

# Same data splitting as your notebook
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

# Train model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model.fit(X_train, y_train)

st.success("Machine Learning Model Loaded Successfully!")

st.header("Enter Input Features")

st.info(
    "Enter the 30 numerical measurements "
    "to generate a model prediction."
)

input_values = {}

# Divide input fields into columns
columns = st.columns(3)

for i, feature in enumerate(X.columns):

    with columns[i % 3]:

        input_values[feature] = st.number_input(
            feature,
            value=float(X[feature].mean()),
            format="%.5f"
        )

if st.button("Predict", type="primary"):

    input_df = pd.DataFrame(
        [input_values]
    )

    probability = model.predict_proba(
        input_df
    )[0][1]

    prediction = int(probability >= 0.5)

    st.header("Prediction Result")

    if prediction == 1:

        st.error("Prediction: Malignant")

    else:

        st.success("Prediction: Benign")

    st.write(
        f"Model-estimated malignant probability: "
        f"{probability * 100:.2f}%"
    )

    st.caption(
        "Educational demonstration only. "
        "This model is not a medical diagnostic tool. "
        "Consult a qualified healthcare professional "
        "for medical evaluation."
    )

st.divider()

st.header("Project Information")

st.write("Algorithm: Logistic Regression")
st.write("Dataset: Scikit-learn Breast Cancer Dataset")
st.write("Training Samples:", len(X_train))
st.write("Validation Samples:", len(X_val))
st.write("Testing Samples:", len(X_test))

st.write(
    "Feature Scaling: StandardScaler"
)

st.write(
    "Classification Threshold: 0.5"
)
