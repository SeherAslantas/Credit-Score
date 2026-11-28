
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Score Prediction", page_icon="💳")
st.title("💳 Credit Score Prediction")

# Modelleri ve yardımcı dosyaları yükle
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
model = joblib.load("decision_tree_pca.pkl")

defaults = joblib.load("input_defaults.pkl")
categories = joblib.load("categories.pkl")
categorical_columns = joblib.load("categorical_columns.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.write("Bilgilerinizi girerek kredi skorunuzu tahmin edin.")

user_data = {}

with st.form("credit_form"):
    for col, default in defaults.items():
        if col in categorical_columns:
            options = categories[col]
            if not options:
                options = [default]

            user_data[col] = st.selectbox(
                col,
                options,
                index=options.index(default) if default in options else 0
            )
        else:
            user_data[col] = st.number_input(
                col,
                value=float(default)
            )

    submitted = st.form_submit_button("Tahmin Et")

if submitted:
    input_df = pd.DataFrame([user_data])

    # Kategorik değişkenleri sayısallaştır
    input_df = pd.get_dummies(input_df)

    # Eğitimdeki özellik sırasını koru
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    # Ölçekleme ve PCA
    input_scaled = scaler.transform(input_df)
    input_pca = pca.transform(input_scaled)

    # Tahmin
    prediction = model.predict(input_pca)[0]

    labels = {
        0: "Poor",
        1: "Standard",
        2: "Good"
    }

    st.success(f"Predicted Credit Score: **{labels[prediction]}**")
