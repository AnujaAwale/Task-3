import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Price Prediction")
st.subheader("CodeAlpha Data Science Internship - Task 3")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset",
        "Visualizations",
        "Prediction",
        "Model Performance"
    ]
)

# ---------------- HOME ----------------

if menu == "Home":

    st.image(
        "https://images.unsplash.com/photo-1503376780353-7e6692767b70",
        use_container_width=True
    )

    st.markdown("""
    ## Project Overview

    This application predicts the selling price of a used car using
    Random Forest Regression.

    ### Features
    - Dataset Preview
    - Data Visualization
    - Car Price Prediction
    - Model Evaluation
    """)

# ---------------- LOAD DATA ----------------

df = pd.read_csv("car data.csv")

df.drop_duplicates(inplace=True)

reference_year = df["Year"].max() + 1
df["Car_Age"] = reference_year - df["Year"]

fuel_encoder = LabelEncoder()
seller_encoder = LabelEncoder()
transmission_encoder = LabelEncoder()

df["Fuel_Type"] = fuel_encoder.fit_transform(df["Fuel_Type"])
df["Selling_type"] = seller_encoder.fit_transform(df["Selling_type"])
df["Transmission"] = transmission_encoder.fit_transform(df["Transmission"])

features = [
    "Present_Price",
    "Driven_kms",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Owner",
    "Car_Age"
]

X = df[features]
y = df["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ---------------- DATASET ----------------

if menu == "Dataset":

    st.header("Dataset")

    st.write(df.head())

    st.write("Rows :", df.shape[0])
    st.write("Columns :", df.shape[1])

    st.subheader("Statistics")

    st.dataframe(df.describe())

# ---------------- VISUALIZATION ----------------

if menu == "Visualizations":

    st.header("Selling Price Distribution")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.histplot(
        data=df,
        x="Selling_Price",
        bins=20,
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

    st.header("Present Price vs Selling Price")

    fig2, ax2 = plt.subplots(figsize=(8,5))

    sns.scatterplot(
        data=df,
        x="Present_Price",
        y="Selling_Price",
        hue="Fuel_Type",
        ax=ax2
    )

    st.pyplot(fig2)

    st.header("Correlation Heatmap")

    corr = df[
        features + ["Selling_Price"]
    ].corr()

    fig3, ax3 = plt.subplots(figsize=(8,6))

    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        ax=ax3
    )

    st.pyplot(fig3)
# ---------------- PREDICTION ----------------

if menu == "Prediction":

    st.header("🚗 Predict Car Selling Price")

    present_price = st.number_input(
        "Present Price (Lakhs)",
        min_value=0.0,
        max_value=100.0,
        value=5.0
    )

    kms = st.number_input(
        "Kilometers Driven",
        min_value=0,
        value=50000
    )

    fuel = st.selectbox(
        "Fuel Type",
        fuel_encoder.classes_
    )

    seller = st.selectbox(
        "Seller Type",
        seller_encoder.classes_
    )

    transmission = st.selectbox(
        "Transmission",
        transmission_encoder.classes_
    )

    owner = st.selectbox(
        "Owner",
        sorted(df["Owner"].unique())
    )

    year = st.number_input(
        "Manufacturing Year",
        min_value=1990,
        max_value=reference_year-1,
        value=2018
    )

    age = reference_year - year

    if st.button("Predict Price"):

        fuel_value = fuel_encoder.transform([fuel])[0]
        seller_value = seller_encoder.transform([seller])[0]
        transmission_value = transmission_encoder.transform([transmission])[0]

        prediction = model.predict([[
            present_price,
            kms,
            fuel_value,
            seller_value,
            transmission_value,
            owner,
            age
        ]])

        st.success(
            f"Estimated Selling Price : ₹ {prediction[0]:.2f} Lakhs"
        )

# ---------------- MODEL PERFORMANCE ----------------

if menu == "Model Performance":

    st.header("📊 Model Performance")

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    col1, col2 = st.columns(2)

    col1.metric("MAE", round(mae,3))
    col1.metric("RMSE", round(rmse,3))

    col2.metric("MSE", round(mse,3))
    col2.metric("R² Score", round(r2,3))

    st.markdown("---")

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature":features,
        "Importance":model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    fig4, ax4 = plt.subplots(figsize=(8,5))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        palette="viridis",
        ax=ax4
    )

    st.pyplot(fig4)

    st.markdown("---")

    st.subheader("Model Summary")

    st.success("""
    ✔ Random Forest Regressor was used for prediction.

    ✔ The model predicts the selling price of a used car
      using car specifications.

    ✔ The dashboard allows interactive prediction
      through Streamlit.
    """)

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
"""
<center>

### 🚗 Car Price Prediction Dashboard

Developed by **Anuja Awale**

**CodeAlpha Data Science Internship – Task 3**

</center>
""",
unsafe_allow_html=True
)