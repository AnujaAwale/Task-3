import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Price Prediction Dashboard")
st.markdown("### CodeAlpha Data Science Internship - Task 3")

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    df = pd.read_csv("car data.csv")
    return df

df = load_data()

# Remove duplicates
df.drop_duplicates(inplace=True)

# Create Car Age
reference_year = df["Year"].max() + 1
df["Car_Age"] = reference_year - df["Year"]

# ---------------- LABEL ENCODING ----------------

fuel_encoder = LabelEncoder()
seller_encoder = LabelEncoder()
transmission_encoder = LabelEncoder()

df["Fuel_Type"] = fuel_encoder.fit_transform(df["Fuel_Type"])
df["Selling_type"] = seller_encoder.fit_transform(df["Selling_type"])
df["Transmission"] = transmission_encoder.fit_transform(df["Transmission"])

# ---------------- FEATURES ----------------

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

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ---------------- MODEL ----------------

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ---------------- SIDEBAR ----------------

menu = st.sidebar.radio(
    "📌 Navigation",
    [
        "🏠 Home",
        "📋 Dataset",
        "📊 Visualizations",
        "🚗 Prediction",
        "📈 Model Performance"
    ]
)
# ---------------- HOME ----------------

if menu == "🏠 Home":

    st.image(
        "https://images.pexels.com/photos/170811/pexels-photo-170811.jpeg",
        use_container_width=True
    )

    st.success("Welcome to the Car Price Prediction Dashboard")

    st.markdown("""
### 📌 Project Overview

This project predicts the selling price of a used car using
**Random Forest Regression**.

### 🚀 Features

- 📋 Dataset Preview
- 📊 Data Visualization
- 🚗 Car Price Prediction
- 📈 Model Performance
- 🔥 Feature Importance

This dashboard was developed as part of the **CodeAlpha Data Science Internship**.
""")

# ---------------- DATASET ----------------

elif menu == "📋 Dataset":

    st.header("📋 Car Dataset")

    st.dataframe(df)

    col1, col2 = st.columns(2)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])

    st.subheader("Dataset Statistics")

    st.dataframe(df.describe())

    st.subheader("Missing Values")

    st.write(df.isnull().sum())

# ---------------- VISUALIZATIONS ----------------

elif menu == "📊 Visualizations":

    st.subheader("📈 Selling Price Distribution")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.histplot(
        data=df,
        x="Selling_Price",
        bins=20,
        kde=True,
        color="royalblue",
        ax=ax
    )

    ax.set_title("Selling Price Distribution")

    st.pyplot(fig)

    st.markdown("---")

    st.subheader("🚗 Present Price vs Selling Price")

    fig2, ax2 = plt.subplots(figsize=(8,5))

    sns.scatterplot(
        data=df,
        x="Present_Price",
        y="Selling_Price",
        hue="Fuel_Type",
        palette="viridis",
        s=80,
        ax=ax2
    )

    ax2.set_title("Present Price vs Selling Price")

    st.pyplot(fig2)

    st.markdown("---")

    st.subheader("⛽ Average Selling Price by Fuel Type")

    fuel_analysis = (
        df.groupby("Fuel_Type")["Selling_Price"]
        .mean()
        .reset_index()
    )

    fig3, ax3 = plt.subplots(figsize=(7,5))

    sns.barplot(
        data=fuel_analysis,
        x="Fuel_Type",
        y="Selling_Price",
        palette="Set2",
        ax=ax3
    )

    st.pyplot(fig3)

    st.markdown("---")

    st.subheader("🔥 Correlation Heatmap")

    correlation = df[
        features + ["Selling_Price"]
    ].corr()

    fig4, ax4 = plt.subplots(figsize=(9,6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax4
    )

    st.pyplot(fig4)

# ---------------- PREDICTION ----------------

elif menu == "🚗 Prediction":

    st.header("🚗 Car Price Prediction")

    st.write("Enter the car details below to predict its selling price.")

    col1, col2 = st.columns(2)

    with col1:

        present_price = st.number_input(
            "Present Price (Lakhs)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=0.1
        )

        driven_kms = st.number_input(
            "Driven Kilometers",
            min_value=0,
            max_value=500000,
            value=30000,
            step=1000
        )

        fuel_type = st.selectbox(
            "Fuel Type",
            fuel_encoder.classes_
        )

        selling_type = st.selectbox(
            "Seller Type",
            seller_encoder.classes_
        )

    with col2:

        transmission = st.selectbox(
            "Transmission",
            transmission_encoder.classes_
        )

        owner = st.selectbox(
            "Number of Previous Owners",
            sorted(df["Owner"].unique())
        )

        year = st.slider(
            "Manufacturing Year",
            min_value=int(df["Year"].min()),
            max_value=int(df["Year"].max()),
            value=2018
        )

    car_age = reference_year - year

    st.markdown("---")

    if st.button("🚗 Predict Selling Price"):

        fuel_value = fuel_encoder.transform([fuel_type])[0]
        seller_value = seller_encoder.transform([selling_type])[0]
        transmission_value = transmission_encoder.transform([transmission])[0]

        input_data = pd.DataFrame(
            [[
                present_price,
                driven_kms,
                fuel_value,
                seller_value,
                transmission_value,
                owner,
                car_age
            ]],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        st.success(
            f"💰 Estimated Selling Price: ₹ {prediction:.2f} Lakhs"
        )

        st.balloons()

        st.markdown("---")

        st.subheader("📋 Input Summary")

        summary = pd.DataFrame({
            "Feature": [
                "Present Price",
                "Driven Kilometers",
                "Fuel Type",
                "Seller Type",
                "Transmission",
                "Owner",
                "Car Age"
            ],
            "Value": [
                present_price,
                driven_kms,
                fuel_type,
                selling_type,
                transmission,
                owner,
                car_age
            ]
        })

        st.table(summary)
# ---------------- MODEL PERFORMANCE ----------------

elif menu == "📈 Model Performance":

    st.header("📈 Random Forest Model Performance")

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("MSE", f"{mse:.2f}")
    col3.metric("RMSE", f"{rmse:.2f}")
    col4.metric("R² Score", f"{r2:.3f}")

    st.markdown("---")

    st.subheader("📊 Feature Importance")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    fig5, ax5 = plt.subplots(figsize=(8,5))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        palette="viridis",
        ax=ax5
    )

    ax5.set_title("Feature Importance")

    st.pyplot(fig5)

    st.markdown("---")

    st.subheader("📋 Actual vs Predicted Prices")

    results = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": y_pred
    })

    results["Difference"] = abs(
        results["Actual Price"] -
        results["Predicted Price"]
    )

    st.dataframe(results.head(15))

    st.markdown("---")

    st.subheader("📈 Actual vs Predicted Graph")

    fig6, ax6 = plt.subplots(figsize=(7,5))

    ax6.scatter(
        y_test,
        y_pred,
        alpha=0.7,
        color="blue"
    )

    minimum = min(y_test.min(), y_pred.min())
    maximum = max(y_test.max(), y_pred.max())

    ax6.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="red",
        linestyle="--"
    )

    ax6.set_xlabel("Actual Selling Price")
    ax6.set_ylabel("Predicted Selling Price")
    ax6.set_title("Actual vs Predicted Selling Price")

    st.pyplot(fig6)

    st.markdown("---")

    st.success("""
### ✅ Project Summary

✔ Algorithm Used : Random Forest Regressor

✔ Dataset Successfully Cleaned

✔ Car Age Feature Created

✔ Label Encoding Applied

✔ Random Forest Model Trained Successfully

✔ Interactive Prediction Dashboard Created

✔ Developed as part of the CodeAlpha Data Science Internship
""")

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
"""
<center>

## 🚗 Car Price Prediction Dashboard

**Developed by Anuja Awale**

CodeAlpha Data Science Internship - Task 3

Python | Streamlit | Pandas | Scikit-Learn | Machine Learning

</center>
""",
unsafe_allow_html=True
)