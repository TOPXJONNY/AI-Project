# app.py
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import numpy as np

# ---------------------- PAGE SETTINGS ----------------------
st.set_page_config(page_title="House Price Prediction", layout="centered")

st.title("🏡 House Price Prediction (Linear Regression)")
st.markdown("""
This web app predicts **House Prices** using **Linear Regression**  
based on only the required features:

- **Size (Rooms)**
- **Location Score**
- **Amenities Score**

These are mapped to the Boston Housing Dataset as:
- RM → Size (Number of Rooms)
- DIS → Location Score
- PTRATIO → Amenities Score
""")

# ---------------------- LOAD DATASET ----------------------
st.sidebar.header("Dataset Input")

uploaded_file = st.sidebar.file_uploader(
    "Upload the Boston Housing CSV (optional)",
    type=["csv"]
)

@st.cache_data
def load_local_dataset(path="boston_housing_dataset.csv"):
    return pd.read_csv(path)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.sidebar.success("Dataset uploaded successfully!")
else:
    try:
        data = load_local_dataset()
        st.sidebar.info("Loaded local 'boston_housing_dataset.csv'")
    except:
        st.error("No dataset found! Please upload the CSV file.")
        st.stop()

st.write("### 📄 Dataset Preview")
st.dataframe(data.head())

# ---------------------- VALIDATE REQUIRED COLUMNS ----------------------
required_cols = ["RM", "DIS", "PTRATIO", "MEDV"]

missing_cols = [col for col in required_cols if col not in data.columns]

if missing_cols:
    st.error(f"❌ Missing columns in dataset: {missing_cols}")
    st.stop()

# ---------------------- PREPARE FEATURES ----------------------
X = data[["RM", "DIS", "PTRATIO"]]
y = data["MEDV"]

st.sidebar.header("Model Settings")
test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.2, 0.05)

# ---------------------- BUTTON TO TRAIN MODEL ----------------------
if st.button("▶ Train Model & Predict"):
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Create Output Table
    output = X_test.copy().reset_index(drop=True)
    output["Predicted Price"] = np.round(predictions, 2)

    # Rename columns for cleaner UI
    output = output.rename(columns={
        "RM": "Size (Rooms)",
        "DIS": "Location Score",
        "PTRATIO": "Amenities Score"
    })

    st.success("Model successfully trained! 🎉")
    st.write("### 📊 Final Output (Only Required Fields)")
    st.dataframe(output.head(20))

    # ---------------------- MODEL EVALUATION ----------------------
    from sklearn.metrics import mean_squared_error, r2_score
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    st.markdown(f"#### 📈 Evaluation Metrics")
    st.write(f"**MSE:** {mse:.3f}")
    st.write(f"**R² Score:** {r2:.3f}")

    # ---------------------- DOWNLOAD RESULTS ----------------------
    csv_data = output.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Download Predictions CSV",
        data=csv_data,
        file_name="predicted_house_prices.csv",
        mime="text/csv"
    )

else:
    st.info("Click **Train Model & Predict** to show results.")

st.markdown("---")
st.markdown("Made for your Minor Project: *House Price Prediction using Linear Regression*")
