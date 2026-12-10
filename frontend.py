import streamlit as st
import requests

st.title("Ames House Price Prediction")

st.subheader("Enter Property Details")

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.selectbox("Overall Quality", range(1, 11))
    gr_liv_area = st.number_input("Living Area", min_value=1)
    garage_cars = st.number_input("Garage Cars", min_value=0)
    basement = st.number_input("Basement Area", min_value=0)
    year_built = st.number_input("Year Built", min_value=1800)

with col2:
    full_bath = st.number_input("Full Bathrooms", min_value=0)
    bedrooms = st.number_input("Bedrooms", min_value=0)
    total_rooms = st.number_input("Total Rooms", min_value=0)
    garage_area = st.number_input("Garage Area", min_value=0)
    lot_area = st.number_input("Lot Area", min_value=1)

neighborhood = st.selectbox(
    "Neighborhood", ["CollgCr", "Veenker", "Crawfor", "NoRidge"]
)

kitchen_qual = st.selectbox("Kitchen Quality", ["Ex", "Gd", "TA", "Fa", "Po"])

if st.button("Predict House Price"):
    data = {
        "OverallQual": overall_qual,
        "GrLivArea": gr_liv_area,
        "GarageCars": garage_cars,
        "TotalBsmtSF": basement,
        "YearBuilt": year_built,
        "FullBath": full_bath,
        "BedroomAbvGr": bedrooms,
        "TotRmsAbvGrd": total_rooms,
        "Neighborhood": neighborhood,
        "KitchenQual": kitchen_qual,
        "GarageArea": garage_area,
        "LotArea": lot_area,
    }

    try:
        response = requests.post("http://127.0.0.1:8000/predict", json=data, timeout=30)

        response.raise_for_status()

        result = response.json()

        st.success(f"Predicted House Price: ${result['predicted_price']:,.2f}")

    except requests.RequestException as e:
        st.error(f"Prediction failed: {e}")
