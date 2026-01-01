# app.py
import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Page Config
st.set_page_config(page_title="2019 Emission Predictor", page_icon="🌱")

@st.cache_resource
def load_assets():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('le_country.pkl', 'rb') as f:
        le_country = pickle.load(f)
    with open('le_sector.pkl', 'rb') as f:
        le_sector = pickle.load(f)
    # Load raw data for default values
    df_raw = pd.read_csv('methane_hist_emissions.csv')
    return model, le_country, le_sector, df_raw

try:
    model, le_country, le_sector, df_raw = load_assets()

    st.title("🔮 2019 Methane Emission Forecasting")
    st.info("This model uses 2016-2018 data to predict the emissions for 2019.")

    # Sidebar for selection
    st.sidebar.header("Input Parameters")
    country = st.sidebar.selectbox("Select Country", le_country.classes_)
    sector = st.sidebar.selectbox("Select Sector", le_sector.classes_)

    # Get default values from the CSV based on selection
    mask = (df_raw['Country'] == country) & (df_raw['Sector'] == sector)
    defaults = df_raw[mask]

    if not defaults.empty:
        d_2018 = float(defaults['2018'].values[0])
        d_2017 = float(defaults['2017'].values[0])
        d_2016 = float(defaults['2016'].values[0])
    else:
        d_2018, d_2017, d_2016 = 0.0, 0.0, 0.0

    # User Inputs
    col1, col2, col3 = st.columns(3)
    val_2018 = col1.number_input("Emissions in 2018", value=d_2018)
    val_2017 = col2.number_input("Emissions in 2017", value=d_2017)
    val_2016 = col3.number_input("Emissions in 2016", value=d_2016)

    if st.button("Predict 2019 Emissions"):
        # Preprocess input
        country_enc = le_country.transform([country])[0]
        sector_enc = le_sector.transform([sector])[0]
        
        # We pass 2018, 2017, 2016 into the slots the model learned as T-1, T-2, T-3
        features = np.array([[country_enc, sector_enc, val_2018, val_2017, val_2016]])
        
        # Prediction
        prediction = model.predict(features)[0]
        
        st.metric(label="Predicted 2019 Emission", value=f"{prediction:.2f} MTCO2e")
        st.balloons()

except FileNotFoundError:
    st.error("Error: Please run 'python train.py' first!")