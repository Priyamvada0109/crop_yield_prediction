from sklearn.ensemble import RandomForestRegressor
import streamlit as st
import pandas as pd
import joblib

#heading of page
st.title("MP Crop Yield Predictor")

#load the model and saved things
#@st.cache_resource loads the page once,not in every click
@st.cache_resource
def load_bundle():
    return joblib.load('mp_yield_model.joblib')

#load the cleaned data 
@st.cache_data
def load_data():
    return pd.read_csv('mp_district_crop_data_final.csv')

bundle = load_bundle()
df = load_data()

#choose district first
#dropdown menus(options are same as training data)
district = st.selectbox("District", bundle['districts'])

#
crops_here = sorted(df[df['District'] == district]['Crop'].unique())
crop = st.selectbox("Crop", crops_here)

#kam bharosemand fasalon ke liye chetavani
if crop in ['Sugarcane', 'Banana']:
    st.warning("Predictions for this crop are less reliable (very high and uneven yields). The past average shown below is a better guide.")
#
seasons_here = sorted(df[(df['District'] == district) & (df['Crop'] == crop)]['Season'].unique())
season = st.selectbox("Season", seasons_here)

#
history = df[(df['District'] == district) & (df['Crop'] == crop) & (df['Season'] == season)]
#
typical_area = float(history['Area'].median())

#box for numbers
year = st.number_input("Year", min_value=1997, max_value=2035, value=2024, step=1)
area = st.number_input("Area under this crop in the district (hectares)",min_value=0.0, value=typical_area, step=100.0)
st.caption("Estimates are based on 1997-2019 patterns. For years after 2019 the model reuses the latest known pattern, so that them as approximate.")


#
if st.button("Predict Yield"):
    #model needs 105 columns,initialize them with 0
    row = pd.DataFrame(0.0, index=[0], columns=bundle['columns'])
    #fill the columns with numbers
    row['Year'] = year
    row['Area'] = area
    row['Annual_Rainfall'] = bundle['defaults']['Annual_Rainfall']
    row['Fertilizer'] = bundle ['defaults']['Fertilizer']
    row['Pesticide'] = bundle['defaults']['Pesticide']
    #combine all district,crop and season
    row['District_' +district] = 1
    row['Crop_' +crop] = 1
    row['Season_' +season] = 1
    #get predictions from model
    prediction = bundle['model'].predict(row)[0]
    st.success(f"Predicted yield: {prediction:.2f} tonnes per hectare")
    st.info(f"Estimated production: {prediction * area:,.0f} tonnes")
    st.caption(f"Past average for this district and crop(1997-2019): {history['Yield'].mean():.2f} tonnes per hectare")


