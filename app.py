import streamlit as st
import joblib
import pandas as pd
from prophet import Prophet

st.title("India Electricity Demand Forecasting")

# Load model
model = joblib.load("models/electricity_forecast.joblib")

# User input
months = st.slider("Months to forecast", 1, 24, 12)

future = model.make_future_dataframe(periods=months, freq='M')
forecast = model.predict(future)

st.line_chart(forecast[['ds','yhat']].set_index('ds'))
