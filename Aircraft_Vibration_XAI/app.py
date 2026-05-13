import streamlit as st
import pandas as pd
import joblib
import lime
import lime.lime_tabular
import shap
import matplotlib.pyplot as plt

# --------------------------------
# Load Dataset and Model
# --------------------------------
df = pd.read_csv('data/aircraft_sensor_data.csv')

model = joblib.load('models/vibration_risk_model.pkl')

X = df.drop(columns=['risk'])
y = df['risk']

# --------------------------------
# Streamlit Page
# --------------------------------
st.set_page_config(
    page_title="Aircraft Vibration XAI",
    layout="wide"
)

st.title("✈️ Aircraft Vibration Risk Prediction")

st.write("Using LIME and SHAP Explainable AI")

# --------------------------------
# Select Row
# --------------------------------
row_index = st.slider(
    "Select Aircraft Sensor Row",
    0,
    len(X)-1,
    0
)

selected_data = X.iloc[row_index]

st.subheader("Selected Sensor Values")

st.dataframe(selected_data.to_frame().T)

# --------------------------------
# Prediction
# --------------------------------
prediction = model.predict([selected_data])[0]

probability = model.predict_proba([selected_data])[0]

st.subheader("Prediction Result")

if prediction == 1:
    st.error("⚠️ High Risk")
else:
    st.success("✅ Normal")

st.write("Prediction Probability:", probability)

# --------------------------------
# LIME Explanation
# --------------------------------
st.subheader("LIME Explanation")

explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X.values,
    feature_names=X.columns,
    class_names=['Normal', 'High Risk'],
    mode='classification'
)

exp = explainer.explain_instance(
    X.iloc[row_index].values,
    model.predict_proba
)

lime_fig = exp.as_pyplot_figure()

st.pyplot(lime_fig)

# --------------------------------
# SHAP Explanation
# --------------------------------
st.subheader("SHAP Feature Importance")

explainer_shap = shap.TreeExplainer(model)

shap_values = explainer_shap(X)

fig, ax = plt.subplots()

shap.summary_plot(
    shap_values,
    X,
    show=False
)

st.pyplot(fig)