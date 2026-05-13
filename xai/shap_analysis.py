
import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load model and data
model = joblib.load('models/vibration_risk_model.pkl')
df = pd.read_csv('data/aircraft_sensor_data.csv')
X = df.drop(columns=['risk'])

# SHAP Analysis
explainer = shap.TreeExplainer(model)
shap_values = explainer(X)

# Generate and save report
shap.summary_plot(shap_values, X, show=False)
plt.savefig('xai/feature_importance_report.png')
print("SHAP analysis script executed.")
    