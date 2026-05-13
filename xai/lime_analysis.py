
import lime
import lime.lime_tabular
import joblib
import pandas as pd

# Load assets
df = pd.read_csv('Aircraft_Vibration_XAI/data/aircraft_sensor_data.csv')
model = joblib.load('Aircraft_Vibration_XAI/models/vibration_risk_model.pkl')
X = df.drop(columns=['risk']).values

# LIME Setup
explainer = lime.lime_tabular.LimeTabularExplainer(
    X,
    feature_names=df.drop(columns=['risk']).columns,
    class_names=['Normal', 'High Risk'],
    mode='classification'
)

# Explain instance logic
def explain_specific_row(row_index):
    exp = explainer.explain_instance(X[row_index], model.predict_proba)
    exp.save_to_file(f'lime_report_{row_index}.html')
    print(f"Local explanation saved for row {row_index}")

if __name__ == "__main__":
    explain_specific_row(0)
    