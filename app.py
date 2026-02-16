from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Carga el modelo (está en el mismo repositorio)
model = joblib.load('modelo_triage_rf_v1.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    # Las columnas que usaste al entrenar (ajusta si cambiaste)
    df = pd.DataFrame([data], columns=[
        'age', 'heart_rate', 'systolic_blood_pressure', 
        'oxygen_saturation', 'body_temperature'
    ])
    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0].tolist()
    return jsonify({
        'triage_level': int(pred),
        'probabilities': prob,
        'message': f"Nivel de urgencia predicho: {pred}"
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)