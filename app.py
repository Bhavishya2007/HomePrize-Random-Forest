from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the trained model and scaler
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    model = None
    scaler = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Extract features from request (area_sqr_ft, bedrooms)
        features = [
            float(data.get('area_sqr_ft', 0)),
            float(data.get('bedrooms', 0))
        ]
        
        if model is None or scaler is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Scale the features using the same scaler
        features_scaled = scaler.transform([features])
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        return jsonify({
            'prediction': round(prediction, 2),
            'formatted_price': f'₹{prediction:,.2f} Lakhs'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5003)
