from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load Model & Data
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model_data.pkl')
DATA_PATH = os.path.join(BASE_DIR, '..', 'StudentsPerformance.csv')

try:
    artifacts = joblib.load(MODEL_PATH)
    model = artifacts['model']
    encoders = artifacts['encoders']
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Model not found. Please run train_model.py first.")
    model = None
    encoders = None

# Load Analysis Data for Visuals
ANALYSIS_PATH = os.path.join(BASE_DIR, 'analysis_data.pkl')
try:
    analysis_data = joblib.load(ANALYSIS_PATH)
    print("Analysis data loaded.")
except FileNotFoundError:
    print("Analysis data not found. Charts will be empty.")
    analysis_data = {}

try:
    df = pd.read_csv(DATA_PATH)
    print("Data loaded successfully.")
except FileNotFoundError:
    print("Data not found.")
    df = pd.DataFrame() # Empty fallback

@app.route('/')
def index():
    # Calculate Summary Stats for Dashboard
    if not df.empty:
        stats = {
            'total_students': len(df),
            'avg_math': round(df['math score'].mean(), 1),
            'avg_reading': round(df['reading score'].mean(), 1),
            'avg_writing': round(df['writing score'].mean(), 1),
            'test_prep_rate': round((df['test preparation course'] == 'completed').mean() * 100, 1)
        }
        # Data for charts
        gender_counts = df['gender'].value_counts().to_dict()
        ethnicity_counts = df['race/ethnicity'].value_counts().to_dict()
    else:
        stats = {}
        gender_counts = {}
        ethnicity_counts = {}

    return render_template('dashboard.html', stats=stats, gender_counts=gender_counts, ethnicity_counts=ethnicity_counts)

@app.route('/charts')
def visual_charts():
    return render_template('charts.html', data=analysis_data)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    if request.method == 'POST':
        if model is None:
            return render_template('predict.html', error="Model not loaded.")
        
        try:
            # Get form data
            input_data = {
                'gender': request.form['gender'],
                'race/ethnicity': request.form['ethnicity'],
                'parental level of education': request.form['education'],
                'lunch': request.form['lunch'],
                'test preparation course': request.form['test_prep'],
                # Add Scores
                'reading score': int(request.form['reading_score']),
                'writing score': int(request.form['writing_score'])
            }
            
            # Encode inputs and build vector
            encoded_vector = []
            
            # 1. Categorical Features (Must match training order)
            categorical_features = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
            
            for feature in categorical_features:
                val = input_data[feature]
                encoded_val = encoders[feature].transform([val])[0]
                encoded_vector.append(encoded_val)
            
            # 2. Numerical Features (Append to end)
            encoded_vector.append(input_data['reading score'])
            encoded_vector.append(input_data['writing score'])
            
            # Predict
            pred_score = model.predict([encoded_vector])[0]
            prediction = round(pred_score, 1)
            
        except Exception as e:
            return render_template('predict.html', error=str(e))

    return render_template('predict.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
