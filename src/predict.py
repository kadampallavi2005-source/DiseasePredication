import joblib
import pandas as pd
import numpy as np

def predict(data_path="data/new_patients.csv"):
    try:
        model = joblib.load('models/best_disease_model.pkl')
    except FileNotFoundError:
        print("Model not found. Please run train.py first.")
        return
        
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print("No new data found for prediction. Using dummy data.")
        df = pd.DataFrame({
            'age': [45, 60],
            'bmi': [25.5, 32.1],
            'blood_pressure': [120, 140],
            'glucose': [100, 150]
        })
        
    preds = model.predict(df)
    probs = model.predict_proba(df)[:, 1]
    
    df['disease_prediction'] = preds
    df['risk_probability'] = probs
    print(df)
    
if __name__ == "__main__":
    predict()
