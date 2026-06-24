import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(path="data/disease_data.csv"):
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        rng = np.random.default_rng(42)
        df = pd.DataFrame({
            'age': rng.integers(20, 80, 500),
            'bmi': rng.uniform(18.5, 40.0, 500),
            'blood_pressure': rng.integers(80, 180, 500),
            'glucose': rng.integers(70, 200, 500),
            'outcome': rng.choice([0, 1], 500)
        })
        
    X = df.drop('outcome', axis=1)
    y = df['outcome']
    
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(X)
    
    return train_test_split(x_scaled, y, test_size=0.2, random_state=42)
