import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from preprocessing import load_and_preprocess_data
from evaluation import evaluate_model

def train_models():
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    models = {
        'LogisticRegression': LogisticRegression(random_state=42),
        'RandomForest': RandomForestClassifier(random_state=42, min_samples_leaf=1, max_features='sqrt'),
        'SVM': SVC(probability=True, random_state=42, C=1.0, kernel='rbf', gamma='scale'),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    best_score = 0
    best_model = None
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        metrics = evaluate_model(y_test, y_pred, y_prob, name)
        print(f"{name} AUC: {metrics['ROC-AUC']:.4f}")
        
        if metrics['ROC-AUC'] > best_score:
            best_score = metrics['ROC-AUC']
            best_model = model
            
    joblib.dump(best_model, 'models/best_disease_model.pkl')
    print("Best model saved.")

if __name__ == "__main__":
    train_models()
