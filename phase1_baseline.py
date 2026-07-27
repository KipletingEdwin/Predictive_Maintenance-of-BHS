
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


def run_baseline_pipeline(filepath):
    # 1. Load the cleaned data from Step 2
    df = pd.read_csv(filepath)
    
    # FIX: Remove special characters [, ] from column names for XGBoost compatibility
    df.columns = df.columns.str.replace('[', '', regex=False).str.replace(']', '', regex=False)
    
    # 2. Separate Features (X) and Target Label (y)
    X = df.drop(columns=['Machine failure'])
    y = df['Machine failure']
    
    # 3. Dataset Splitting: 80% Training, 20% Testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set size: {X_train.shape} samples")
    print(f"Testing set size: {X_test.shape} samples")
    
    # 4. Model Training
    print("\nTraining Phase 1 Baseline Models...")
    rf_model = RandomForestClassifier(random_state=42)
    xgb_model = XGBClassifier(random_state=42, eval_metric='logloss')
    
    rf_model.fit(X_train, y_train)
    xgb_model.fit(X_train, y_train)
    
    # 5. Model Prediction & Evaluation
    models = {"Random Forest Baseline": rf_model, "XGBoost Baseline": xgb_model}
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        # Display Results
        print(f"\n================ {name} ================")
        print(f"Accuracy:  {acc*100:.2f}%")
        print(f"Precision: {prec*100:.2f}%")
        print(f"Recall:    {rec*100:.2f}%")
        print(f"F1-Score:  {f1*100:.2f}%")
        print("\nConfusion Matrix:")
        print(f"  TN: {cm[0][0]:<5} FP: {cm[0][1]}")
        print(f"  FN: {cm[1][0]:<5} TP: {cm[1][1]}")

if __name__ == "__main__":
    dataset_path = "cleaned_pdm.csv" 
    run_baseline_pipeline(dataset_path)

    
