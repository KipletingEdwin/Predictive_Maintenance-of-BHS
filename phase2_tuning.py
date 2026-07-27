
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


def run_tuned_pipeline(filepath):
    # 1. Load and sanitize columns
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.replace('[', '', regex=False).str.replace(']', '', regex=False)
    
    # 2. Split Features and Target
    X = df.drop(columns=['Machine failure'])
    y = df['Machine failure']
    
    # 3. Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Calculate the exact imbalance ratio for XGBoost tuning
    num_normal = (y_train == 0).sum()
    num_failures = (y_train == 1).sum()
    imbalance_ratio = num_normal / num_failures
    print(f"Calculated Imbalance Ratio for XGBoost: {imbalance_ratio:.2f}")
    
    # 4. Model Training with Hyperparameter Tuning
    print("\nTraining Phase 2 Tuned Models...")
    
    rf_tuned = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight='balanced',
        random_state=42
    )
    
    xgb_tuned = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        scale_pos_weight=imbalance_ratio,
        random_state=42,
        eval_metric='logloss'
    )
    
    rf_tuned.fit(X_train, y_train)
    xgb_tuned.fit(X_train, y_train)
    
    # 5. Prediction & Metric Evaluation
    models = {"Random Forest Tuned": rf_tuned, "XGBoost Tuned": xgb_tuned}
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        # Extract individual matrix positions cleanly
        tn, fp, fn, tp = cm.ravel()
        
        print(f"\n================ {name} ================")
        print(f"Accuracy:  {acc*100:.2f}%")
        print(f"Precision: {prec*100:.2f}%")
        print(f"Recall:    {rec*100:.2f}%")
        print(f"F1-Score:  {f1*100:.2f}%")
        print("\nConfusion Matrix:")
        print(f"  True Negatives (Normal caught):  {tn}")
        print(f"  False Positives (False alarms):  {fp}")
        print(f"  False Negatives (Missed breakdowns): {fn}")
        print(f"  True Positives (Breakdowns caught):  {tp}")

if __name__ == "__main__":
    dataset_path = "cleaned_pdm.csv" 
    run_tuned_pipeline(dataset_path)
