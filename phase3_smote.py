
import pandas as pd
from imblearn.over_sampling import SMOTE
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


def run_smote_pipeline(filepath):
    # 1. Load and sanitize columns
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.replace('[', '', regex=False).str.replace(']', '', regex=False)
    
    # 2. Split Features and Target
    X = df.drop(columns=['Machine failure'])
    y = df['Machine failure']
    
    # 3. Stratified Train/Test Split (CRUCIAL: Split BEFORE applying SMOTE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Original Training Target Distribution:\n{y_train.value_counts()}")
    
    # 4. Apply SMOTE to the TRAINING SET ONLY to prevent data leakage
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print(f"\nBalanced Training Target Distribution via SMOTE:\n{y_train_balanced.value_counts()}")
    
    # 5. Model Training (Using balanced data, keeping baseline parameters for isolation)
    print("\nTraining Phase 3 SMOTE Models...")
    rf_smote = RandomForestClassifier(random_state=42)
    xgb_smote = XGBClassifier(random_state=42, eval_metric='logloss')
    
    rf_smote.fit(X_train_balanced, y_train_balanced)
    xgb_smote.fit(X_train_balanced, y_train_balanced)
    
    # 6. Prediction & Metric Evaluation on the UNTOUCHED Test Set
    models = {"Random Forest + SMOTE": rf_smote, "XGBoost + SMOTE": xgb_smote}
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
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
    run_smote_pipeline(dataset_path)
