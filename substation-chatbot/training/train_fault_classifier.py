import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import joblib

MODELS_DIR = "models/"
DETECT_DATASET = "data/tabular/detect_dataset.csv"
CLASS_DATASET = "data/tabular/classData.csv"

def train_and_eval(X, y, model_type, save_path, is_multiclass=False):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    if model_type == "xgb":
        # XGBoost requires labels to be integers 0, 1, 2...
        if is_multiclass:
            # Map string categories to integers if necessary
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y_train = le.fit_transform(y_train)
            y_test = le.transform(y_test)
            clf = XGBClassifier(eval_metric='mlogloss', random_state=42)
            # Save the label encoder alongside the model
            joblib.dump(le, save_path.replace(".joblib", "_le.joblib"))
        else:
            clf = XGBClassifier(eval_metric='logloss', random_state=42)
    else:
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        
    print(f"Training {model_type.upper()}...")
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score (weighted): {f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    
    joblib.dump(clf, save_path)
    print(f"Model saved to {save_path}\n")

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # 1. Fault Detection (Binary)
    print("--- Training Fault Detection Model ---")
    if os.path.exists(DETECT_DATASET):
        df_detect = pd.read_csv(DETECT_DATASET)
        # Auto-detect label: usually 'Output (S)' or similar
        target_cols = [c for c in df_detect.columns if 'output' in c.lower() or 'target' in c.lower()]
        
        if target_cols:
            y_det = df_detect[target_cols[0]]
            X_det = df_detect.drop(columns=[target_cols[0]] + [c for c in df_detect.columns if 'unnamed' in c.lower()])
        else:
            y_det = df_detect.iloc[:, 0]
            X_det = df_detect.iloc[:, 1:]
            
        train_and_eval(X_det, y_det, "rf", os.path.join(MODELS_DIR, "fault_detect_clf.joblib"))
    else:
        print(f"{DETECT_DATASET} not found.")

    # 2. Fault Classification (Multi-class)
    print("--- Training Fault Classification Model ---")
    if os.path.exists(CLASS_DATASET):
        df_class = pd.read_csv(CLASS_DATASET)
        targets = ['G', 'C', 'B', 'A']
        
        if all(t in df_class.columns for t in targets):
            # Combine GCBA into a single multiclass label string (e.g. '1001')
            y_cls = df_class[targets].astype(str).agg(''.join, axis=1)
            X_cls = df_class.drop(columns=targets + [c for c in df_class.columns if 'unnamed' in c.lower()])
        else:
            y_cls = df_class.iloc[:, 0]
            X_cls = df_class.iloc[:, 1:]
            
        train_and_eval(X_cls, y_cls, "xgb", os.path.join(MODELS_DIR, "fault_class_clf.joblib"), is_multiclass=True)
    else:
        print(f"{CLASS_DATASET} not found.")

if __name__ == "__main__":
    main()
