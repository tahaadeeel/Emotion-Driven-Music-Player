import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
import joblib
import os


def train_and_evaluate():
    # 1. Load the features and labels
    X = np.load("data/X_features.npy")
    y = np.load("data/y_raw.npy")
    
    # Slicing y if you sliced X during testing
    y = y[:X.shape[0]] 
    
    # 2. Split into training and testing sets (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Initialize the 5 required models
    models = {
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
        # Note: SVM can be very slow on large datasets. We use a linear kernel here for speed.
        "SVM": SVC(kernel='linear', probability=True, random_state=42) 
    }
    
    results = []
    
    # 4. Train and Evaluate each model
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        # --- Save every model dynamically ---
        # This converts "Random Forest" to "random_forest" for the filename
        safe_name = name.replace(" ", "_").lower()
        model_path = f"models/fer_{safe_name}_model.pkl"

        joblib.dump(model, model_path)
        print(f"Saved {name} to {model_path}")
        
        print(f"Predicting with {name}...")
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) # Needed for AUC
        
        # Calculate Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "AUC": auc
        })
        
        # Generate Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('Actual Emotion')
        plt.xlabel('Predicted Emotion')
        plt.tight_layout()
        plt.savefig(f'results/cm_{name.replace(" ", "_")}.png')
        plt.close()
        
    # 5. Create the required Performance Comparison Table
    results_df = pd.DataFrame(results)
    print("\n--- Final Performance Comparison ---")
    print(results_df.to_string(index=False))
    results_df.to_csv("results/performance_comparison.csv", index=False)

if __name__ == "__main__":
    train_and_evaluate()