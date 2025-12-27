import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

# 1. Create Synthetic Dataset
def create_synthetic_data(num_samples=1000):
    np.random.seed(42)
    
    # Generate random features
    data = {
        'Loan_Amount': np.random.randint(10000, 500000, num_samples),
        'EMI': np.random.randint(1000, 20000, num_samples),
        'Interest_Rate': np.random.uniform(5.0, 20.0, num_samples),
        'Income': np.random.randint(20000, 150000, num_samples),
        'Tenure_Completed': np.random.randint(6, 60, num_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Generate target 'Pre_Closure_Risk' based on some logic + noise
    # Logical Assumption: Higher Income, Lower Loan Amount, Higher EMI might indicate higher pre-closure chance?
    # Or maybe Higher Income and existing savings (not here) -> Pre-closure.
    # Let's simple rule: If Income > 3 * EMI and Interest_Rate > 12 -> Likely Pre-close (Risk=0? No, this is Risk of PRE-CLOSURE. Wait, is Pre-closure bad? usually usually banks miss interest. 
    # Let's assume Target 1 = High Risk of Pre-Closure.
    
    # Synthesizing logic:
    threshold = (df['Income'] * 0.4) > df['EMI'] # Can afford to pay more
    df['Pre_Closure_Risk'] = np.where(threshold & (df['Interest_Rate'] > 10), 1, 0)
    
    # Add some noise to make it realistic
    noise_indices = np.random.choice(num_samples, int(num_samples * 0.1), replace=False)
    df.loc[noise_indices, 'Pre_Closure_Risk'] = 1 - df.loc[noise_indices, 'Pre_Closure_Risk']
    
    return df

if __name__ == "__main__":
    print("Generating synthetic data...")
    df = create_synthetic_data()
    
    X = df.drop('Pre_Closure_Risk', axis=1)
    y = df['Pre_Closure_Risk']
    
    # 2. Train Model
    print("Training Random Forest Classifier...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2f}")
    
    # 3. Save Model
    files = ['model.pkl']
    for file in files:
        if os.path.exists(file):
            print(f"Removing existing {file}")
            os.remove(file)

    with open('model.pkl', 'wb') as f:
        pickle.dump(clf, f)
    
    print("Model saved to model.pkl")
