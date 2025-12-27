import requests
import json

def test_api():
    base_url = "http://localhost:8000"
    
    # 1. Health Check
    try:
        response = requests.get(f"{base_url}/health")
        print("Health Check Status:", response.status_code)
        print("Health Check Response:", response.json())
    except Exception as e:
        print("Health Check Failed:", e)

    # 2. Predict
    payload = {
        "Loan_Amount": 50000.0,
        "EMI": 2000.0,
        "Interest_Rate": 11.5,
        "Income": 60000.0,
        "Tenure_Completed": 12
    }
    
    try:
        response = requests.post(f"{base_url}/predict", json=payload)
        print("Prediction Status:", response.status_code)
        print("Prediction Response:", response.json())
    except Exception as e:
        print("Prediction Failed:", e)

if __name__ == "__main__":
    test_api()
