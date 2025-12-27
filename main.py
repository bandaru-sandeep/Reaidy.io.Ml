from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
import pickle
import numpy as np
import os
import uvicorn

# Define the input data model using Pydantic
class LoanPredictionInput(BaseModel):
    Loan_Amount: float
    EMI: float
    Interest_Rate: float
    Income: float
    Tenure_Completed: int

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Loan_Amount": 50000.0,
                "EMI": 2000.0,
                "Interest_Rate": 11.5,
                "Income": 60000.0,
                "Tenure_Completed": 12
            }
        }
    )

# Define the output model
class LoanPredictionOutput(BaseModel):
    Pre_Closure_Risk_Probability: int
    Risk_Label: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model_path = "model.pkl"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please train the model first.")
    
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print("Model loaded successfully.")
    yield

app = FastAPI(title="Loan Pre-Closure Risk Prediction API", lifespan=lifespan)

# Global variable to hold the model
model = None



@app.get("/health")
def health_check():
    if model is None:
        return {"status": "unhealthy", "reason": "Model not loaded"}
    return {"status": "healthy"}

@app.post("/predict", response_model=LoanPredictionOutput)
def predict_pre_closure_risk(input_data: LoanPredictionInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Prepare input for the model
    # Ensure the order matches training: Loan_Amount, EMI, Interest_Rate, Income, Tenure_Completed
    features = np.array([[
        input_data.Loan_Amount,
        input_data.EMI,
        input_data.Interest_Rate,
        input_data.Income,
        input_data.Tenure_Completed
    ]])
    
    try:
        prediction = model.predict(features)[0]
        # prediction is 0 or 1
        
        # Mapping prediction to label
        label = "High Risk" if prediction == 1 else "Low Risk"
        
        return LoanPredictionOutput(
            Pre_Closure_Risk_Probability=int(prediction),
            Risk_Label=label
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
