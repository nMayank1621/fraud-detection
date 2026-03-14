from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import math


app = FastAPI(title="Fraud Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Transaction(BaseModel):
    amount: float
    is_foreign: int
    is_high_risk_country: int
    failed_merchant_checks: int


from typing import Dict

class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    risk_breakdown: Dict[str, float]


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def get_prediction_details(t: Transaction):
    amount_scaled = t.amount / 1000.0
    
    # Coefficients
    w_bias = -3.0
    w_amount = 2.5
    w_foreign = 1.2
    w_high_risk = 1.5
    w_failed = 0.8
    
    # Contributions
    c_bias = w_bias
    c_amount = w_amount * amount_scaled
    c_foreign = w_foreign * t.is_foreign
    c_high_risk = w_high_risk * t.is_high_risk_country
    c_failed = w_failed * t.failed_merchant_checks
    
    score = c_bias + c_amount + c_foreign + c_high_risk + c_failed
    prob = sigmoid(score)
    
    return prob, {
        "Base Risk": c_bias,
        "Transaction Amount": c_amount,
        "Foreign Transaction": c_foreign,
        "High Risk Country": c_high_risk,
        "Failed Checks": c_failed
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {"message": "Fraud detection API. Send POST /predict with transaction data."}


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction):
    prob, breakdown = get_prediction_details(transaction)
    return Prediction(
        fraud_probability=prob, 
        is_fraud=prob >= 0.5,
        risk_breakdown=breakdown
    )
