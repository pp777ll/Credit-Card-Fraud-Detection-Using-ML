from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib
import os


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Indian Credit Card Fraud Detection API",
    description="Real-time transaction fraud detection API",
    version="1.0.0"
)


# ============================================================
# ALLOW FRONTEND CONNECTION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "datasets",
    "indian_transactions.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "random_forest_fraud_model.pkl"
)

PREPROCESSOR_PATH = os.path.join(
    BASE_DIR,
    "models",
    "preprocessor.pkl"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading Random Forest model...")

model = joblib.load(MODEL_PATH)

print("Loading preprocessor...")

preprocessor = joblib.load(PREPROCESSOR_PATH)

print("Loading transaction dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")
print("Transactions:", len(df))


# ============================================================
# HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "status": "online",
        "message": "Indian Credit Card Fraud Detection API",
        "transactions": len(df)
    }


# ============================================================
# TRANSACTION SEARCH
# ============================================================

@app.get("/transaction/{transaction_id}")
def check_transaction(transaction_id: str):

    transaction_id = transaction_id.strip()

    # --------------------------------------------------------
    # FIND TRANSACTION
    # --------------------------------------------------------

    transaction = df[
        df["trans_num"].astype(str) == transaction_id
    ]

    # --------------------------------------------------------
    # TRANSACTION NOT FOUND
    # --------------------------------------------------------

    if transaction.empty:

        return {
            "success": False,
            "message": "Transaction ID not found"
        }


    # --------------------------------------------------------
    # GET TRANSACTION ROW
    # --------------------------------------------------------

    row = transaction.iloc[0]


    # ========================================================
    # CREATE DATE/TIME FEATURES
    # ========================================================

    transaction_datetime = pd.to_datetime(
        row["trans_datetime"]
    )

    transaction_hour = transaction_datetime.hour

    transaction_day = transaction_datetime.day

    transaction_month = transaction_datetime.month

    transaction_dayofweek = transaction_datetime.dayofweek

    is_weekend = int(
        transaction_dayofweek in [5, 6]
    )


    # ========================================================
    # CREATE ML INPUT
    # ========================================================

    input_data = pd.DataFrame({

        "gender": [row["gender"]],

        "age": [row["age"]],

        "job": [row["job"]],

        "state": [row["state"]],

        "merchant": [row["merchant"]],

        "category": [row["category"]],

        "payment_method": [
            row["payment_method"]
        ],

        "amt_inr": [row["amt_inr"]],

        "transaction_hour": [
            transaction_hour
        ],

        "transaction_day": [
            transaction_day
        ],

        "transaction_month": [
            transaction_month
        ],

        "transaction_dayofweek": [
            transaction_dayofweek
        ],

        "is_weekend": [
            is_weekend
        ]

    })


    # ========================================================
    # PREPROCESS
    # ========================================================

    encoded_input = preprocessor.transform(
        input_data
    )


    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    prediction = model.predict(
        encoded_input
    )[0]

    probabilities = model.predict_proba(
        encoded_input
    )[0]


    genuine_probability = float(
        probabilities[0]
    )

    fraud_probability = float(
        probabilities[1]
    )


    # ========================================================
    # LABELS
    # ========================================================

    prediction_label = (
        "FRAUD"
        if prediction == 1
        else "GENUINE"
    )

    actual_label = int(
        row["is_fraud"]
    )

    actual_label_text = (
        "FRAUD"
        if actual_label == 1
        else "GENUINE"
    )


    # ========================================================
    # MODEL VERIFICATION
    # ========================================================

    prediction_correct = (
        int(prediction) == actual_label
    )


    # ========================================================
    # FRAUD REASON
    # ========================================================

    fraud_reason = None

    if actual_label == 1:

        if (
            "fraud_reason" in row.index
            and pd.notna(row["fraud_reason"])
        ):

            fraud_reason = str(
                row["fraud_reason"]
            )


    # ========================================================
    # RETURN RESULT
    # ========================================================

    return {

        "success": True,

        "transaction": {

            "transaction_id": str(
                row["trans_num"]
            ),

            "cardholder_name": str(
                row["cardholder_name"]
            ),

            "gender": str(
                row["gender"]
            ),

            "age": int(
                row["age"]
            ),

            "job": str(
                row["job"]
            ),

            "state": str(
                row["state"]
            ),

            "merchant": str(
                row["merchant"]
            ),

            "category": str(
                row["category"]
            ),

            "payment_method": str(
                row["payment_method"]
            ),

            "amount": float(
                row["amt_inr"]
            ),

            "date": str(
                row["trans_date"]
            ),

            "time": str(
                row["trans_time"]
            ),

            "datetime": str(
                row["trans_datetime"]
            )
        },


        "prediction": {

            "label": prediction_label,

            "fraud_probability": fraud_probability,

            "genuine_probability": genuine_probability
        },


        "verification": {

            "actual_label": actual_label_text,

            "prediction_correct": prediction_correct,

            "fraud_reason": fraud_reason
        }

    }


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )