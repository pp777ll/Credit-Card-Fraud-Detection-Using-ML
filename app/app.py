import os
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st


# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Indian Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = os.path.join("models", "random_forest_fraud_model.pkl")
PREPROCESSOR_PATH = os.path.join("models", "preprocessor.pkl")
DATA_PATH = os.path.join("datasets", "indian_transactions.csv")

# Keep these feature names aligned with the data used to train the preprocessor.
FEATURE_COLS = [
    "gender",
    "age",
    "job",
    "state",
    "merchant",
    "category",
    "payment_method",
    "amt_inr",
]
REQUIRED_COLS = {
    "trans_num",
    "trans_datetime",
    "cardholder_name",
    "is_fraud",
    "fraud_reason",
    *FEATURE_COLS,
}


# -----------------------------------------------------------------------------
# Visual styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        :root {
            --navy: #14243A;
            --navy-2: #203751;
            --teal: #087E8B;
            --teal-light: #E8F6F6;
            --page: #F5F7FA;
            --line: #E1E7EF;
            --muted: #65758B;
            --text: #182638;
            --red: #B42318;
            --red-bg: #FEF3F2;
            --green: #067647;
            --green-bg: #ECFDF3;
        }
        .stApp { background: var(--page); color: var(--text); }
        .block-container { max-width: 1220px; padding-top: 1.6rem; padding-bottom: 3rem; }
        [data-testid="stHeader"] { background: rgba(245,247,250,0.92); }
        h1, h2, h3 { color: var(--navy) !important; letter-spacing: -0.025em; }
        h1 { font-size: clamp(1.8rem, 3vw, 2.45rem) !important; font-weight: 750 !important; }
        h2 { font-size: 1.25rem !important; font-weight: 700 !important; }
        p, label, div { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
        .eyebrow {
            color: var(--teal); font-size: .76rem; font-weight: 800;
            letter-spacing: .12em; text-transform: uppercase; margin-bottom: .35rem;
        }
        .subcopy { color: var(--muted); font-size: .98rem; margin-top: -.4rem; }
        .brand-mark {
            display: inline-flex; align-items: center; justify-content: center;
            width: 42px; height: 42px; border-radius: 13px;
            background: var(--navy); color: white; font-size: 1.3rem;
            box-shadow: 0 4px 12px rgba(20,36,58,.12);
        }
        .topline { display: flex; align-items: center; gap: 13px; margin-bottom: 1.25rem; }
        .brand-name { color: var(--navy); font-size: .94rem; font-weight: 800; line-height: 1.3; }
        .brand-caption { color: var(--muted); font-size: .77rem; margin-top: 2px; }
        .section-kicker { color: var(--muted); font-size: .82rem; font-weight: 700; text-transform: uppercase; letter-spacing: .075em; }
        .surface {
            background: white; border: 1px solid var(--line); border-radius: 16px;
            padding: 1.25rem 1.35rem; box-shadow: 0 2px 8px rgba(20,36,58,.025);
        }
        .search-hint { color: var(--muted); font-size: .88rem; margin-top: -.25rem; }
        .status-box { border-radius: 14px; padding: 1.05rem 1.2rem; border: 1px solid; margin: .4rem 0 1.05rem 0; }
        .status-title { font-size: 1.14rem; font-weight: 800; margin-bottom: .2rem; }
        .status-desc { font-size: .9rem; margin: 0; }
        .status-fraud { color: var(--red); background: var(--red-bg); border-color: #FECDCA; }
        .status-genuine { color: var(--green); background: var(--green-bg); border-color: #ABEFC6; }
        .detail-label { color: var(--muted); font-size: .78rem; margin-bottom: .18rem; }
        .detail-value { color: var(--text); font-size: .98rem; font-weight: 650; overflow-wrap: anywhere; }
        .detail-cell { padding: .75rem 0; border-bottom: 1px solid #EDF0F5; min-height: 68px; }
        .small-note { color: var(--muted); font-size: .82rem; line-height: 1.45; }
        .stButton > button, .stFormSubmitButton > button {
            min-height: 2.8rem; border-radius: 10px; font-weight: 750;
            border: 1px solid var(--teal); background: var(--teal); color: white;
            transition: background .15s ease, border-color .15s ease;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            border-color: #06636D; background: #06636D; color: white;
        }
        .stTextInput input { border-radius: 10px; min-height: 2.8rem; }
        [data-testid="stMetric"] {
            background: white; border: 1px solid var(--line); padding: 1rem 1.05rem;
            border-radius: 14px; height: 100%;
        }
        [data-testid="stMetricLabel"] { color: var(--muted); }
        [data-testid="stMetricValue"] { color: var(--navy); font-weight: 800; }
        [data-testid="stProgressBar"] > div > div { background: var(--teal); }
        div[data-testid="stAlert"] { border-radius: 12px; }
        footer { visibility: hidden; }
        @media (max-width: 700px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; }
            .surface { padding: 1rem; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data and model loading
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the model and its matching preprocessor once per app session."""
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not os.path.isfile(PREPROCESSOR_PATH):
        raise FileNotFoundError(f"Preprocessor file not found: {PREPROCESSOR_PATH}")
    return joblib.load(MODEL_PATH), joblib.load(PREPROCESSOR_PATH)


@st.cache_data(show_spinner=False)
def load_dataset():
    """Read only the columns used by the lookup and prediction screen."""
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(f"Dataset file not found: {DATA_PATH}")

    available_cols = set(pd.read_csv(DATA_PATH, nrows=0).columns)
    missing_cols = sorted(REQUIRED_COLS - available_cols)
    if missing_cols:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing_cols))

    df = pd.read_csv(
        DATA_PATH,
        usecols=lambda col: col in REQUIRED_COLS,
        dtype={"trans_num": str},
        low_memory=False,
    )
    df["trans_num"] = df["trans_num"].astype("string").str.strip()
    df["trans_datetime"] = pd.to_datetime(df["trans_datetime"], errors="coerce")
    df = df[df["trans_num"].notna() & (df["trans_num"] != "")]
    return df.set_index("trans_num", drop=True)


def build_features(row: pd.Series) -> pd.DataFrame:
    """Construct features using the names and date-part logic from the reference."""
    timestamp = pd.to_datetime(row["trans_datetime"], errors="coerce")
    if pd.isna(timestamp):
        raise ValueError("This transaction has an invalid date/time, so it cannot be scored.")

    features = {col: row[col] for col in FEATURE_COLS}
    features.update(
        transaction_hour=int(timestamp.hour),
        transaction_day=int(timestamp.day),
        transaction_month=int(timestamp.month),
        transaction_dayofweek=int(timestamp.dayofweek),
        is_weekend=int(timestamp.dayofweek >= 5),
    )
    return pd.DataFrame([features])


def display_value(value, fallback="—") -> str:
    """Format nullable dataset values for the UI."""
    if value is None or pd.isna(value):
        return fallback
    return str(value).strip() or fallback


def format_amount(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return "—"


def as_binary_label(value):
    """Return 0/1 for supported dataset labels, or None when unavailable."""
    if value is None or pd.isna(value):
        return None
    try:
        numeric = int(value)
        return numeric if numeric in (0, 1) else None
    except (TypeError, ValueError):
        text = str(value).strip().lower()
        if text in {"fraud", "fraudulent", "true", "yes"}:
            return 1
        if text in {"genuine", "legitimate", "false", "no"}:
            return 0
        return None


def predict_transaction(model, preprocessor, row: pd.Series):
    """Preprocess one row and return the predicted class and fraud probability."""
    features = build_features(row)
    transformed = preprocessor.transform(features)
    prediction = int(model.predict(transformed)[0])

    if not hasattr(model, "predict_proba"):
        raise ValueError("The loaded model does not support probability estimates.")

    probabilities = model.predict_proba(transformed)[0]
    classes = list(getattr(model, "classes_", range(len(probabilities))))
    fraud_class_index = next((i for i, cls in enumerate(classes) if str(cls) == "1"), None)
    if fraud_class_index is None:
        raise ValueError("The loaded model does not contain the expected fraud class (1).")
    fraud_probability = float(probabilities[fraud_class_index])
    return prediction, max(0.0, min(1.0, fraud_probability))


def detail_item(label: str, value: str):
    st.markdown(
        f'<div class="detail-cell"><div class="detail-label">{label}</div>'
        f'<div class="detail-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="topline">
      <div class="brand-mark">⌁</div>
      <div>
        <div class="brand-name">TRANSACTION SECURITY</div>
        <div class="brand-caption">Indian Credit Card Fraud Detection</div>
      </div>
    </div>
    <div class="eyebrow">Risk analysis workspace</div>
    <h1>Check a transaction</h1>
    <p class="subcopy">Look up a transaction ID to review its details and evaluate it with your trained Random Forest model.</p>
    """,
    unsafe_allow_html=True,
)


# Keep errors readable for a project demo while retaining details for debugging.
try:
    with st.spinner("Loading model and transaction dataset…"):
        model, preprocessor = load_artifacts()
        data = load_dataset()
except Exception as exc:
    st.error("The application could not load its model files or transaction dataset.")
    st.markdown(
        "Check that these files exist relative to the folder where you run Streamlit:")
    st.code("models/random_forest_fraud_model.pkl\nmodels/preprocessor.pkl\ndatasets/indian_transactions.csv")
    with st.expander("Technical details"):
        st.code(str(exc))
    st.stop()


# -----------------------------------------------------------------------------
# Transaction search
# -----------------------------------------------------------------------------
with st.container(border=True):
    st.markdown('<div class="section-kicker">Transaction lookup</div>', unsafe_allow_html=True)
    st.markdown("### Find a transaction")
    st.markdown(
        '<p class="search-hint">Enter the exact <code>trans_num</code> value from your dataset.</p>',
        unsafe_allow_html=True,
    )
    with st.form("transaction_lookup", clear_on_submit=False):
        left, right = st.columns([4, 1], vertical_alignment="bottom")
        with left:
            trans_id_input = st.text_input(
                "Transaction ID",
                placeholder="e.g. enter the transaction ID",
                label_visibility="collapsed",
                help="Searches the transaction ID column in your dataset.",
            )
        with right:
            submitted = st.form_submit_button("Check transaction", use_container_width=True)


if not submitted:
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("Enter a transaction ID above to view the transaction and its model assessment.")
    st.markdown(
        '<p class="small-note">This tool evaluates records in the provided dataset. It does not connect to a live bank or card network.</p>',
        unsafe_allow_html=True,
    )
    st.stop()

trans_id = (trans_id_input or "").strip()
if not trans_id:
    st.warning("Please enter a transaction ID before continuing.")
    st.stop()

if trans_id not in data.index:
    st.error("Transaction ID not found. Check the ID and try again.")
    st.caption("The search uses exact matching, so copy the complete transaction ID from your dataset.")
    st.stop()

row_result = data.loc[trans_id]
if isinstance(row_result, pd.DataFrame):
    row = row_result.iloc[0]
    st.warning("Duplicate transaction IDs were found in the dataset. Showing the first matching record.")
else:
    row = row_result


# -----------------------------------------------------------------------------
# Transaction details
# -----------------------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Record overview</div>', unsafe_allow_html=True)
st.markdown("## Transaction details")
st.caption(f"Transaction ID: {trans_id}")

try:
    timestamp = pd.to_datetime(row["trans_datetime"], errors="coerce")
    date_text = timestamp.strftime("%d %b %Y, %I:%M %p") if pd.notna(timestamp) else "—"
except (TypeError, ValueError):
    date_text = "—"

with st.container(border=True):
    st.markdown("**Cardholder & transaction**")
    d1, d2, d3 = st.columns(3)
    with d1:
        detail_item("Cardholder", display_value(row.get("cardholder_name")))
        detail_item("Gender", display_value(row.get("gender")))
        detail_item("Age", display_value(row.get("age")))
    with d2:
        detail_item("Merchant", display_value(row.get("merchant")))
        detail_item("Category", display_value(row.get("category")))
        detail_item("Payment method", display_value(row.get("payment_method")))
    with d3:
        detail_item("Transaction amount", format_amount(row.get("amt_inr")))
        detail_item("State", display_value(row.get("state")))
        detail_item("Date & time", date_text)


# -----------------------------------------------------------------------------
# Model assessment
# -----------------------------------------------------------------------------
try:
    with st.spinner("Evaluating transaction…"):
        prediction, fraud_probability = predict_transaction(model, preprocessor, row)
except Exception as exc:
    st.error("Prediction could not be completed for this transaction.")
    st.markdown(
        "Check that the preprocessor and model were saved from the same training pipeline, "
        "and that the required feature columns match the training data."
    )
    with st.expander("Technical details"):
        st.code(str(exc))
    st.stop()

actual_label = as_binary_label(row.get("is_fraud"))
genuine_probability = 1.0 - fraud_probability

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Model assessment</div>', unsafe_allow_html=True)
st.markdown("## Prediction result")

if prediction == 1:
    st.markdown(
        '<div class="status-box status-fraud">'
        '<div class="status-title">⚠ Fraudulent transaction predicted</div>'
        '<p class="status-desc">The model classified this record as potentially fraudulent. Review it before taking action.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="status-box status-genuine">'
        '<div class="status-title">✓ Genuine transaction predicted</div>'
        '<p class="status-desc">The model classified this record as likely genuine. This result is not a guarantee.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Fraud probability", f"{fraud_probability:.2%}")
with m2:
    st.metric("Genuine probability", f"{genuine_probability:.2%}")
with m3:
    if actual_label is None:
        st.metric("Dataset label", "Unavailable")
    else:
        st.metric("Dataset label", "FRAUD" if actual_label == 1 else "GENUINE")

st.markdown("**Fraud probability scale**")
st.progress(fraud_probability, text=f"Model-estimated fraud probability: {fraud_probability:.2%}")

if actual_label is None:
    st.info("The dataset label is missing or not recognized, so prediction agreement cannot be calculated.")
elif prediction == actual_label:
    st.success("Prediction matches the dataset label.")
else:
    st.warning("Prediction differs from the dataset label. This record may be a model error and should be reviewed.")

fraud_reason = row.get("fraud_reason")
if actual_label == 1 and pd.notna(fraud_reason) and str(fraud_reason).strip():
    st.markdown("#### Recorded fraud reason")
    st.warning(str(fraud_reason).strip())

st.markdown(
    '<p class="small-note">Important: this is a machine-learning assessment of a dataset record, not a live banking authorization decision. Probability estimates depend on the model and training data and should not be treated as proof of fraud.</p>',
    unsafe_allow_html=True,
)

st.markdown("---")
st.markdown(
    '<p class="small-note">Indian Credit Card Fraud Detection · Random Forest model · Dataset-based transaction lookup</p>',
    unsafe_allow_html=True,
)
