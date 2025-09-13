# app.py
import os
import io
import json
import logging
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from web3 import Web3
from dotenv import load_dotenv

print(">>> Running THIS app.py <<<")

# Load environment variables
load_dotenv()

# Debug prints to ensure .env is read
WEB3_PROVIDER = os.getenv("WEB3_PROVIDER")
CONTRACT_JSON_PATH = os.getenv("CONTRACT_JSON_PATH")

# Convert to checksum addresses
CONTRACT_ADDRESS = Web3.to_checksum_address(os.getenv("CONTRACT_ADDRESS"))
SENDER_ADDRESS = Web3.to_checksum_address(os.getenv("SENDER_ADDRESS"))

SENDER_PRIVATE_KEY = os.getenv("SENDER_PRIVATE_KEY")
FLASK_PORT = int(os.getenv("FLASK_PORT", 5000))

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Paths
BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")
SUMMARY_PATH = os.path.join(MODELS_DIR, "pipeline_summary.json")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "rf_emotion_model.joblib")

# Load pipeline summary
with open(SUMMARY_PATH, "r") as f:
    summary = json.load(f)

TARGET_ROWS = int(summary.get("target_rows", 62))
TARGET_COLS = int(summary.get("target_cols", 208))
LABEL_MAP = {int(k): v for k, v in summary.get("label_map", {"0": "neutral", "1": "sadness", "2": "fear", "3": "happiness"}).items()}

# Load scaler and model
scaler, clf = None, None
try:
    scaler = joblib.load(SCALER_PATH)
    logging.info("Scaler loaded.")
except Exception as e:
    logging.warning(f"Could not load scaler: {e}")

try:
    clf = joblib.load(MODEL_PATH)
    logging.info("Classifier loaded.")
except Exception as e:
    logging.warning(f"Could not load classifier: {e}")

# -----------------------
# Flask app setup
# -----------------------
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")  # serve HTML/CSS/JS
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)

# -----------------------
# Serve frontend
# -----------------------
@app.route("/")
def serve_index():
    return send_from_directory(app.static_folder, "index.html")

@app.route("/<path:path>")
def serve_static(path):
    return send_from_directory(app.static_folder, path)

# -----------------------
# Blockchain setup
# -----------------------
w3 = Web3(Web3.HTTPProvider(WEB3_PROVIDER))

# Check Web3 connection
if not w3.is_connected():
    raise Exception("Web3 provider not connected. Check your WEB3_PROVIDER in .env")
else:
    logging.info("Web3 connected successfully.")

# Load contract JSON
with open(CONTRACT_JSON_PATH) as f:
    contract_json = json.load(f)
    contract_abi = contract_json['abi']

# Create contract instance
contract = w3.eth.contract(address=CONTRACT_ADDRESS, abi=contract_abi)

def label_name(idx):
    return LABEL_MAP.get(int(idx), str(idx))

def fix_shape_and_flatten(arr: np.ndarray) -> np.ndarray:
    arr = np.array(arr, dtype=np.float32)
    rows, cols = arr.shape
    # pad/trim rows
    if rows < TARGET_ROWS:
        arr = np.vstack([arr, np.zeros((TARGET_ROWS - rows, cols))])
    else:
        arr = arr[:TARGET_ROWS, :]
    # pad/trim cols
    if arr.shape[1] < TARGET_COLS:
        arr = np.hstack([arr, np.zeros((TARGET_ROWS, TARGET_COLS - arr.shape[1]))])
    else:
        arr = arr[:, :TARGET_COLS]
    return arr.reshape(1, -1)

def load_csv_bytes_to_matrix(b: bytes) -> np.ndarray:
    bio = io.BytesIO(b)
    df = pd.read_csv(bio, header=None)
    arr = df.select_dtypes(include=[np.number]).values
    arr = np.nan_to_num(arr)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr

def store_prediction_on_chain(pred_label: int, prob_map: dict):
    # convert prob_map to JSON string
    prob_json = json.dumps(prob_map)
    nonce = w3.eth.get_transaction_count(SENDER_ADDRESS)
    tx = contract.functions.storePrediction(label_name(pred_label), prob_json).build_transaction({
        'from': SENDER_ADDRESS,
        'nonce': nonce,
        'gas': 300000,
        'gasPrice': Web3.to_wei(20, 'gwei')
    })

    signed_tx = w3.eth.account.sign_transaction(tx, private_key=SENDER_PRIVATE_KEY)
    tx_hash = w3.eth.send_raw_transaction(signed_tx.raw_transaction)

    return Web3.to_hex(tx_hash)

# -----------------------
# API routes
# -----------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "target_rows": TARGET_ROWS,
        "target_cols": TARGET_COLS,
        "classes": LABEL_MAP,
        "model_loaded": bool(clf),
        "scaler_loaded": bool(scaler)
    }

@app.post("/predict")
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    content = file.read()
    try:
        mat = load_csv_bytes_to_matrix(content)
        vec = fix_shape_and_flatten(mat)
        if scaler:
            vec = scaler.transform(vec)
        if not clf:
            return jsonify({"error": "Model not loaded"}), 500
        pred = int(clf.predict(vec)[0])
        probs = clf.predict_proba(vec)[0]
        prob_map = {label_name(lbl): float(p) for lbl, p in zip(clf.classes_, probs)}

        # store on blockchain
        tx_hash = store_prediction_on_chain(pred, prob_map)

        return jsonify({
            "pred_label": pred,
            "pred_label_name": label_name(pred),
            "probabilities": prob_map,
            "tx_hash": tx_hash
        })
    except Exception as e:
        logging.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=FLASK_PORT, debug=True)
