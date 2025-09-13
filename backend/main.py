# main.py
import os
import json
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from web3 import Web3
from dotenv import load_dotenv

load_dotenv()

WEB3_PROVIDER = os.getenv("WEB3_PROVIDER")
CONTRACT_JSON_PATH = os.getenv("CONTRACT_JSON_PATH")
CONTRACT_ADDRESS = os.getenv("CONTRACT_ADDRESS")
SENDER_PRIVATE_KEY = os.getenv("SENDER_PRIVATE_KEY")
SENDER_ADDRESS = os.getenv("SENDER_ADDRESS")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Web3 setup
w3 = Web3(Web3.HTTPProvider(WEB3_PROVIDER))
with open(CONTRACT_JSON_PATH) as f:
    contract_json = json.load(f)
    contract_abi = contract_json['abi']
contract = w3.eth.contract(address=CONTRACT_ADDRESS, abi=contract_abi)

def store_prediction_on_chain(pred_label: int, prob_map: dict):
    prob_json = json.dumps(prob_map)
    nonce = w3.eth.get_transaction_count(SENDER_ADDRESS)
    tx = contract.functions.storePrediction(pred_label, prob_json).build_transaction({
        'from': SENDER_ADDRESS,
        'nonce': nonce,
        'gas': 300000,
        'gasPrice': w3.toWei('20', 'gwei')
    })
    signed_tx = w3.eth.account.sign_transaction(tx, private_key=SENDER_PRIVATE_KEY)
    tx_hash = w3.eth.send_raw_transaction(signed_tx.rawTransaction)
    return w3.toHex(tx_hash)

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        df = pd.read_csv(file.file)
        vec = df.select_dtypes(include=[np.number]).values.flatten().reshape(1, -1)
        
        # Simulate prediction for demonstration
        num_classes = 4
        random_probs = np.random.rand(num_classes)
        random_probs /= random_probs.sum()
        pred_label = int(np.argmax(random_probs))
        prob_map = {f"Class {i}": float(random_probs[i]) for i in range(num_classes)}

        # store on blockchain
        tx_hash = store_prediction_on_chain(pred_label, prob_map)

        return {"pred_label": pred_label, "probabilities": prob_map, "tx_hash": tx_hash}

    except Exception as e:
        return {"error": str(e)}
