from flask import Flask, request, jsonify, send_from_directory
import os
import sys

# Compute the absolute paths
cryptoshield_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(cryptoshield_dir, ".."))

# Change the current working directory to the parent folder.
# This ensures that when model_use.py loads "graph_data.pt" or "saved_models/...",
# it looks in the correct 'major project under work' folder instead of inside 'CryptoShield'.
os.chdir(parent_dir)

# Add the parent directory to the Python path
sys.path.append(parent_dir)

try:
    from model_use import predict_transaction
except ImportError as e:
    print("WARNING: Could not import model_use.py. Ensure the file exists with the refactored predict_transaction function.")
    print(e)
    # create a mock fallback just in case model_use.py fails to load for testing
    def predict_transaction(tx_id, model_name="GAT"):
        import random
        return {
            "success": True,
            "prob": random.uniform(0, 1),
            "is_fraud": random.choice([True, False]),
            "total_degree": 44,
            "in_degree": 22,
            "out_degree": 22,
            "fraud_neighbors": 2,
            "reasoning": "Mock Fallback due to import error."
        }

# explicitly point Flask to the CryptoShield folder for static files
app = Flask(__name__, static_folder=cryptoshield_dir, static_url_path="/")

@app.route('/')
def home():
    return app.send_static_file('index.html')

@app.route('/api/detect', methods=['POST'])
def detect():
    data = request.get_json()
    if not data or 'txId' not in data:
        return jsonify({"success": False, "error": "Missing Transaction ID"})
        
    tx_id_str = data.get('txId', '')
    if not tx_id_str.isdigit():
        return jsonify({"success": False, "error": "Transaction ID must be a numeric integer hash for this demonstration dataset."})
        
    tx_id = int(tx_id_str)
    model_name = data.get('model', 'GAT')
    
    # Run the transaction through the PyTorch model
    prediction_result = predict_transaction(tx_id, model_name=model_name)
    
    return jsonify(prediction_result)

if __name__ == '__main__':
    print("✅ Starting CryptoShield server...")
    print("👉 Open http://localhost:5000 in your browser.")
    # Threaded=True prevents the server from blocking if multiple queries come in
    app.run(host='0.0.0.0', port=5000, threaded=True)
