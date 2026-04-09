# ==========================================================
# FRAUD DETECTION - LOAD MODELS + USER MODEL SELECTION
# ==========================================================

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from sklearn.metrics import roc_auc_score
import networkx as nx

# ==========================================================
# 1️⃣ LOAD GRAPH DATA
# ==========================================================

data, tx_id_map = torch.load("graph_data.pt", weights_only=False)

# ==========================================================
# 2️⃣ DEFINE MODELS
# ==========================================================

class GCN(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 128)
        self.conv2 = GCNConv(128, 64)
        self.conv3 = GCNConv(64, 32)
        self.fc = torch.nn.Linear(32, 2)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        return self.fc(x)

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, 128)
        self.conv2 = SAGEConv(128, 64)
        self.conv3 = SAGEConv(64, 32)
        self.fc = torch.nn.Linear(32, 2)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        return self.fc(x)

class GAT(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = GATConv(in_channels, 128, heads=4)
        self.conv2 = GATConv(128*4, 64, heads=4)
        self.conv3 = GATConv(64*4, 32, heads=1)
        self.fc = torch.nn.Linear(32, 2)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        x = F.elu(self.conv3(x, edge_index))
        return self.fc(x)

# ==========================================================
# 3️⃣ LOAD MODELS
# ==========================================================

models = {
    "GCN": GCN(data.num_features),
    "GraphSAGE": GraphSAGE(data.num_features),
    "GAT": GAT(data.num_features)
}

best_model = None
best_auc = 0
best_model_name = ""

# ==========================================================
# 4️⃣ EVALUATE MODELS
# ==========================================================

for name, model in models.items():
    print(f"\n⚡ Loading {name}...")

    model.load_state_dict(torch.load(f"saved_models/{name}.pth"))
    model.eval()

    with torch.no_grad():
        out = model(data.x, data.edge_index)
        prob = F.softmax(out, dim=1)[:, 1]

    auc = roc_auc_score(
        data.y[data.test_mask].cpu().numpy(),
        prob[data.test_mask].cpu().numpy()
    )

    print(f"{name} ROC-AUC: {auc:.4f}")

    if auc > best_auc:
        best_auc = auc
        best_model = model
        best_model_name = name

print("\n🏆 Suggested BEST MODEL:", best_model_name)


# ==========================================================
# 5️⃣ API HELPER FUNCTIONS
# ==========================================================

# Build graph once (for network analysis)
G_temp = nx.Graph()
G_temp.add_edges_from(data.edge_index.t().tolist())

def predict_transaction(txId, model_name="GAT"):
    """
    Called by the Flask API to evaluate a specific transaction using a specified GNN model.
    """
    if txId not in tx_id_map:
        return {"error": "Transaction ID not found in database.", "success": False}
        
    if model_name.upper() not in models:
        model_name = "GAT"
        
    selected_model = models[model_name.upper()]
    idx = tx_id_map[txId]
    
    with torch.no_grad():
        out = selected_model(data.x, data.edge_index)
        prob_all = F.softmax(out, dim=1)
        prob = prob_all[idx][1].item()
        pred_all = prob_all.argmax(dim=1)
        
    in_degree = (data.edge_index[1] == idx).sum().item()
    out_degree = (data.edge_index[0] == idx).sum().item()
    total_degree = in_degree + out_degree
    
    neighbors = list(G_temp.neighbors(idx))
    fraud_neighbors = sum(1 for n in neighbors if pred_all[n] == 1)
    
    reasoning = ""
    if prob > 0.8:
        reasoning += "Structural anomaly highly evident. "
    elif prob > 0.5:
        reasoning += "Moderate suspicious topological patterns found. "
    else:
        reasoning += "Transaction embedding matches standard blockchain topology. "
        
    if fraud_neighbors > 0:
        reasoning += "\nConnected to known risky/illicit network entities."
    else:
        reasoning += "\nClean 1-hop neighborhood validated."
        
    return {
        "success": True,
        "prob": prob,
        "is_fraud": bool(prob > 0.5),
        "total_degree": total_degree,
        "in_degree": in_degree,
        "out_degree": out_degree,
        "fraud_neighbors": fraud_neighbors,
        "reasoning": reasoning
    }


# ==========================================================
# 6️⃣ INTERACTIVE PREDICTION SYSTEM (CLI)
# ==========================================================

if __name__ == "__main__":
    print("\nChoose model to use:")
    print("1. GCN")
    print("2. GraphSAGE")
    print("3. GAT")
    print("4. Use BEST model (recommended)")

    choice = input("👉 Enter choice (1/2/3/4): ")

    if choice == "1":
        selected_model = models["GCN"]
        selected_model_name = "GCN"

    elif choice == "2":
        selected_model = models["GraphSAGE"]
        selected_model_name = "GraphSAGE"

    elif choice == "3":
        selected_model = models["GAT"]
        selected_model_name = "GAT"

    elif choice == "4":
        selected_model = best_model
        selected_model_name = best_model_name

    else:
        print("❌ Invalid choice, using BEST model.")
        selected_model = best_model
        selected_model_name = best_model_name

    print(f"\n✅ Using model: {selected_model_name}")


    print("\n===================================================")
    print("        🔎 BITCOIN FRAUD DETECTION SYSTEM")
    print("        Type 'exit' to stop")
    print("===================================================")

    while True:
        user_input = input("\n👉 Enter Transaction ID: ")

        if user_input.lower() == "exit":
            print("\n✅ System Closed.")
            break

        if not user_input.isdigit():
            print("❌ Invalid input! Enter numeric TX ID.")
            continue

        txId = int(user_input)
        
        # Call encapsulated API function
        eval_data = predict_transaction(txId, selected_model_name)
        
        if not eval_data["success"]:
            print(f"❌ {eval_data['error']}")
            continue

        print("\n----------------------------------")
        print(f"📌 Transaction ID: {txId}")
        print(f"📊 Fraud Probability: {eval_data['prob']:.2%}")

        if eval_data["is_fraud"]:
            print("🚨 FRAUD DETECTED")
        else:
            print("✅ NORMAL TRANSACTION")

        print("\n📈 Network Activity Summary:")
        print(f"- Total Connections: {eval_data['total_degree']}")
        print(f"- Incoming Transactions: {eval_data['in_degree']}")
        print(f"- Outgoing Transactions: {eval_data['out_degree']}")
        print(f"- Connected Fraud Transactions: {eval_data['fraud_neighbors']}")

        print("\n🧠 Why This Decision Was Made:")
        print(eval_data["reasoning"])

        print("----------------------------------")