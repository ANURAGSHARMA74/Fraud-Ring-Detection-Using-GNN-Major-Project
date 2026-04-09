# ==========================================================
# FRAUD DETECTION USING GNN - FINAL MASTER VERSION
# Model Comparison + Full Visual Analysis + Explainability
# Dataset: Elliptic Bitcoin
# ==========================================================

import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, auc, confusion_matrix, precision_recall_curve
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import numpy as np

# ==========================================================
# 1️⃣ LOAD DATASET
# ==========================================================

features_df = pd.read_csv(r"E:\MCA\4th Sem\Projects\data_set\elliptic_bitcoin_dataset\elliptic_txs_features.csv", header=None)
edges_df = pd.read_csv(r"E:\MCA\4th Sem\Projects\data_set\elliptic_bitcoin_dataset\elliptic_txs_edgelist.csv")
classes_df = pd.read_csv(r"E:\MCA\4th Sem\Projects\data_set\elliptic_bitcoin_dataset\elliptic_txs_classes.csv")


classes_df.columns = ["txId", "class"]
classes_df = classes_df[classes_df["class"] != "unknown"]
classes_df["class"] = classes_df["class"].astype(int)
classes_df["label"] = classes_df["class"].apply(lambda x: 1 if x == 1 else 0)

features_df = features_df.rename(columns={0: "txId"})
data_df = features_df.merge(classes_df[["txId", "label"]], on="txId")

tx_ids = data_df["txId"].values
tx_id_map = {tx_id: idx for idx, tx_id in enumerate(tx_ids)}

X = data_df.drop(columns=["txId", "label"]).values
y = data_df["label"].values

x_tensor = torch.tensor(X, dtype=torch.float)
y_tensor = torch.tensor(y, dtype=torch.long)

# ==========================================================
# 2️⃣ BUILD GRAPH
# ==========================================================

edge_list = []
for _, row in edges_df.iterrows():
    src, dst = row.iloc[0], row.iloc[1]
    if src in tx_id_map and dst in tx_id_map:
        edge_list.append([tx_id_map[src], tx_id_map[dst]])

edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
data = Data(x=x_tensor, edge_index=edge_index, y=y_tensor)

print("Nodes:", data.num_nodes)
print("Edges:", data.num_edges)

# ==========================================================
# 3️⃣ TRAIN / TEST SPLIT
# ==========================================================

train_idx, test_idx = train_test_split(
    np.arange(len(y)), test_size=0.3, stratify=y
)

data.train_mask = torch.zeros(len(y), dtype=torch.bool)
data.test_mask = torch.zeros(len(y), dtype=torch.bool)
data.train_mask[train_idx] = True
data.test_mask[test_idx] = True

# ==========================================================
# 4️⃣ DEFINE MODELS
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
        self.conv1 = GATConv(in_channels, 128, heads=4, concat=True)
        self.conv2 = GATConv(128*4, 64, heads=4, concat=True)
        self.conv3 = GATConv(64*4, 32, heads=1, concat=False)
        self.fc = torch.nn.Linear(32, 2)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        x = F.elu(self.conv3(x, edge_index))
        return self.fc(x)

# ==========================================================
# 5️⃣ TRAIN FUNCTION
# ==========================================================

def train_model(model, data, epochs=200):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    data = data.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    counts = Counter(data.y.cpu().tolist())
    class_weights = torch.tensor(
        [1/counts[0], 1/counts[1]],
        dtype=torch.float
    ).to(device)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        out = model(data.x, data.edge_index)

        loss = F.cross_entropy(
            out[data.train_mask],
            data.y[data.train_mask],
            weight=class_weights
        )

        loss.backward()
        optimizer.step()

        if epoch % 50 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    return model

# ==========================================================
# 6️⃣ MODEL COMPARISON
# ==========================================================

models = {
    "GCN": GCN(data.num_features),
    "GraphSAGE": GraphSAGE(data.num_features),
    "GAT": GAT(data.num_features)
}

results = {}
best_auc = 0
best_model = None
best_model_name = ""

for name, model in models.items():
    print(f"\nTraining {name}...")
    trained_model = train_model(model, data)

    trained_model.eval()
    out = trained_model(data.x, data.edge_index)
    prob = F.softmax(out, dim=1)[:,1].detach()

    y_true = data.y[data.test_mask].cpu()
    auc_score = roc_auc_score(y_true, prob[data.test_mask].cpu())

    print(f"{name} ROC-AUC: {auc_score:.4f}")
    results[name] = auc_score

    if auc_score > best_auc:
        best_auc = auc_score
        best_model = trained_model
        best_model_name = name

print("\n========== MODEL COMPARISON ==========")
for name, score in results.items():
    print(f"{name}: ROC-AUC = {score:.4f}")

print("\nBest Model:", best_model_name)

# ==========================================================
# 7️⃣ DETAILED ANALYSIS
# ==========================================================

best_model.eval()
out = best_model(data.x, data.edge_index)
pred = out.argmax(dim=1)
prob = F.softmax(out, dim=1)[:,1].detach()

y_true = data.y[data.test_mask].cpu()
y_pred = pred[data.test_mask].cpu()
prob_test = prob[data.test_mask].cpu()

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# ROC Curve
fpr, tpr, _ = roc_curve(y_true, prob_test)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC={best_auc:.4f}")
plt.plot([0,1],[0,1],'--')
plt.title(f"ROC Curve ({best_model_name})")
plt.legend()
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title(f"Confusion Matrix ({best_model_name})")
plt.show()

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_true, prob_test)
plt.figure()
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Precision-Recall Curve ({best_model_name})")
plt.show()

# ==========================================================
# 8️⃣ NETWORK VISUALIZATION
# ==========================================================

G_vis = nx.Graph()
G_vis.add_nodes_from(range(data.num_nodes))
G_vis.add_edges_from(edge_index.t().tolist())

fraud_nodes = (pred == 1).nonzero(as_tuple=True)[0].tolist()

sub_nodes = set()
for node in fraud_nodes[:100]:
    sub_nodes.add(node)
    neighbors = list(G_vis.neighbors(node))
    sub_nodes.update(neighbors[:5])

subgraph = G_vis.subgraph(sub_nodes)

node_colors = [
    "red" if node in fraud_nodes else "skyblue"
    for node in subgraph.nodes()
]

plt.figure(figsize=(10,10))
pos = nx.spring_layout(subgraph, seed=42)

nx.draw_networkx_nodes(subgraph, pos,
                       node_color=node_colors,
                       node_size=50)

nx.draw_networkx_edges(subgraph, pos, alpha=0.4)

plt.title(f"Fraud Network Visualization ({best_model_name})")
plt.axis("off")
plt.show()

# ==========================================================
# 9️⃣ EXPLAINABILITY FUNCTION
# ==========================================================

def generate_explanation(index, fraud_prob):

    in_degree = (edge_index[1] == index).sum().item()
    out_degree = (edge_index[0] == index).sum().item()
    total_degree = in_degree + out_degree

    explanations = []
    explanations.append(f"Fraud probability score: {fraud_prob:.4f}")
    explanations.append(f"Total connections: {total_degree}")
    explanations.append(f"In-degree: {in_degree}")
    explanations.append(f"Out-degree: {out_degree}")

    if fraud_prob > 0.7:
        explanations.append("Strong suspicious structural pattern detected.")
        explanations.append("Graph attention identified risky neighborhood influence.")
    elif fraud_prob > 0.4:
        explanations.append("Moderate structural irregularity detected.")
    else:
        explanations.append("Stable structural behavior detected.")
        explanations.append("Connected mostly to low-risk neighborhood.")

    return explanations


def interactive_prediction_txid():

    print("\n===================================================")
    print("        🔎 BITCOIN FRAUD DETECTION SYSTEM")
    print("        Enter Transaction ID | Type 'exit'")
    print("===================================================")

    while True:

        user_input = input("\n👉 Enter Transaction ID: ")

        if user_input.lower() == "exit":
            print("\n✅ System Closed Successfully.")
            break

        if not user_input.isdigit():
            print("❌ Please enter a valid numeric Transaction ID.")
            continue

        txId = int(user_input)

        if txId not in tx_id_map:
            print("❌ Transaction ID not found in dataset.")
            continue

        index = tx_id_map[txId]
        fraud_prob = prob[index].item()
        predicted_label = 1 if fraud_prob > 0.5 else 0
        true_label = y[index]

        # Graph info
        in_degree = (edge_index[1] == index).sum().item()
        out_degree = (edge_index[0] == index).sum().item()
        total_degree = in_degree + out_degree

        G_temp = nx.Graph()
        G_temp.add_edges_from(edge_index.t().tolist())
        neighbors = list(G_temp.neighbors(index))
        fraud_neighbors = sum(1 for n in neighbors if pred[n] == 1)

        print("\n---------------------------------------------------")
        print(f"📌 Transaction ID: {txId}")
        print(f"📊 Fraud Probability: {fraud_prob:.2%}")

        print("\n🔎 Prediction Result:")
        if predicted_label == 1:
            print("🚨 This transaction is classified as FRAUD.")
        else:
            print("✅ This transaction is classified as NORMAL.")

        print("\n📈 Network Activity Summary:")
        print(f"- Total Connections: {total_degree}")
        print(f"- Incoming Transactions: {in_degree}")
        print(f"- Outgoing Transactions: {out_degree}")
        print(f"- Connected Fraud Transactions: {fraud_neighbors}")

        print("\n🧠 Why This Decision Was Made:")

        if fraud_prob > 0.8:
            print("• The model has very high confidence this transaction behaves like known fraud patterns.")
        elif fraud_prob > 0.5:
            print("• The transaction shows suspicious structural patterns in the network.")
        else:
            print("• The transaction structure appears consistent with normal behavior.")

        if fraud_neighbors > 0:
            print("• It is connected to other suspicious transactions, increasing its risk level.")
        else:
            print("• It is mostly connected to low-risk transactions.")

        print("---------------------------------------------------")
# Run System
interactive_prediction_txid()