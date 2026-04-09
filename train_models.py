import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from sklearn.model_selection import train_test_split
from collections import Counter
import numpy as np
import os

os.makedirs("saved_models", exist_ok=True)

# ================= LOAD + PROCESS =================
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

# ================= GRAPH =================
edge_list = []
for _, row in edges_df.iterrows():
    if row[0] in tx_id_map and row[1] in tx_id_map:
        edge_list.append([tx_id_map[row[0]], tx_id_map[row[1]]])

edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

data = Data(x=x_tensor, edge_index=edge_index, y=y_tensor)

train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y)

data.train_mask = torch.zeros(len(y), dtype=torch.bool)
data.test_mask = torch.zeros(len(y), dtype=torch.bool)
data.train_mask[train_idx] = True
data.test_mask[test_idx] = True

# Save graph
torch.save((data, tx_id_map), "graph_data.pt")

# ================= MODELS =================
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

def train_model(model, data):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    counts = Counter(data.y.tolist())
    weights = torch.tensor([1/counts[0], 1/counts[1]], dtype=torch.float)

    for epoch in range(200):
        model.train()
        optimizer.zero_grad()

        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask], weight=weights)

        loss.backward()
        optimizer.step()

        if epoch % 50 == 0:
            print(epoch, loss.item())

    return model

models = {
    "GCN": GCN(data.num_features),
    "GraphSAGE": GraphSAGE(data.num_features),
    "GAT": GAT(data.num_features)
}

for name, model in models.items():
    print(f"Training {name}...")
    trained = train_model(model, data)
    torch.save(trained.state_dict(), f"saved_models/{name}.pth")

print("✅ All models trained & saved!")