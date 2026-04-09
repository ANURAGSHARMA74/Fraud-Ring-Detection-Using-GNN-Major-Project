import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
import os
import json

data, tx_id_map = torch.load("C:/Users/Abhay Patial/Downloads/major project under work/graph_data.pt", weights_only=False)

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

models = {
    "GCN": GCN(data.num_features),
    "GraphSAGE": GraphSAGE(data.num_features),
    "GAT": GAT(data.num_features)
}

results = {}
for name, model in models.items():
    model_path = f"C:/Users/Abhay Patial/Downloads/major project under work/saved_models/{name}.pth"
    if not os.path.exists(model_path):
        continue
        
    model.load_state_dict(torch.load(model_path))
    model.eval()

    with torch.no_grad():
        out = model(data.x, data.edge_index)
        prob = F.softmax(out, dim=1)[:, 1]
        preds = out.argmax(dim=1)

    y_true = data.y[data.test_mask].cpu().numpy()
    y_prob = prob[data.test_mask].cpu().numpy()
    y_pred = preds[data.test_mask].cpu().numpy()

    try:
        auc = roc_auc_score(y_true, y_prob)
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        
        results[name] = {
            "Accuracy": round(acc * 100, 2),
            "AUC-ROC": round(float(auc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4)
        }
    except Exception as e:
        results[name] = {"error": str(e)}

with open('eval_metrics.json', 'w') as f:
    json.dump(results, f, indent=4)
print("done writing eval_metrics.json")
