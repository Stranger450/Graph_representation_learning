import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import numpy as np
from data_loader import setup_cora_dataset, get_balanced_evaluation_subset


class StandardGCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(StandardGCN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)


def train_and_evaluate_gcn():
    pyg_data, _, _ = setup_cora_dataset()
    eval_indices = get_balanced_evaluation_subset(pyg_data, nodes_per_class=35)


    num_nodes = pyg_data.num_nodes
    train_mask = torch.ones(num_nodes, dtype=torch.bool)
    train_mask[eval_indices] = False

    eval_mask = torch.zeros(num_nodes, dtype=torch.bool)
    eval_mask[eval_indices] = True

    num_features = pyg_data.num_features
    num_classes = len(np.unique(pyg_data.y.numpy()))

    model = StandardGCN(in_channels=num_features, hidden_channels=16, out_channels=num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    print("\nTraining GCN Baseline...")
    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        out = model(pyg_data.x, pyg_data.edge_index)
        loss = F.nll_loss(out[train_mask], pyg_data.y[train_mask])
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1:03d} | Train Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(pyg_data.x, pyg_data.edge_index)
        predictions = logits.argmax(dim=1)

        correct = predictions[eval_mask] == pyg_data.y[eval_mask]
        gcn_accuracy = int(correct.sum()) / int(eval_mask.sum())

    print(f"\n=== GCN Baseline Evaluation ===")
    print(f"Target Evaluation Nodes: {len(eval_indices)}")
    print(f"GCN Accuracy on Evaluation Subset: {gcn_accuracy * 100:.2f}%")

    gcn_results = {idx: int(predictions[idx]) for idx in eval_indices}
    return gcn_accuracy, gcn_results


if __name__ == "__main__":
    train_and_evaluate_gcn()