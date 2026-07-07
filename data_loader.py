import os
import urllib.request
import pandas as pd
import torch
from torch_geometric.data import Data


def setup_cora_dataset(data_dir="./cora_data"):

    os.makedirs(data_dir, exist_ok=True)

    base_url = "https://raw.githubusercontent.com/stsfaroz/Graph-Convolutional-Networks-with-Cora-Dataset/main/cora/"
    files = ["cora.content", "cora.cites"]

    for f in files:
        file_path = os.path.join(data_dir, f)
        if not os.path.exists(file_path):
            print(f"Downloading {f}...")
            urllib.request.urlretrieve(base_url + f, file_path)

    print("Files downloaded successfully. Processing dataset structures...")

    raw_content = pd.read_csv(os.path.join(data_dir, "cora.content"), sep='\t', header=None)

    node_ids = raw_content[0].tolist()
    labels_text = raw_content.iloc[:, -1].tolist()

    unique_labels = sorted(list(set(labels_text)))
    label_to_idx = {label: i for i, label in enumerate(unique_labels)}
    idx_to_label = {i: label for label, i in label_to_idx.items()}
    labels_int = [label_to_idx[l] for l in labels_text]

    paper_id_to_idx = {int(pid): idx for idx, pid in enumerate(node_ids)}

    features_matrix = torch.tensor(raw_content.iloc[:, 1:-1].values, dtype=torch.float32)
    labels_tensor = torch.tensor(labels_int, dtype=torch.long)


    raw_edges = pd.read_csv(os.path.join(data_dir, "cora.cites"), sep='\t', header=None)

    edge_list = []
    for _, row in raw_edges.iterrows():
        src_raw, dst_raw = int(row[0]), int(row[1])
        if src_raw in paper_id_to_idx and dst_raw in paper_id_to_idx:
            edge_list.append([paper_id_to_idx[src_raw], paper_id_to_idx[dst_raw]])
            edge_list.append([paper_id_to_idx[dst_raw], paper_id_to_idx[src_raw]])

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

    pyg_data = Data(x=features_matrix, edge_index=edge_index, y=labels_tensor)


    print("Generating natural language corpus dictionary for Gemma...")
    node_text_map = {}
    for i, idx in enumerate(node_ids):
        active_word_indices = [w_idx for w_idx, val in enumerate(raw_content.iloc[i, 1:-1]) if val == 1]
        mock_abstract = f"This research study covers key concepts related to computer science vocabulary tags: " \
                        f"{', '.join(['keyword_' + str(w) for w in active_word_indices[:15]])}."
        node_text_map[i] = mock_abstract

    print(f"Dataset completely set up! Total verified papers: {pyg_data.num_nodes}")
    return pyg_data, node_text_map, idx_to_label


import numpy as np


def get_balanced_evaluation_subset(pyg_data, nodes_per_class=35):
    np.random.seed(42)
    labels = pyg_data.y.numpy()
    unique_classes = np.unique(labels)

    eval_indices = []

    for c in unique_classes:
        class_indices = np.where(labels == c)[0]
        selected = np.random.choice(class_indices, size=nodes_per_class, replace=False)
        eval_indices.extend(selected)

    print(f"Created a balanced evaluation subset of {len(eval_indices)} nodes.")
    print(f"({nodes_per_class} nodes for each of the {len(unique_classes)} classes).")

    return sorted(eval_indices)



if __name__ == "__main__":
    data, text_map, label_names = setup_cora_dataset()
    print("Sample paper text for node 0:\n", text_map[0])
    print("True category index mapped back to text label:", label_names[data.y[0].item()])
    eval_nodes = get_balanced_evaluation_subset(data, nodes_per_class=35)
