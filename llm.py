import requests
from tqdm import tqdm
from data_loader import setup_cora_dataset, get_balanced_evaluation_subset


def query_gemma(prompt, model_name="gemma3:4b"):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 20
        }
    }
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except Exception as e:
        return f"ERROR: {str(e)}"


def clean_llm_prediction(raw_response, label_names_list):
    cleaned = raw_response.replace(" ", "_").lower()
    for category in label_names_list:
        if category.lower() in cleaned:
            return category
    return None


def build_prompt(target_node, text_map, edge_index, hop_setting, label_names_list):
    from torch_geometric.utils import k_hop_subgraph

    categories_str = ", ".join(label_names_list)
    base_instruction = (
        f"Task: Classify the target academic paper into one of these exact categories:\n[{categories_str}]\n\n"
        f"Constraint: You must reply with ONLY the exact category string from the list above. Do not include any explanations.\n\n"
    )

    target_text = text_map[target_node]

    if hop_setting == 0:
        prompt = f"{base_instruction}Target Paper Text: \"{target_text}\"\n\nCategory:"

    elif hop_setting == 1:
        subset, _, _, _ = k_hop_subgraph(target_node, num_hops=1, edge_index=edge_index, relabel_nodes=False)
        neighbor_ids = [n.item() for n in subset if n.item() != target_node]

        neighbor_text_block = ""
        for idx, n_id in enumerate(neighbor_ids[:4]):  # Keep context window tidy by sampling up to 4 neighbors
            neighbor_text_block += f"- Linked Neighbor Paper {idx + 1}: \"{text_map[n_id]}\"\n"

        prompt = (
            f"{base_instruction}"
            f"Target Paper Text: \"{target_text}\"\n\n"
            f"This paper is interconnected with the following neighbor papers:\n{neighbor_text_block}\n"
            f"Category:"
        )

    elif hop_setting == 2:
        subset, edge_index_sub, _, _ = k_hop_subgraph(target_node, num_hops=2, edge_index=edge_index,
                                                      relabel_nodes=False)

        topology_str = ""
        src_nodes = edge_index_sub[0].tolist()
        dst_nodes = edge_index_sub[1].tolist()
        seen_edges = set()
        for src, dst in zip(src_nodes, dst_nodes):
            if len(seen_edges) >= 15: break
            edge_tuple = tuple(sorted((src, dst)))
            if edge_tuple not in seen_edges:
                seen_edges.add(edge_tuple)
                topology_str += f"Paper_{src} <---> Paper_{dst}\n"

        prompt = (
            f"{base_instruction}"
            f"Target Paper ID: Paper_{target_node}\n"
            f"Target Paper Text: \"{target_text}\"\n\n"
            f"Here is a map of the local 2-hop topological network structure surrounding this paper:\n"
            f"{topology_str}\n"
            f"Utilizing both the node text and its position within this network map, classify Paper_{target_node}.\n"
            f"Category:"
        )

    return prompt


def evaluate_llm():
    pyg_data, text_map, idx_to_label = setup_cora_dataset()
    eval_indices = get_balanced_evaluation_subset(pyg_data, nodes_per_class=35)

    label_names_list = [idx_to_label[i] for i in sorted(idx_to_label.keys())]

    results_summary = {0: 0, 1: 0, 2: 0}

    for hop in [0, 1, 2]:
        print(f"\n--- Starting Gemma 3 Evaluation for Hop Setting: {hop} ---")
        correct_predictions = 0
        invalid_parses = 0

        for node_idx in tqdm(eval_indices):
            node_idx = int(node_idx)
            true_label_idx = pyg_data.y[node_idx].item()
            true_label_name = idx_to_label[true_label_idx]

            prompt = build_prompt(node_idx, text_map, pyg_data.edge_index, hop, label_names_list)
            raw_reply = query_gemma(prompt)
            predicted_label = clean_llm_prediction(raw_reply, label_names_list)

            if predicted_label == true_label_name:
                correct_predictions += 1
            elif predicted_label is None:
                invalid_parses += 1

        total_eval_nodes = len(eval_indices)
        accuracy = (correct_predictions / total_eval_nodes) * 100
        results_summary[hop] = accuracy

        print(
            f"Hop {hop} Complete! Accuracy: {accuracy:.2f}% | Formatting Failures: {invalid_parses}/{total_eval_nodes}")

    print("\n=== FINAL EXPERIMENTAL SUMMARY ===")
    for hop, acc in results_summary.items():
        print(f"Gemma 3 (Hop-{hop} Structure Context): {acc:.2f}%")


if __name__ == "__main__":
    evaluate_llm()