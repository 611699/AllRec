import json
import os
import warnings
from queue import Queue
from typing import Optional

import numpy as np
from k_means_constrained import KMeansConstrained
from sklearn.cluster import KMeans


def build_hierarchical_clustering_tree(
    item_emb_path: str,
    output_file_path: str,
    vocab_size: int = 8,
    is_balanced: Optional[bool] = True,
    readable_json_max_elements: Optional[int] = 1_000_000,
) -> None:
    """Build SEATER balanced k-ary tree identifiers from item embeddings."""
    warnings.filterwarnings("ignore")

    all_item_emb = np.load(item_emb_path)
    num_items = all_item_emb.shape[0]

    start_token = num_items
    end_token = num_items + 1
    pad_token = num_items + 2

    all_items = np.arange(start=1, stop=num_items, step=1, dtype=np.int64)
    index_ids, item_ids = hierarchical_clustering(
        all_items, all_item_emb, vocab_size, bool(is_balanced)
    )

    builder = TreeBuilder(start_token, num_items)
    tree_node_index_ls = []
    for index, item in zip(index_ids, item_ids):
        tree_node_index_ls.append(builder.add(index, item))

    max_len = max(len(i) for i in tree_node_index_ls)
    item_id_to_tree_index_id = np.ones((num_items, max_len), dtype=np.int64) * pad_token
    for item_id, tree_node_index in zip(item_ids, tree_node_index_ls):
        item_id_to_tree_index_id[item_id][: len(tree_node_index)] = tree_node_index

    # Official SEATER removes the final EOS column for balanced trees.
    item_id_to_tree_index_id = item_id_to_tree_index_id[:, :-1]

    root = builder.build()
    tree_nodes, allowed_next_tokens_ls = level_order_traversal(root)
    num_tree_rows = max(max(tree_nodes), num_items + 2) + 1
    tree_node_allowed_next_tokens = (
        np.ones((num_tree_rows, vocab_size), dtype=np.int64) * pad_token
    )

    for tree_node_id, next_tokens in zip(tree_nodes, allowed_next_tokens_ls):
        if len(next_tokens) > vocab_size:
            raise ValueError(
                f"Tree node {tree_node_id} has {len(next_tokens)} children, "
                f"exceeding branch num {vocab_size}."
            )
        if len(next_tokens) > 0:
            tree_node_allowed_next_tokens[tree_node_id][: len(next_tokens)] = next_tokens
        else:
            tree_node_allowed_next_tokens[tree_node_id][0] = end_token

    tree_node_allowed_next_tokens[num_items + 1][0] = end_token
    tree_node_allowed_next_tokens[num_items + 1][1:] = [pad_token] * (vocab_size - 1)
    tree_node_allowed_next_tokens[num_items + 2][0] = end_token
    tree_node_allowed_next_tokens[num_items + 2][1:] = [pad_token] * (vocab_size - 1)

    os.makedirs(output_file_path, exist_ok=True)
    np.save(
        os.path.join(output_file_path, "itemID_2_tree_indexID.npy"),
        item_id_to_tree_index_id,
        allow_pickle=True,
    )
    np.save(
        os.path.join(output_file_path, "tree_node_allowed_next_tokens.npy"),
        tree_node_allowed_next_tokens,
        allow_pickle=True,
    )
    save_readable_tree_cache(
        output_file_path=output_file_path,
        item_id_to_tree_index_id=item_id_to_tree_index_id,
        tree_node_allowed_next_tokens=tree_node_allowed_next_tokens,
        max_json_elements=readable_json_max_elements,
    )


def save_readable_tree_cache(
    output_file_path: str,
    item_id_to_tree_index_id: np.ndarray,
    tree_node_allowed_next_tokens: np.ndarray,
    max_json_elements: Optional[int] = 1_000_000,
) -> None:
    if max_json_elements is None or int(max_json_elements) <= 0:
        return

    max_json_elements = int(max_json_elements)
    num_items = int(item_id_to_tree_index_id.shape[0])
    special_tokens = {
        "start_token": num_items,
        "end_token": num_items + 1,
        "pad_token": num_items + 2,
    }
    array_specs = [
        (
            "itemID_2_tree_indexID.json",
            "item_id_to_tree_index_id",
            item_id_to_tree_index_id,
        ),
        (
            "tree_node_allowed_next_tokens.json",
            "tree_node_allowed_next_tokens",
            tree_node_allowed_next_tokens,
        ),
    ]
    for filename, key, array in array_specs:
        if array.size <= max_json_elements:
            _save_array_json(
                path=os.path.join(output_file_path, filename),
                key=key,
                array=array,
                special_tokens=special_tokens,
                max_json_elements=max_json_elements,
            )

    if tree_node_allowed_next_tokens.size <= max_json_elements:
        _save_allowed_next_tokens_readable_json(
            path=os.path.join(output_file_path, "tree_allowed_next_tokens_readable.json"),
            tree_node_allowed_next_tokens=tree_node_allowed_next_tokens,
            special_tokens=special_tokens,
            max_json_elements=max_json_elements,
        )


def _save_array_json(
    path: str,
    key: str,
    array: np.ndarray,
    special_tokens: dict,
    max_json_elements: int,
) -> None:
    payload = {
        "shape": [int(i) for i in array.shape],
        "dtype": str(array.dtype),
        "num_elements": int(array.size),
        "max_json_elements": int(max_json_elements),
        "special_tokens": special_tokens,
        key: array.tolist(),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _save_allowed_next_tokens_readable_json(
    path: str,
    tree_node_allowed_next_tokens: np.ndarray,
    special_tokens: dict,
    max_json_elements: int,
) -> None:
    pad_token = special_tokens["pad_token"]
    rows = []
    for node_id, row in enumerate(tree_node_allowed_next_tokens):
        allowed_next_tokens = [int(token) for token in row if int(token) != pad_token]
        rows.append(
            {
                "node_id": int(node_id),
                "allowed_next_tokens": allowed_next_tokens,
            }
        )
    payload = {
        "shape": [int(i) for i in tree_node_allowed_next_tokens.shape],
        "dtype": str(tree_node_allowed_next_tokens.dtype),
        "num_elements": int(tree_node_allowed_next_tokens.size),
        "max_json_elements": int(max_json_elements),
        "special_tokens": special_tokens,
        "nodes": rows,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def cluster(input_items: np.ndarray, item_emb_matrix: np.ndarray, k: int, is_balanced: bool):
    x = item_emb_matrix[input_items]

    if is_balanced:
        min_size_per_cluster = x.shape[0] // k
        kmeans = KMeansConstrained(
            n_clusters=k,
            random_state=0,
            n_jobs=-2,
            size_min=min_size_per_cluster,
            size_max=min_size_per_cluster + 1,
        ).fit(x)
        cluster_labels = kmeans.labels_
        if len(np.unique(cluster_labels)) != k:
            raise ValueError("Constrained k-means produced fewer clusters than requested.")
        return [input_items[cluster_labels == i] for i in range(k)]

    kmeans = KMeans(n_clusters=k, random_state=0, n_init="auto").fit(x)
    cluster_labels = kmeans.labels_
    if len(np.unique(cluster_labels)) < (k // 2):
        chunk_size = len(input_items) // k
        results = []
        for i in range(k):
            start = i * chunk_size
            end = start + chunk_size
            if i == k - 1:
                end = len(input_items)
            results.append(input_items[start:end])
        return results
    return [input_items[cluster_labels == i] for i in range(k)]


def hierarchical_clustering(items: np.ndarray, item_emb_matrix: np.ndarray, k: int, is_balanced: bool):
    index_ids = []
    new_items = []

    cluster_items = cluster(items, item_emb_matrix, k, is_balanced)
    for i in range(k):
        current = [str(i)] * len(cluster_items[i])
        if len(cluster_items[i]) > k:
            rest_index_ids, rest_new_items = hierarchical_clustering(
                cluster_items[i], item_emb_matrix, k, is_balanced
            )
        else:
            if len(cluster_items[i]) == 1:
                rest_index_ids = [None]
            else:
                rest_index_ids = [str(j) for j in range(len(cluster_items[i]))]
            rest_new_items = cluster_items[i]

        cluster_index_ids = [
            " ".join([current[j], rest_index_ids[j]])
            if rest_index_ids[j] is not None
            else current[j]
            for j in range(len(current))
        ]
        index_ids.extend(cluster_index_ids)
        new_items.extend(rest_new_items)

    return index_ids, new_items


class Node:
    def __init__(self, token_id, node_id) -> None:
        self.token_id = int(token_id)
        self.node_id = int(node_id)
        self.children = {}


class TreeBuilder:
    def __init__(self, start_token, num_item) -> None:
        self.root = Node(start_token, num_item)
        self.tree_node_step = num_item + 3
        self.end_token = num_item + 1

    def build(self) -> Node:
        return self.root

    def add(self, seq, item_id):
        index_id_ls = []
        cur = self.root
        index_id_ls.append(cur.node_id)
        seq = [int(s) for s in seq.split(" ")]
        for tok in seq[:-1]:
            if tok not in cur.children:
                cur.children[tok] = Node(tok, self.tree_node_step)
                self.tree_node_step += 1
            index_id_ls.append(cur.children[tok].node_id)
            cur = cur.children[tok]

        if seq[-1] in cur.children:
            raise ValueError("Duplicated tree leaf while building SEATER identifiers.")
        cur.children[seq[-1]] = Node(seq[-1], item_id)
        index_id_ls.append(item_id)
        index_id_ls.append(self.end_token)
        return index_id_ls


def level_order_traversal(root):
    if not root:
        return [], []
    q = Queue()
    q.put(root)
    res = []
    res_children = []
    while not q.empty():
        node = q.get()
        res.append(node.node_id)
        cur_children = []
        for child_node in node.children.values():
            q.put(child_node)
            cur_children.append(child_node.node_id)
        res_children.append(cur_children)
    return res, res_children
