"""
Generate random tree data with descendant labels for training.

This script creates:
1. A random tree with n nodes
2. Node pairs (u, v) with labels indicating whether u is a descendant of v
3. Training and validation splits
"""

import random
import json
import numpy as np
from collections import defaultdict
from typing import List, Tuple, Dict, Set


def generate_random_tree(n: int, seed: int = None) -> Dict[int, List[int]]:
    """
    Generate a random tree with n nodes using Prufer sequence method.

    Args:
        n: Number of nodes (labeled 0 to n-1)
        seed: Random seed for reproducibility

    Returns:
        Adjacency list representation of the tree (directed, parent -> children)
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if n == 1:
        return {0: []}

    # Generate random Prufer sequence
    prufer = [random.randint(0, n - 1) for _ in range(n - 2)]

    # Convert Prufer sequence to tree edges
    degree = [1] * n
    for node in prufer:
        degree[node] += 1

    edges = []
    prufer_set = list(prufer)

    for node in prufer_set:
        for i in range(n):
            if degree[i] == 1:
                edges.append((node, i))
                degree[node] -= 1
                degree[i] -= 1
                break

    # Add the last edge
    last_edge = [i for i in range(n) if degree[i] == 1]
    if len(last_edge) == 2:
        edges.append((last_edge[0], last_edge[1]))

    # Convert to rooted tree (root = node 0)
    # Build undirected adjacency list first
    adj_undirected = defaultdict(list)
    for u, v in edges:
        adj_undirected[u].append(v)
        adj_undirected[v].append(u)

    # BFS to create directed tree from root
    root = 0
    adj_directed = defaultdict(list)
    visited = {root}
    queue = [root]
    parent = {root: -1}

    while queue:
        node = queue.pop(0)
        for neighbor in adj_undirected[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                adj_directed[node].append(neighbor)
                parent[neighbor] = node
                queue.append(neighbor)

    return dict(adj_directed), parent


def compute_descendants(adj: Dict[int, List[int]], n: int) -> Dict[int, Set[int]]:
    """
    Compute the set of descendants for each node.

    Args:
        adj: Adjacency list (parent -> children)
        n: Number of nodes

    Returns:
        Dictionary mapping each node to its set of descendants
    """
    descendants = {i: set() for i in range(n)}

    # DFS to compute descendants
    def dfs(node: int) -> Set[int]:
        desc = set()
        for child in adj.get(node, []):
            desc.add(child)
            desc.update(dfs(child))
        descendants[node] = desc
        return desc

    dfs(0)  # Start from root
    return descendants


def generate_node_pairs(
    n: int,
    descendants: Dict[int, Set[int]],
    num_pairs: int,
    seed: int = None
) -> List[Tuple[int, int, int]]:
    """
    Generate random node pairs with descendant labels.

    Args:
        n: Number of nodes
        descendants: Descendant sets for each node
        num_pairs: Number of pairs to generate
        seed: Random seed

    Returns:
        List of (u, v, label) where label=1 if u is descendant of v, else 0
    """
    if seed is not None:
        random.seed(seed)

    pairs = []
    seen = set()

    # Generate balanced dataset (roughly equal positive and negative examples)
    # First, collect all positive pairs
    positive_pairs = []
    for v in range(n):
        for u in descendants[v]:
            positive_pairs.append((u, v))

    # Sample from positive pairs
    num_positive = min(len(positive_pairs), num_pairs // 2)
    sampled_positive = random.sample(positive_pairs, num_positive)

    for u, v in sampled_positive:
        pairs.append((u, v, 1))
        seen.add((u, v))

    # Generate negative pairs
    num_negative = num_pairs - num_positive
    attempts = 0
    max_attempts = num_negative * 10

    while len(pairs) < num_pairs and attempts < max_attempts:
        u = random.randint(0, n - 1)
        v = random.randint(0, n - 1)

        if u != v and (u, v) not in seen:
            # Check if u is NOT a descendant of v
            if u not in descendants[v]:
                pairs.append((u, v, 0))
                seen.add((u, v))

        attempts += 1

    # Shuffle pairs
    random.shuffle(pairs)
    return pairs


def split_data(
    pairs: List[Tuple[int, int, int]],
    train_ratio: float = 0.8,
    seed: int = None
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    """
    Split data into training and validation sets.

    Args:
        pairs: List of (u, v, label) tuples
        train_ratio: Fraction of data for training
        seed: Random seed

    Returns:
        (train_pairs, val_pairs)
    """
    if seed is not None:
        random.seed(seed)

    pairs_copy = pairs.copy()
    random.shuffle(pairs_copy)

    split_idx = int(len(pairs_copy) * train_ratio)
    return pairs_copy[:split_idx], pairs_copy[split_idx:]


def save_data(
    adj: Dict[int, List[int]],
    parent: Dict[int, int],
    train_pairs: List[Tuple[int, int, int]],
    val_pairs: List[Tuple[int, int, int]],
    n: int,
    output_dir: str = "data"
):
    """Save generated data to files."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    # Save tree structure
    tree_data = {
        "n_nodes": n,
        "root": 0,
        "adjacency_list": {str(k): v for k, v in adj.items()},
        "parent": {str(k): v for k, v in parent.items()}
    }

    with open(os.path.join(output_dir, "tree.json"), "w") as f:
        json.dump(tree_data, f, indent=2)

    # Save training data
    train_data = {
        "pairs": train_pairs,
        "n_samples": len(train_pairs),
        "n_positive": sum(1 for _, _, label in train_pairs if label == 1),
        "n_negative": sum(1 for _, _, label in train_pairs if label == 0)
    }

    with open(os.path.join(output_dir, "train.json"), "w") as f:
        json.dump(train_data, f, indent=2)

    # Save validation data
    val_data = {
        "pairs": val_pairs,
        "n_samples": len(val_pairs),
        "n_positive": sum(1 for _, _, label in val_pairs if label == 1),
        "n_negative": sum(1 for _, _, label in val_pairs if label == 0)
    }

    with open(os.path.join(output_dir, "val.json"), "w") as f:
        json.dump(val_data, f, indent=2)

    print(f"Data saved to {output_dir}/")
    print(f"  - tree.json: Tree structure with {n} nodes")
    print(f"  - train.json: {len(train_pairs)} training pairs "
          f"({train_data['n_positive']} positive, {train_data['n_negative']} negative)")
    print(f"  - val.json: {len(val_pairs)} validation pairs "
          f"({val_data['n_positive']} positive, {val_data['n_negative']} negative)")


def main():
    # Configuration
    N_NODES = 1000
    NUM_PAIRS = 10000  # Total number of pairs to generate
    TRAIN_RATIO = 0.8
    SEED = 42

    print(f"Generating random tree with {N_NODES} nodes...")
    adj, parent = generate_random_tree(N_NODES, seed=SEED)

    print("Computing descendant relationships...")
    descendants = compute_descendants(adj, N_NODES)

    # Print some statistics about the tree
    depths = {}
    def compute_depth(node, depth):
        depths[node] = depth
        for child in adj.get(node, []):
            compute_depth(child, depth + 1)
    compute_depth(0, 0)

    max_depth = max(depths.values())
    avg_depth = sum(depths.values()) / len(depths)
    total_desc_pairs = sum(len(d) for d in descendants.values())

    print(f"\nTree statistics:")
    print(f"  - Max depth: {max_depth}")
    print(f"  - Avg depth: {avg_depth:.2f}")
    print(f"  - Total descendant pairs: {total_desc_pairs}")

    print(f"\nGenerating {NUM_PAIRS} node pairs...")
    pairs = generate_node_pairs(N_NODES, descendants, NUM_PAIRS, seed=SEED + 1)

    print("Splitting into train/val sets...")
    train_pairs, val_pairs = split_data(pairs, TRAIN_RATIO, seed=SEED + 2)

    # Save data
    save_data(adj, parent, train_pairs, val_pairs, N_NODES)

    print("\nDone!")


if __name__ == "__main__":
    main()
