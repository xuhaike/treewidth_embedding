# Tree Node Embedding for Ancestor Prediction

Learn dual embeddings `A(u)` and `B(v)` for tree nodes such that the inner product `<A(u), B(v)> > 0` if and only if `u` is a descendant of `v`.

This repo also includes a separator-based recursive embedding baseline for DAGs/graphs using Metis/KaHIP partitioning and vertex-separator refinement.

## Overview

This project trains node embeddings on tree structures using contrastive learning. For each node, we learn two embeddings:
- **A(u)**: Query embedding (used when the node is a potential descendant)
- **B(v)**: Key embedding (used when the node is a potential ancestor)

The model learns to produce positive inner products for true ancestor-descendant pairs and negative inner products for non-related pairs.

### Key Features

- **In-batch negatives**: Efficient contrastive learning using only pairs within each batch
- **Multi-positive targets**: Automatically detects all true ancestor relationships within a batch
- **Soft cross-entropy loss**: Distributes probability mass across all positive pairs
- **Adaptive learning rate**: `ReduceLROnPlateau` scheduler that reduces LR when validation accuracy plateaus
- **Optimal threshold search**: Finds the best decision threshold for binary classification

## Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (optional, but recommended)

### Using uv (Recommended)

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv
uv pip install torch numpy
```

### Using pip

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install torch numpy
```

## Usage

### 1. Generate Tree Data

First, generate a random tree and node pairs for training:

```bash
uv run python generate_tree_data.py
```

This creates:
- `data/tree.json`: Tree structure (adjacency list and parent pointers)
- `data/train.json`: Training pairs with labels
- `data/val.json`: Validation pairs with labels

### 2. Train Embeddings

```bash
uv run python train_embeddings.py \
    --dim 64 \
    --epochs 200 \
    --lr 0.01 \
    --batch-size 32 \
    --temperature 1.0
```

Or use the provided script:

```bash
./run.sh
```

### 3. Separator-Based Recursive Embedding (Baseline)

The file `prashant_handcrafted.py` implements a recursive separator embedding:
- Partition the graph into two parts using a fast edge-cut solver (PyMetis or KaHIP).
- Convert the edge cut into a minimum vertex separator.
- Recursively embed each side and concatenate separator features.
- Repeat partitioning multiple times and keep the smallest vertex separator.

KaHIP is optional. If installed, the KaHIP oracle runs 5 trials of `kaffpa` and keeps the smallest refined vertex separator.

Run:

```bash
uv run python prashant_handcrafted.py
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dim` | 16 | Embedding dimension |
| `--epochs` | 200 | Number of training epochs |
| `--lr` | 0.01 | Initial learning rate |
| `--batch-size` | 32 | Batch size for training |
| `--temperature` | 1.0 | Softmax temperature |
| `--init-scale` | 0.1 | Initialization scale for embeddings |
| `--seed` | 42 | Random seed |
| `--data-dir` | data | Directory containing data files |
| `--scheduler-patience` | 10 | Epochs to wait before reducing LR |
| `--scheduler-factor` | 0.5 | Factor to reduce LR by |
| `--min-lr` | 1e-6 | Minimum learning rate |

## Separator Embedding Details

- **Oracle 1**: `separator_metis_vc` uses PyMetis `part_graph` edge cuts, then refines to a vertex separator.
- **Oracle 2**: `separator_kahip_vc` runs KaHIP `kaffpa`, refines to a vertex separator, and repeats 5 times to keep the smallest separator (ties broken by smaller edge cut).
- **Disconnected graphs**: split into balanced components without a separator.

## Method

### Loss Function

For each batch of positive pairs `{(u_i, v_i)}`:

1. Compute query embeddings: `A(u_i)` for all `u` in batch
2. Compute key embeddings: `B(v_j)` for all `v` in batch
3. Compute logits matrix: `logits[i,j] = <A(u_i), B(v_j)> / T`
4. Build multi-hot targets: `target[i,j] = 1` if `v_j` is any ancestor of `u_i`
5. Normalize targets per row and compute soft cross-entropy loss

### Evaluation

Binary classification metrics computed with optimal threshold:
- **Accuracy**: Fraction of correctly classified pairs
- **Precision**: True positives / Predicted positives
- **Recall**: True positives / Actual positives
- **F1 Score**: Harmonic mean of precision and recall

## Output

After training:
- `data/best_model.pt`: Best model weights (by validation accuracy)
- `data/config.json`: Training configuration and final metrics

## Project Structure

```
treewidth_embedding/
├── generate_tree_data.py   # Generate random trees and node pairs
├── train_embeddings.py     # Train dual embeddings
├── run.sh                  # Training script with default parameters
├── data/
│   ├── tree.json           # Tree structure
│   ├── train.json          # Training pairs
│   ├── val.json            # Validation pairs
│   ├── best_model.pt       # Trained model
│   └── config.json         # Training config
└── README.md
```

## Example Output

```
Using device: cuda
Loading data...
  Train: 4000 positive pairs (for contrastive loss)
  Val: 2000 pairs (1000 positive, 1000 negative)
  Nodes: 100

Creating model with dim=64...
  Parameters: 12,800 (12K)

Training for 200 epochs with lr=0.01, T=1.0...
LR scheduler: ReduceLROnPlateau (patience=10, factor=0.5)
-------------------------------------------------------------------------------------
Epoch    1/200 | Train Loss: 3.4657 | Val Acc: 0.8520 | Val F1: 0.8234 | Thresh: -0.12 | LR: 1.00e-02
Epoch   11/200 | Train Loss: 2.1543 | Val Acc: 0.9150 | Val F1: 0.9012 | Thresh: 0.05 | LR: 1.00e-02
...
-------------------------------------------------------------------------------------

Final evaluation (with optimal threshold):
  Train - Acc: 0.9823, F1: 0.9801, Prec: 0.9756, Rec: 0.9847, Thresh: 0.142
  Val   - Acc: 0.9650, F1: 0.9589, Prec: 0.9512, Rec: 0.9668, Thresh: 0.089
```

## Separator Baseline Results (KaHIP+VC)

```
WordNet:  82,115 nodes, 75,850 edges | dim=152 | time=393.71s | Binary Acc=100.0% | Recall@k=100.0%
Cora:     2,708 nodes, 5,429 edges  | dim=192 | time=16.19s  | Binary Acc=100.0% | Recall@k=100.0%
GO:       24,548 nodes, 41,725 edges | dim=492 | time=149.07s | Binary Acc=100.0% | Recall@k=100.0%
```

## License

MIT
