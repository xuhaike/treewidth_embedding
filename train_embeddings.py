"""
Train dual embeddings A(u) and B(v) such that <A(u), B(v)> > 0 iff u is a descendant of v.

Loss function:
L(θ_q, θ_x) = (1/N) * Σ CE(softmax(A(u) · B^T / T), target=v)

For each positive pair (u, v) where u is descendant of v:
- Compute scores: A(u) · B(all nodes)
- Apply softmax with temperature T
- Cross-entropy with target = v
"""

import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, List, Set, Dict
import argparse


def build_ancestor_sets(parent: Dict[int, int]) -> Dict[int, Set[int]]:
    """Build set of all ancestors for each node."""
    ancestors = {}
    for node in parent:
        node_ancestors = set()
        current = node
        while parent.get(current, -1) != -1:
            current = parent[current]
            node_ancestors.add(current)
        ancestors[node] = node_ancestors
    return ancestors


class DescendantDataset(Dataset):
    """Dataset for descendant prediction - only positive pairs."""

    def __init__(self, pairs: List[Tuple[int, int, int]], positive_only: bool = True):
        """
        Args:
            pairs: List of (u, v, label) tuples
            positive_only: If True, filter to only descendant pairs (label=1)
        """
        if positive_only:
            self.pairs = [(u, v) for u, v, label in pairs if label == 1]
        else:
            self.pairs = [(u, v, label) for u, v, label in pairs]
        self.positive_only = positive_only

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        if self.positive_only:
            u, v = self.pairs[idx]
            return torch.tensor(u), torch.tensor(v)
        else:
            u, v, label = self.pairs[idx]
            return torch.tensor(u), torch.tensor(v), torch.tensor(label, dtype=torch.float32)


class DescendantEmbedding(nn.Module):
    """
    Dual embedding model for descendant prediction.

    For each node u, we learn:
    - A(u): embedding used when u is the potential descendant (query)
    - B(u): embedding used when u is the potential ancestor (key)

    Prediction: softmax(A(u) · B^T / T)[v] = P(v is ancestor of u)
    """

    def __init__(self, n_nodes: int, dim: int, init_scale: float = 0.1):
        """
        Args:
            n_nodes: Number of nodes in the tree
            dim: Embedding dimension
            init_scale: Scale for random initialization
        """
        super().__init__()
        self.n_nodes = n_nodes
        self.dim = dim

        # Initialize A and B with random vectors
        self.A = nn.Embedding(n_nodes, dim)
        self.B = nn.Embedding(n_nodes, dim)

        # Random initialization
        nn.init.normal_(self.A.weight, mean=0, std=init_scale)
        nn.init.normal_(self.B.weight, mean=0, std=init_scale)

    def forward(self, u: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """
        Compute logits for all possible ancestors given descendant u.

        Args:
            u: Tensor of node indices (descendants), shape (batch,)
            temperature: Softmax temperature

        Returns:
            Logits of shape (batch, n_nodes) - scores for each node being ancestor
        """
        a_u = self.A(u)  # (batch, dim)
        B_all = self.B.weight  # (n_nodes, dim)
        logits = torch.matmul(a_u, B_all.T) / temperature  # (batch, n_nodes)
        return logits

    def forward_pair(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Compute inner product <A(u), B(v)> for a specific pair."""
        a_u = self.A(u)  # (batch, dim)
        b_v = self.B(v)  # (batch, dim)
        return (a_u * b_v).sum(dim=-1)  # (batch,)

    def predict(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Get probability predictions for specific pairs."""
        return torch.sigmoid(self.forward_pair(u, v))


def load_data(data_dir: str = "data") -> Tuple[List, List, int, Dict[int, Set[int]]]:
    """Load training and validation data."""
    with open(f"{data_dir}/tree.json", "r") as f:
        tree_data = json.load(f)
    n_nodes = tree_data["n_nodes"]

    # Build ancestor sets from parent dict
    parent = {int(k): v for k, v in tree_data["parent"].items()}
    ancestors = build_ancestor_sets(parent)

    with open(f"{data_dir}/train.json", "r") as f:
        train_data = json.load(f)
    train_pairs = [tuple(p) for p in train_data["pairs"]]

    with open(f"{data_dir}/val.json", "r") as f:
        val_data = json.load(f)
    val_pairs = [tuple(p) for p in val_data["pairs"]]

    return train_pairs, val_pairs, n_nodes, ancestors


# def evaluate(
#     model: DescendantEmbedding,
#     dataloader: DataLoader,
#     device: torch.device,
#     temperature: float = 1.0
# ) -> dict:
#     """Evaluate model on positive pairs using contrastive loss."""
#     model.eval()
#     total_loss = 0
#     correct_top1 = 0
#     correct_top5 = 0
#     total = 0

#     criterion = nn.CrossEntropyLoss()

#     with torch.no_grad():
#         for batch in dataloader:
#             u, v = batch[0].to(device), batch[1].to(device)

#             logits = model(u, temperature)  # (batch, n_nodes)
#             loss = criterion(logits, v)
#             total_loss += loss.item() * len(u)

#             # Top-1 accuracy: is the correct ancestor the highest scoring?
#             preds = logits.argmax(dim=-1)
#             correct_top1 += (preds == v).sum().item()

#             # Top-5 accuracy
#             top5 = logits.topk(5, dim=-1).indices
#             correct_top5 += (top5 == v.unsqueeze(-1)).any(dim=-1).sum().item()

#             total += len(u)

#     return {
#         "loss": total_loss / total,
#         "top1_accuracy": correct_top1 / total,
#         "top5_accuracy": correct_top5 / total,
#     }


def evaluate_binary(
    model: DescendantEmbedding,
    dataloader: DataLoader,
    device: torch.device,
    find_optimal_threshold: bool = True
) -> dict:
    """Evaluate binary classification on all pairs (positive and negative)."""
    model.eval()
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for u, v, labels in dataloader:
            u, v, labels = u.to(device), v.to(device), labels.to(device)
            scores = model.forward_pair(u, v)
            all_scores.append(scores.cpu())
            all_labels.append(labels.cpu())

    all_scores = torch.cat(all_scores)
    all_labels = torch.cat(all_labels)

    def compute_metrics(scores, labels, threshold):
        preds = (scores > threshold).float()
        correct = (preds == labels).sum().item()
        total = len(labels)
        true_pos = ((preds == 1) & (labels == 1)).sum().item()
        false_pos = ((preds == 1) & (labels == 0)).sum().item()
        false_neg = ((preds == 0) & (labels == 1)).sum().item()

        accuracy = correct / total
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}

    if find_optimal_threshold:
        # Try thresholds at unique score values
        unique_scores = torch.unique(all_scores).tolist()
        # Add some margin around scores and include 0
        thresholds = sorted(set([0.0] + unique_scores + [s - 0.01 for s in unique_scores]))

        best_f1 = -1
        best_threshold = 0.0
        best_metrics = None

        for thresh in thresholds:
            metrics = compute_metrics(all_scores, all_labels, thresh)
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_threshold = thresh
                best_metrics = metrics

        best_metrics["threshold"] = best_threshold
        return best_metrics
    else:
        metrics = compute_metrics(all_scores, all_labels, 0.0)
        metrics["threshold"] = 0.0
        return metrics


def train(
    model: DescendantEmbedding,
    train_loader: DataLoader,
    val_loader: DataLoader,
    ancestors: Dict[int, Set[int]],
    n_epochs: int,
    lr: float,
    temperature: float,
    device: torch.device,
    print_every: int = 10,
    scheduler_patience: int = 10,
    scheduler_factor: float = 0.5,
    min_lr: float = 1e-6
) -> dict:
    """Train the model with contrastive softmax cross-entropy loss."""
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',  # maximize validation accuracy
        factor=scheduler_factor,
        patience=scheduler_patience,
        min_lr=min_lr
    )

    history = {"train_loss": [], "val_accuracy": [], "val_f1": [], "lr": []}
    best_val_acc = 0

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0

        for u, v in train_loader:
            u, v = u.to(device), v.to(device)
            batch_size = u.size(0)

            optimizer.zero_grad()

            # In-batch negatives: compute scores only within the batch
            a_u = model.A(u)  # (batch, dim)
            b_v = model.B(v)  # (batch, dim)
            logits = torch.matmul(a_u, b_v.T) / temperature  # (batch, batch)

            # Build multi-hot targets: target[i,j] = 1 if v_j is ancestor of u_i
            u_list = u.cpu().tolist()
            v_list = v.cpu().tolist()
            targets = torch.zeros(batch_size, batch_size, device=device)
            for i, u_node in enumerate(u_list):
                for j, v_node in enumerate(v_list):
                    if v_node in ancestors.get(u_node, set()):
                        targets[i, j] = 1.0

            # Normalize targets to sum to 1 per row (soft cross-entropy)
            targets = targets / targets.sum(dim=1, keepdim=True).clamp(min=1e-8)

            # Cross-entropy with soft targets
            log_probs = torch.log_softmax(logits, dim=1)
            loss = -(targets * log_probs).sum(dim=1).mean()

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_loss / n_batches
        history["train_loss"].append(avg_train_loss)

        # Evaluate on validation set (binary: is <A(u),B(v)> > 0 correct?)
        val_metrics = evaluate_binary(model, val_loader, device)
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1"])

        # Step the learning rate scheduler based on validation accuracy
        current_lr = optimizer.param_groups[0]['lr']
        history["lr"].append(current_lr)
        scheduler.step(val_metrics["accuracy"])

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save(model.state_dict(), "data/best_model.pt")

        if (epoch + 1) % print_every == 1 or epoch == n_epochs - 1:
            print(f"Epoch {epoch + 1:4d}/{n_epochs} | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Acc: {val_metrics['accuracy']:.4f} | "
                  f"Val F1: {val_metrics['f1']:.4f} | "
                  f"Thresh: {val_metrics['threshold']:.2f} | "
                  f"LR: {current_lr:.2e}")

    return history


def main():
    parser = argparse.ArgumentParser(description="Train descendant embeddings")
    parser.add_argument("--dim", type=int, default=16, help="Embedding dimension")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature")
    parser.add_argument("--init-scale", type=float, default=0.1, help="Initialization scale")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory")
    parser.add_argument("--scheduler-patience", type=int, default=10, help="Epochs to wait before reducing LR")
    parser.add_argument("--scheduler-factor", type=float, default=0.5, help="Factor to reduce LR by")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Minimum learning rate")
    args = parser.parse_args()

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    print("Loading data...")
    train_pairs, val_pairs, n_nodes, ancestors = load_data(args.data_dir)

    # Count positive pairs for training
    train_positive = sum(1 for _, _, label in train_pairs if label == 1)
    val_positive = sum(1 for _, _, label in val_pairs if label == 1)
    val_negative = len(val_pairs) - val_positive

    print(f"  Train: {train_positive} positive pairs (for contrastive loss)")
    print(f"  Val: {len(val_pairs)} pairs ({val_positive} positive, {val_negative} negative)")
    print(f"  Nodes: {n_nodes}")

    # Create datasets and dataloaders
    # Training: only positive pairs (descendant relationships)
    train_dataset = DescendantDataset(train_pairs, positive_only=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    # Validation: both positive and negative pairs for binary evaluation
    val_dataset = DescendantDataset(val_pairs, positive_only=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Create model
    print(f"\nCreating model with dim={args.dim}...")
    model = DescendantEmbedding(n_nodes, args.dim, args.init_scale)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,} ({n_params // 1000}K)")

    # Train
    print(f"\nTraining for {args.epochs} epochs with lr={args.lr}, T={args.temperature}...")
    print(f"LR scheduler: ReduceLROnPlateau (patience={args.scheduler_patience}, factor={args.scheduler_factor})")
    print("-" * 85)
    history = train(model, train_loader, val_loader, ancestors, args.epochs, args.lr,
                    args.temperature, device, scheduler_patience=args.scheduler_patience,
                    scheduler_factor=args.scheduler_factor, min_lr=args.min_lr)

    # Final evaluation
    print("-" * 85)
    print("\nFinal evaluation (with optimal threshold):")
    model.load_state_dict(torch.load("data/best_model.pt", weights_only=True))

    # Create train loader with labels for evaluation
    train_eval_dataset = DescendantDataset(train_pairs, positive_only=False)
    train_eval_loader = DataLoader(train_eval_dataset, batch_size=args.batch_size, shuffle=False)

    train_metrics = evaluate_binary(model, train_eval_loader, device)
    val_metrics = evaluate_binary(model, val_loader, device)

    print(f"  Train - Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1']:.4f}, "
          f"Prec: {train_metrics['precision']:.4f}, Rec: {train_metrics['recall']:.4f}, "
          f"Thresh: {train_metrics['threshold']:.3f}")
    print(f"  Val   - Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}, "
          f"Prec: {val_metrics['precision']:.4f}, Rec: {val_metrics['recall']:.4f}, "
          f"Thresh: {val_metrics['threshold']:.3f}")

    # Save final model and config
    config = {
        "n_nodes": n_nodes,
        "dim": args.dim,
        "temperature": args.temperature,
        "init_scale": args.init_scale,
        "train_accuracy": train_metrics["accuracy"],
        "train_f1": train_metrics["f1"],
        "train_threshold": train_metrics["threshold"],
        "val_accuracy": val_metrics["accuracy"],
        "val_f1": val_metrics["f1"],
        "val_threshold": val_metrics["threshold"]
    }
    with open("data/config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nModel saved to data/best_model.pt")
    print(f"Config saved to data/config.json")


if __name__ == "__main__":
    main()
