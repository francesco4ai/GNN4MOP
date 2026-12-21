"""Helpers for molecular odor prediction with Graph Neural Networks.

- Featurization: SMILES string -> DGL graph (atoms are nodes, bonds are edges)
- MoleculeDataset: (graph, labels) pairs for the DGL GraphDataLoader
- GNNGraphClassifier: multi-label graph classifier with edge-aware graph attention layers
- train / predict / tune_thresholds / evaluate: training with early stopping and multi-label metrics
"""

import copy
import os
import random

os.environ.setdefault("DGLBACKEND", "pytorch")  # must be set before importing dgl

import dgl
import dgl.nn as dglnn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from sklearn.metrics import (average_precision_score, f1_score, hamming_loss, precision_score, recall_score,
                             roc_auc_score)
from torch.utils.data import Dataset
from tqdm import tqdm


def set_seed(seed):
    """Make runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dgl.seed(seed)


# ---------------------------------------------------------------------------
# Featurization
# ---------------------------------------------------------------------------

# Allowed values for each categorical feature. Values not in a list are mapped
# to its last entry ("Unknown", "MoreThanFour", ...).
ATOM_TYPES = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Dy", "Unknown"]
ATOM_DEGREES = [0, 1, 2, 3, 4, "MoreThanFour"]
CHIRAL_TAGS = ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER"]
NUM_HYDROGENS = [0, 1, 2, 3, "MoreThanThree"]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    "Other",
]
FORMAL_CHARGES = [-1, 0, 1, "Other"]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
    "Unknown",
]


def one_hot_encoding(x, permitted_list):
    """One-hot encode x; unknown values fall into the last slot of permitted_list."""
    if x not in permitted_list:
        x = permitted_list[-1]
    return [int(x == s) for s in permitted_list]


def get_atom_features(atom):
    """36 features: atom type (11), degree (6), in-ring flag (1), chirality (4),
    number of hydrogens (5), hybridization (4), aromatic flag (1), formal charge (4)."""
    features = (
        one_hot_encoding(atom.GetSymbol(), ATOM_TYPES)
        + one_hot_encoding(atom.GetDegree(), ATOM_DEGREES)
        + [int(atom.IsInRing())]
        + one_hot_encoding(str(atom.GetChiralTag()), CHIRAL_TAGS)
        + one_hot_encoding(atom.GetTotalNumHs(), NUM_HYDROGENS)
        + one_hot_encoding(atom.GetHybridization(), HYBRIDIZATIONS)
        + [int(atom.GetIsAromatic())]
        + one_hot_encoding(atom.GetFormalCharge(), FORMAL_CHARGES)
    )
    return np.array(features, dtype=np.float32)


def get_bond_features(bond):
    """7 features: bond type (5), in-ring flag (1), conjugated flag (1)."""
    features = (
        one_hot_encoding(bond.GetBondType(), BOND_TYPES)
        + [int(bond.IsInRing())]
        + [int(bond.GetIsConjugated())]
    )
    return np.array(features, dtype=np.float32)


def smiles_to_graph(smiles):
    """Convert a SMILES string into a DGL graph with node and edge features.

    Returns None for invalid SMILES and for molecules without bonds
    (e.g. single atoms), which would produce graphs with no edges.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumBonds() == 0:
        return None

    node_feats = np.array([get_atom_features(atom) for atom in mol.GetAtoms()])

    # Each bond becomes two directed edges (i -> j and j -> i) with the same features
    src, dst, edge_feats = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_feats = get_bond_features(bond)
        src += [i, j]
        dst += [j, i]
        edge_feats += [bond_feats, bond_feats]

    g = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=mol.GetNumAtoms())
    g.ndata["feat"] = torch.tensor(node_feats, dtype=torch.float32)
    g.edata["edge_attr"] = torch.tensor(np.array(edge_feats), dtype=torch.float32)
    return g


def smiles_to_graphs(smiles_list, labels):
    """Convert a list of SMILES into graphs, dropping the molecules that cannot be converted.

    Returns the list of graphs and a float tensor with the labels of the kept molecules.
    """
    graphs, kept_labels = [], []
    for smiles, label in tqdm(zip(smiles_list, labels), total=len(smiles_list)):
        g = smiles_to_graph(smiles)
        if g is not None:
            graphs.append(g)
            kept_labels.append(label)
    return graphs, torch.tensor(np.array(kept_labels), dtype=torch.float32)


class MoleculeDataset(Dataset):
    """Pairs each molecular graph with its multi-hot odor label vector."""

    def __init__(self, graphs, labels):
        self.graphs = graphs
        self.labels = labels

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.labels[idx]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GNNGraphClassifier(nn.Module):
    """Multi-label graph classifier.

    Atom and bond features are projected to hidden_dim and refined by 4 edge-aware
    graph attention layers (widths hidden_dim * 2, * 4, * 8, then out_dim), in which
    the bond features contribute to both the attention scores and the messages.
    The node embeddings are averaged over each graph and fed to an MLP with one
    output (logit) per odor label.
    """

    def __init__(self, node_features, edge_features, hidden_dim, out_dim, num_classes):
        super().__init__()

        # Initial projections of the raw features
        self.node_proj = nn.Linear(node_features, hidden_dim)
        self.edge_proj = nn.Linear(edge_features, hidden_dim)

        # Graph attention layers with edge features (single head, with residual connections).
        # EdgeGATConv(in_feats, edge_feats, out_feats, ...)
        gat = dict(num_heads=1, feat_drop=0.1, attn_drop=0.1, residual=True, allow_zero_in_degree=True)
        self.conv1 = dglnn.EdgeGATConv(hidden_dim, hidden_dim, hidden_dim * 2, **gat)
        self.conv2 = dglnn.EdgeGATConv(hidden_dim * 2, hidden_dim, hidden_dim * 4, **gat)
        self.conv3 = dglnn.EdgeGATConv(hidden_dim * 4, hidden_dim, hidden_dim * 8, **gat)
        self.conv4 = dglnn.EdgeGATConv(hidden_dim * 8, hidden_dim, out_dim, **gat)

        # Graph-level readout: mean of the node embeddings
        self.pool = dglnn.AvgPooling()

        self.classifier = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, g, node_feats, edge_feats):
        h = self.node_proj(node_feats)
        e = self.edge_proj(edge_feats)

        # squeeze(1) removes the attention-head dimension (num_heads=1)
        h = F.relu(self.conv1(g, h, e).squeeze(1))
        h = F.relu(self.conv2(g, h, e).squeeze(1))
        h = F.relu(self.conv3(g, h, e).squeeze(1))
        h = self.conv4(g, h, e).squeeze(1)

        hg = self.pool(g, h)
        # Logits: each odor label is an independent binary prediction, so a sigmoid
        # (not a softmax) turns them into probabilities, inside the loss and in predict()
        return self.classifier(hg)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(model, loader):
    """Return the true labels and the predicted probabilities as numpy arrays."""
    model.eval()
    all_labels, all_probs = [], []
    for graphs, labels in loader:
        logits = model(graphs, graphs.ndata["feat"], graphs.edata["edge_attr"])
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    return np.vstack(all_labels), np.vstack(all_probs)


def _labels_with_both_classes(y_true):
    """Ranking metrics are undefined for labels without positive (or negative) examples."""
    return [j for j in range(y_true.shape[1]) if 0 < y_true[:, j].sum() < len(y_true)]


def macro_roc_auc(y_true, probs):
    """ROC-AUC averaged over the labels."""
    valid = _labels_with_both_classes(y_true)
    return roc_auc_score(y_true[:, valid], probs[:, valid], average="macro")


def macro_average_precision(y_true, probs):
    """Average precision (area under the precision-recall curve) averaged over the labels."""
    valid = _labels_with_both_classes(y_true)
    return average_precision_score(y_true[:, valid], probs[:, valid], average="macro")


def train(model, train_loader, val_loader, optimizer, criterion, max_epochs, patience):
    """Train with early stopping on the validation set.

    After each epoch the macro average precision is computed on the validation set; it focuses
    on the (rare) positive labels, unlike accuracy-like metrics or ROC-AUC. Training stops when
    it has not improved for `patience` epochs and the weights of the best epoch are restored.
    Returns the per-epoch training loss and validation average precision.
    """
    history = []
    best_ap, best_epoch, best_state = -1.0, 0, None
    progress = tqdm(range(1, max_epochs + 1), desc="Training", unit="epoch")
    for epoch in progress:
        model.train()
        total_loss = 0.0
        for graphs, labels in train_loader:
            optimizer.zero_grad()
            logits = model(graphs, graphs.ndata["feat"], graphs.edata["edge_attr"])
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_ap = macro_average_precision(*predict(model, val_loader))
        history.append({"train_loss": total_loss / len(train_loader), "val_average_precision": val_ap})
        progress.set_postfix(loss=f"{history[-1]['train_loss']:.4f}", val_ap=f"{val_ap:.4f}")

        if val_ap > best_ap:
            best_ap, best_epoch, best_state = val_ap, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    print(f"Best epoch: {best_epoch} (validation average precision {best_ap:.4f})")
    return history


def tune_thresholds(y_true, probs, grid=np.arange(0.05, 0.96, 0.05)):
    """For each label, pick the decision threshold that maximizes its F1 score.

    Meant to be run on the validation set: rare labels rarely reach a probability of 0.5,
    so a fixed threshold would almost never predict them. Labels without positive
    examples keep the default threshold of 0.5.
    """
    thresholds = np.full(y_true.shape[1], 0.5)
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() > 0:
            scores = [f1_score(y_true[:, j], probs[:, j] > t, zero_division=0) for t in grid]
            thresholds[j] = grid[int(np.argmax(scores))]
    return thresholds


def evaluate(y_true, probs, thresholds=0.5):
    """Multi-label metrics, all macro-averaged over the labels except the Hamming loss.

    `thresholds` is a single value or one value per label.
    """
    y_pred = (probs > thresholds).astype(int)
    return {
        "Hamming Loss (↓)": hamming_loss(y_true, y_pred),
        "F1 Score (↑)": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Precision (↑)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall (↑)": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "ROC-AUC (↑)": macro_roc_auc(y_true, probs),
        "Average Precision (↑)": macro_average_precision(y_true, probs),
    }
