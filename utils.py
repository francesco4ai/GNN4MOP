"""Helpers for molecular odor prediction with Graph Neural Networks.

- Featurization: SMILES string -> DGL graph (atoms are nodes, bonds are edges)
- MoleculeDataset: (graph, labels) pairs for the DGL GraphDataLoader
- GNNGraphClassifier: GAT-based multi-label graph classifier
- train / evaluate: training loop and multi-label metrics
"""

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
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score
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


def get_atom_features(atom, use_chirality=True):
    """Atom type (11) + degree (6) + in-ring flag (1) + chirality (4) = 22 features."""
    features = (
        one_hot_encoding(atom.GetSymbol(), ATOM_TYPES)
        + one_hot_encoding(atom.GetDegree(), ATOM_DEGREES)
        + [int(atom.IsInRing())]
    )
    if use_chirality:
        features += one_hot_encoding(str(atom.GetChiralTag()), CHIRAL_TAGS)
    return np.array(features, dtype=np.float32)


def get_bond_features(bond):
    """Bond type (5) + in-ring flag (1) = 6 features."""
    features = one_hot_encoding(bond.GetBondType(), BOND_TYPES) + [int(bond.IsInRing())]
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

    Node features are projected to hidden_dim, refined by 4 GAT layers
    (widths hidden_dim * 2, * 4, * 8, then out_dim), averaged over the nodes
    of each graph and fed to an MLP with one sigmoid output per odor label.
    """

    def __init__(self, node_features, edge_features, hidden_dim, out_dim, num_classes):
        super().__init__()

        # Initial projections of the raw features
        self.node_proj = nn.Linear(node_features, hidden_dim)
        self.edge_proj = nn.Linear(edge_features, hidden_dim)

        # Graph attention layers (single head, with residual connections)
        gat = dict(num_heads=1, feat_drop=0.1, attn_drop=0.1, residual=True, allow_zero_in_degree=True)
        self.conv1 = dglnn.GATConv(hidden_dim, hidden_dim * 2, **gat)
        self.conv2 = dglnn.GATConv(hidden_dim * 2, hidden_dim * 4, **gat)
        self.conv3 = dglnn.GATConv(hidden_dim * 4, hidden_dim * 8, **gat)
        self.conv4 = dglnn.GATConv(hidden_dim * 8, out_dim, **gat)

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
        # Note: GATConv does not take edge features, so 'ef' is not used by the convolutions
        g.edata["ef"] = self.edge_proj(edge_feats)

        # squeeze(1) removes the attention-head dimension (num_heads=1)
        h = F.relu(self.conv1(g, h).squeeze(1))
        h = F.relu(self.conv2(g, h).squeeze(1))
        h = F.relu(self.conv3(g, h).squeeze(1))
        h = self.conv4(g, h).squeeze(1)

        hg = self.pool(g, h)
        # Sigmoid (not softmax): each odor label is an independent binary prediction
        return torch.sigmoid(self.classifier(hg))


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train(model, loader, optimizer, criterion, epochs):
    """Train the model and return the average loss of each epoch."""
    model.train()
    history = []
    progress = tqdm(range(epochs), desc="Training", unit="epoch")
    for _ in progress:
        total_loss = 0.0
        for graphs, labels in loader:
            optimizer.zero_grad()
            preds = model(graphs, graphs.ndata["feat"], graphs.edata["edge_attr"])
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        history.append(total_loss / len(loader))
        progress.set_postfix(avg_loss=f"{history[-1]:.4f}")
    return history


@torch.no_grad()
def evaluate(model, loader, threshold=0.5):
    """Compute multi-label metrics (macro-averaged over the labels) on a data loader."""
    model.eval()
    all_preds, all_labels = [], []
    for graphs, labels in loader:
        probs = model(graphs, graphs.ndata["feat"], graphs.edata["edge_attr"])
        all_preds.append((probs.cpu().numpy() > threshold).astype(int))
        all_labels.append(labels.cpu().numpy())

    y_pred, y_true = np.vstack(all_preds), np.vstack(all_labels)
    return {
        "Hamming Loss (↓)": hamming_loss(y_true, y_pred),
        "F1 Score (↑)": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Precision (↑)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall (↑)": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
