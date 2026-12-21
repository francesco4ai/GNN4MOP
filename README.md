# GNN for Molecular Odor Prediction

*Assignment for the PhD Course in Advanced Machine Learning.*

Predicting how a molecule smells from its structure. Each molecule, given as a SMILES string, is converted into a
graph (atoms → nodes, bonds → edges) and a Graph Attention Network (GAT) that also exploits the bond features
classifies it into a set of odor descriptors (multi-label classification).

The full report is available in [`GNN_Odor_Prediction.pdf`](GNN_Odor_Prediction.pdf).

## Method

1. **Molecular graph construction** with [RDKit](https://www.rdkit.org/) and [DGL](https://www.dgl.ai/):
   - node features (36): atom type, degree, ring membership, chirality, number of hydrogens, hybridization,
     aromaticity, formal charge
   - edge features (7): bond type, ring membership, conjugation
2. **GNN classification**: linear projections of the atom and bond features → 4 edge-aware GAT layers
   (`EdgeGATConv`, the bond features enter both the attention scores and the messages) with residual connections →
   mean pooling over the atoms → MLP with one output per odor label, trained with binary cross-entropy.
3. **Training and evaluation** on a random 80/10/10 train/validation/test split. The validation set is used for early
   stopping (on the macro average precision) and to pick a decision threshold per label, since most odor descriptors
   are rare and seldom reach a predicted probability of 0.5. The test set is used only for the final metrics: Hamming
   loss and macro-averaged F1, precision, recall, ROC-AUC and average precision.

## Results

On the test set (497 molecules, 32 odor descriptors; all metrics except the Hamming loss are macro-averaged over the
descriptors):

| Metric                  | Threshold 0.5 | Tuned thresholds |
|-------------------------|:-------------:|:----------------:|
| Hamming loss (↓)        |     0.023     |      0.030       |
| F1 score (↑)            |     0.214     |      0.303       |
| Precision (↑)           |     0.333     |      0.328       |
| Recall (↑)              |     0.176     |      0.339       |
| ROC-AUC (↑)             |     0.888     |      0.888       |
| Average precision (↑)   |     0.342     |      0.342       |

## Dataset

[Multi-Labelled SMILES Odors dataset](https://www.kaggle.com/datasets/aryanamitbarsainyan/multi-labelled-smiles-odors-dataset)
(CC0): 4,983 molecules annotated with 138 odor descriptors. For simplicity, the experiments use the first 32 descriptors.

## Repository structure

```
├── GNN_Odor_Prediction.pdf # project report
├── main.ipynb              # end-to-end pipeline: data, training, evaluation
├── utils.py                # featurization, dataset, GNN model, train/evaluate helpers
├── requirements.txt
└── report/                 # LaTeX source of the report
    ├── main.tex
    └── bibliography.bib
```

## Getting started

The DGL wheels on PyPI only support PyTorch 2.1.0 – 2.2.1, so the pinned versions in `requirements.txt` matter.

### Locally

```bash
pip install -r requirements.txt
```

Download `Multi-Labelled_Smiles_Odors_dataset.csv` from Kaggle into `data/`, then run the notebook. Training takes
about 15 minutes on a CPU.

### Kaggle

Create a notebook from `main.ipynb`, attach the dataset above and upload `utils.py` to the working
directory. The first cell installs RDKit and DGL (the Kaggle environment must have PyTorch ≤ 2.2.1).

## Author

Francesco De Luca
