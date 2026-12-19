# GNN for Molecular Odor Prediction

*Assignment for the PhD Course in Advanced Machine Learning.*

Predicting how a molecule smells from its structure. Each molecule, given as a SMILES string, is converted into a
graph (atoms → nodes, bonds → edges) and a Graph Attention Network (GAT) classifies it into a set of odor descriptors
(multi-label classification).

## Method

1. **Molecular graph construction** with [RDKit](https://www.rdkit.org/) and [DGL](https://www.dgl.ai/):
   - node features (22): atom type, degree, ring membership, chirality
   - edge features (6): bond type, ring membership
2. **GNN classification**: linear projection of the atom features → 4 GAT layers with residual connections →
   mean pooling over the atoms → MLP with one sigmoid output per odor label, trained with binary cross-entropy.

The model is evaluated on a held-out 10% test split with Hamming loss and macro-averaged F1, precision and recall.

## Dataset

[Multi-Labelled SMILES Odors dataset](https://www.kaggle.com/datasets/aryanamitbarsainyan/multi-labelled-smiles-odors-dataset)
(CC0): 4,983 molecules annotated with 138 odor descriptors. For simplicity, the experiments use the first 32 descriptors.

## Repository structure

```
├── main.ipynb              # end-to-end pipeline: data, training, evaluation
├── utils.py                # featurization, dataset, GNN model, train/evaluate helpers
├── requirements.txt
└── report/
    ├── main.tex            # short project report
    └── bibliography.bib
```

## Getting started

The DGL wheels on PyPI only support PyTorch 2.1.0 – 2.2.1, so the pinned versions in `requirements.txt` matter.

### Locally

```bash
pip install -r requirements.txt
```

Download `Multi-Labelled_Smiles_Odors_dataset.csv` from Kaggle into `data/`, then run the notebook.

### Kaggle

Create a notebook from `main.ipynb`, attach the dataset above and upload `utils.py` to the working
directory. The first cell installs RDKit and DGL (the Kaggle environment must have PyTorch ≤ 2.2.1).

## Author

Francesco De Luca
