# Graph Neural Network Portfolio Suite

A compact portfolio repo showcasing **three graph-learning problems** across different domains:

1. **Molecular property prediction (graph classification)** — atoms/bonds → HIV activity  
2. **Fake news detection (propagation graph classification)** — spread structure + content features  
3. **Traffic forecasting (spatio-temporal node regression)** — road sensor graph + time series


---
![](gnn.png)

# Project 1 — Molecular property prediction (HIV)

## Goal
Predict whether a molecule is **HIV active vs inactive** from its SMILES string.

## Graph representation
The training pipeline uses **DeepChem**’s `MolGraphConvFeaturizer(use_edges=True)` to convert SMILES into graphs:
- Nodes = atoms (`x`)
- Edges = bonds (`edge_index`) with bond attributes (`edge_attr`)
- Label = HIV activity (`y`)

> There is also an older/custom RDKit feature pipeline in the repo, but the current training entrypoint uses the DeepChem featurizer path.

## Model 
A **Graph Transformer** with hierarchical pooling:

- **TransformerConv** layers (attention over neighbors; uses edge attributes)
- periodic **TopKPooling** (learned node importance → coarsening)
- **multi-scale readout**: at each pooling stage, compute `global_max_pool` and `global_mean_pool`, then accumulate across stages
- MLP head → binary logit

## Training + MLOps 
- Loss: `BCEWithLogitsLoss` with `pos_weight` to handle imbalance
- Optimization: SGD + exponential LR decay
- Experiment tracking: **MLflow** (metrics, parameters, confusion matrices, model artifacts)
- Hyperparameter search: **Mango** Bayesian optimization over model/training settings

---

# Project 2 — Fake news detection via propagation graphs (UPFD)

## Goal
Classify fake vs real news using **how a story spreads**, not just the raw text.

## Graph representation 
Each news item is represented as a **propagation graph**:
- Root node = the source post/story
- Other nodes = users who engage
- Edges = propagation/engagement links
- Features come from the UPFD dataset loader (configured with `feature="content"`)

## Model 
A **Graph Attention Network** (GAT) for graph classification:

- 3× `GATConv` layers learn which neighbors matter via attention
- graph pooling with `global_max_pool`
- **root injection**: explicitly extract the root node embedding for each graph in a batch, project it, then concatenate with the pooled embedding
- MLP → sigmoid → label

**Why root injection matters:** propagation structure captures spread dynamics, but the root node carries the story’s base content. Concatenating both makes the classifier use **content + diffusion**.

---

# Project 3 — Traffic forecasting with spatio-temporal GNNs

## Goal
Forecast traffic speeds for a network of sensors over a future horizon using recent history.

## Graph representation 
- Nodes = traffic sensors (METR-LA)
- Edges = road-network proximity/weights from the dataset loader
- Node features = recent time window (e.g., 12 steps of past speed)
- Targets = multi-step future horizon per node

## Model 
**A3TGCN** (via `torch_geometric_temporal`):
- spatial graph convolution captures how congestion propagates across connected sensors
- temporal recurrence models dynamics across time steps
- attention emphasizes the most informative timesteps
- outputs multi-step forecasts per node
---

## Core stack (shared)
- **Python** 3.10+ (recommended)
- **PyTorch** (`torch`)
- **PyTorch Geometric** (`torch-geometric`)
- **Data + ML utilities:** `numpy`, `pandas`, `scikit-learn`
- **Visualization:** `matplotlib`

### Project-specific additions
**Project 1 — Molecular HIV (DeepChem + MLOps + tuning)**
- **Molecule featurization:** `deepchem`, `rdkit`
- **Experiment tracking:** `mlflow`
- **Bayesian HPO:** `mango` (Mango optimizer)

**Project 2 — Fake News (UPFD / propagation graphs)**
- No extra hard deps beyond core stack *if* the notebook relies only on PyG + standard Python libs  
  (If you use UPFD helpers directly, ensure dataset code/deps required by your notebook are installed.)

**Project 3 — Traffic Forecasting (Spatio-temporal GNN)**
- **Temporal graph learning:** `torch-geometric-temporal`

---

**Pankaj Somkuwar** - AI Engineer / AI Product Manager / AI Solutions Architect

- LinkedIn: [Pankaj Somkuwar](https://www.linkedin.com/in/pankaj-somkuwar/)
- GitHub: [@Pankaj-Leo](https://github.com/Pankaj-Leo)
- Website: [Pankaj Somkuwar](https://www.pankajsomkuwarai.com)
- Email: [pankaj.som1610@gmail.com](mailto:pankaj.som1610@gmail.com)

