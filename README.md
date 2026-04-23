# GNN Implementation on a Social Network

A compact, end-to-end implementation of a **Graph Neural Network** over a social
network — covering graph construction, the four canonical graph matrices, the
computational-graph view of GCN message passing, and trained node embeddings.

Built with **NetworkX**, **PyTorch**, **PyTorch Geometric**, and **Streamlit**.
Runs comfortably on CPU — tested on an Apple M-series MacBook Air.

---

## Highlights

- **Two datasets** selectable at runtime
  - A hand-crafted 10-node friend network with rich node/edge features
  - Zachary's Karate Club (34 nodes) — the classic social-network benchmark
- **All four graph matrices** computed and displayed with CSV export
  - Incidence, Adjacency, Degree, Laplacian (with `L = D − A` verification)
- **Computational graph** visualization of any node's *k*-hop receptive field —
  the exact subgraph a *k*-layer GCN aggregates from
- **2-layer GCN** (PyTorch Geometric `GCNConv`) with:
  - Separate training script that saves embeddings + metrics to disk
  - Live loss/accuracy curve in the UI
  - 2-D PCA projection of learned embeddings with label-colored scatter

---

## Project structure

```
gnn-exp1/
├── app.py                 # Streamlit frontend
├── train.py               # Standalone training script (CLI)
├── src/
│   ├── graphs.py          # Dataset builders (custom network + Karate Club)
│   ├── matrices.py        # Graph matrix + k-hop subgraph helpers
│   └── model.py           # GCN definition, PyG data prep, train loop
├── artifacts/             # Saved embeddings / labels / metrics (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

Requires **Python 3.9+** (3.11 recommended).

```bash
git clone https://github.com/<you>/gnn-exp1.git
cd gnn-exp1

python3.11 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

Apple Silicon wheels for PyTorch and PyTorch Geometric install from PyPI — no
special index URL needed.

---

## Usage

The recommended workflow is **train first, then launch the UI** — mirroring a
real ML project where training and serving are separate concerns.

### Step 1 — Train the GCN and save artifacts

```bash
python train.py --dataset custom
python train.py --dataset karate
```

Optional flags:

| Flag        | Default | Meaning                              |
|-------------|---------|--------------------------------------|
| `--dataset` | custom  | `custom` or `karate`                 |
| `--epochs`  | 60      | Training epochs                      |
| `--hidden`  | 8       | Embedding dimension                  |
| `--lr`      | 0.05    | Adam learning rate                   |
| `--out`     | artifacts | Output directory                   |

Terminal output shows final loss/accuracy and saves three files per dataset:

```
artifacts/embeddings_<ds>.npy   # (N, hidden) numpy array
artifacts/labels_<ds>.npy       # (N,) class labels
artifacts/metrics_<ds>.json     # loss/acc per epoch + node names
```

### Step 2 — Launch the Streamlit app

```bash
streamlit run app.py
```

Open the **Local URL** printed in the terminal (usually
<http://localhost:8501>). The app auto-loads saved artifacts when present.
Un-check *"Load pre-trained embeddings"* in Tab 4 to retrain inside the UI.

---

## What each tab shows

| Tab | Contents |
|-----|----------|
| **1. Graph View** | Network drawn with `spring_layout`; node-feature table; edge count |
| **2. Graph Matrices** | Incidence, Adjacency, Degree, Laplacian — heatmap-styled dataframes with CSV download and `L = D − A` check |
| **3. Computational Graph** | k-hop BFS subgraph rooted at a selected node — the receptive field of a *k*-layer GCN |
| **4. Node Embedding** | Training curve, per-node embedding vector, and 2-D PCA scatter colored by label |

---

## The model

A standard 2-layer Graph Convolutional Network:

```
x → GCNConv(in_dim → hidden) → ReLU
   → GCNConv(hidden → hidden) → ReLU          ← embedding taken from here
   → Linear(hidden → num_classes)             ← classification head
```

- Features: one-hot *interest* (custom dataset) or built-in features (Karate Club)
- Loss: cross-entropy against node labels
- Optimizer: Adam (`lr = 0.05`), 60 epochs
- Embeddings are **hidden-layer activations** so they remain a fixed dimension
  regardless of the number of classes — making PCA / t-SNE stable

---

## Social-network modelling choices

**Custom friend network**

- **Nodes** — 10 people with attributes: `age`, `#posts`, `interest`
- **Edges** — friendships with `weight` (interaction strength) and `years known`
- **Labels** — *interest* category (`tech`, `art`, `music`, `sports`)

**Zachary's Karate Club**

- 34 members of a university karate club that split into two factions after a
  dispute. Edges are observed friendships; labels are the faction each member
  joined — a canonical node-classification benchmark.

---

## Dependencies

```
streamlit     # frontend
networkx      # graph construction + matrices
numpy pandas  # numerics + display
matplotlib    # plotting
scikit-learn  # PCA
torch         # deep learning
torch-geometric  # GNN layers + datasets
```

See `requirements.txt` for exact minimum versions.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `torch-geometric` install fails | Install `torch` first, then `pip install torch-geometric` |
| Streamlit port busy | `streamlit run app.py --server.port 8502` |
| Karate tab errors after only training `custom` | Run `python train.py --dataset karate` or un-check "Load pre-trained embeddings" |
| `KeyError: 'interest'` after editing the graph | Ensure every node added via `add_nodes_from` includes the `interest` key, or rely on the built-in `"unknown"` fallback |

---

## License

MIT — use freely for coursework, research, or personal projects.
