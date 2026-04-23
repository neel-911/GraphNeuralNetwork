import torch
import torch.nn.functional as F
import networkx as nx
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_networkx
from torch_geometric.datasets import KarateClub


class GCN(torch.nn.Module):
    """2-layer GCN. embed() returns hidden-layer output (always `hidden`-dim).
    forward() adds a linear head for classification."""
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.c1 = GCNConv(in_dim, hidden)
        self.c2 = GCNConv(hidden, hidden)
        self.head = torch.nn.Linear(hidden, out_dim)

    def embed(self, x, edge_index):
        h = F.relu(self.c1(x, edge_index))
        h = F.relu(self.c2(h, edge_index))
        return h

    def forward(self, x, edge_index):
        return self.head(self.embed(x, edge_index))


def karate_data():
    data = KarateClub()[0]
    return data, [str(i) for i in range(data.num_nodes)]


def custom_data(G):
    raw = [d.get("interest", "unknown") for _, d in G.nodes(data=True)]
    interests = sorted(set(raw))
    idx = {v: i for i, v in enumerate(interests)}
    n = G.number_of_nodes()

    x = torch.zeros(n, max(len(idx), 1))
    for i, label in enumerate(raw):
        x[i, idx[label]] = 1.0
    y = torch.tensor([idx[label] for label in raw], dtype=torch.long)

    H = nx.relabel_nodes(G, {node: i for i, node in enumerate(G.nodes())})
    for _, d in H.nodes(data=True): d.clear()
    for _, _, d in H.edges(data=True): d.clear()

    data = from_networkx(H)
    data.x = x
    data.y = y
    data.train_mask = torch.ones(n, dtype=torch.bool)
    return data, [str(n) for n in G.nodes()]


def train_and_embed(data, hidden=8, epochs=60, lr=0.05, do_train=True):
    num_classes = max(int(data.y.max().item()) + 1, 2)
    model = GCN(data.x.size(1), hidden, num_classes)
    losses, accs = [], []

    if do_train:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(epochs):
            model.train(); opt.zero_grad()
            out = model(data.x, data.edge_index)
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
            loss.backward(); opt.step()
            with torch.no_grad():
                pred = out.argmax(dim=1)
                acc = (pred[data.train_mask] == data.y[data.train_mask]).float().mean().item()
            losses.append(float(loss.item())); accs.append(acc)

    model.eval()
    with torch.no_grad():
        emb = model.embed(data.x, data.edge_index).numpy()
    return emb, losses, accs
