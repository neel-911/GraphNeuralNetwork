import numpy as np
import networkx as nx

def compute_matrices(G: nx.Graph, weighted: bool = False):
    nodes = list(G.nodes())
    weight = "weight" if weighted else None
    A = nx.to_numpy_array(G, nodelist=nodes, weight=weight)
    D = np.diag(A.sum(axis=1))
    L = D - A
    I = nx.incidence_matrix(G, nodelist=nodes).toarray()
    return {"nodes": nodes, "A": A, "D": D, "L": L, "I": I}


def khop_subgraph(G: nx.Graph, source, k: int):
    layers = {0: [source]}
    seen = {source}
    for h in range(1, k + 1):
        nxt = []
        for u in layers[h - 1]:
            for v in G.neighbors(u):
                if v not in seen:
                    nxt.append(v)
                    seen.add(v)
        layers[h] = nxt
    return layers, G.subgraph(seen)
