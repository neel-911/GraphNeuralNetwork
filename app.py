import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import os
from sklearn.decomposition import PCA

from src.graphs import get_graph
from src.matrices import compute_matrices, khop_subgraph
from src.model import karate_data, custom_data, train_and_embed

st.set_page_config(page_title="GNN Implementation — Social Network", layout="wide")
st.title("GNN Implementation on a Social Network")
st.caption(
    "Graph representation • Incidence / Adjacency / Degree / Laplacian matrices • "
    "k-hop computational graphs • Node embeddings via a 2-layer Graph Convolutional Network"
)

# Sidebar
st.sidebar.header("Configuration")
dataset = st.sidebar.radio("Dataset", ["Custom Friend Network (10 nodes)", "Zachary's Karate Club (34 nodes)"])
weighted = st.sidebar.checkbox("Use weighted edges", value=False)
train_gcn = st.sidebar.checkbox("Train GCN", value=True)

G = get_graph(dataset)
nodes = list(G.nodes())
n = len(nodes)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Graph View", "2. Graph Matrices", "3. Computational Graph", "4. Node Embedding (GCN)"
])

# Tab 1
with tab1:
    st.subheader("Graphical Representation")
    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(7, 6))
        pos = nx.spring_layout(G, seed=42)
        nx.draw_networkx_nodes(G, pos, node_color="#4C9AFF", node_size=500, ax=ax)
        nx.draw_networkx_edges(G, pos, width=1.5, alpha=0.6, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        if weighted and dataset.startswith("Custom"):
            w = nx.get_edge_attributes(G, "weight")
            nx.draw_networkx_edge_labels(G, pos, edge_labels=w, font_size=7, ax=ax)
        ax.axis("off")
        st.pyplot(fig)
    with col2:
        st.markdown(f"**Nodes:** {n} &nbsp;&nbsp; **Edges:** {G.number_of_edges()}")
        if dataset.startswith("Custom"):
            st.markdown("**Node features:** age, #posts, interest")
            st.markdown("**Edge features:** interaction weight, years known")
            st.dataframe(pd.DataFrame.from_dict(dict(G.nodes(data=True)), orient="index"))
        else:
            st.markdown("**Node feature:** club membership")
            st.markdown("**Edge feature:** unweighted friendship")

# Tab 2
with tab2:
    st.subheader("Graph Matrices")
    M = compute_matrices(G, weighted=weighted)
    A, D, L, I = M["A"], M["D"], M["L"], M["I"]

    def show(mat, title, idx=nodes, cols=None):
        st.markdown(f"**{title}** — shape {mat.shape}")
        df = pd.DataFrame(mat, index=idx, columns=cols if cols is not None else idx)
        st.dataframe(df.style.background_gradient(cmap="Blues"), height=220)

    c1, c2 = st.columns(2)
    with c1:
        show(I, "Incidence Matrix (n × m)", cols=[f"e{i}" for i in range(I.shape[1])])
        show(D, "Degree Matrix")
    with c2:
        show(A, "Adjacency Matrix")
        show(L, "Laplacian Matrix (L = D − A)")

    with st.expander("Download matrices as CSV"):
        for name, mat in [("adjacency", A), ("degree", D), ("laplacian", L), ("incidence", I)]:
            st.download_button(f"Download {name}.csv",
                               pd.DataFrame(mat).to_csv(index=False).encode(),
                               file_name=f"{name}.csv")

    with st.expander("Verify L = D − A"):
        st.write("Max |L − (D−A)| =", float(np.abs(L - (D - A)).max()))

# Tab 3
with tab3:
    st.subheader("Computational Graph (k-hop receptive field)")
    target = st.selectbox("Pick a node", nodes, index=0)
    k = st.slider("Hops (GCN layers)", 1, 3, 2)
    layers, sub = khop_subgraph(G, target, k)

    fig, ax = plt.subplots(figsize=(8, 5))
    pos = {}
    for h, lst in layers.items():
        for i, node in enumerate(lst):
            pos[node] = (i - len(lst) / 2, -h)
    nx.draw(sub, pos, with_labels=True, node_color="#FF8A65", node_size=700,
            font_size=8, ax=ax, edge_color="#888")
    ax.set_title(f"{k}-hop computational graph rooted at '{target}'")
    st.pyplot(fig)
    st.info("Each GCN layer aggregates info from one more hop.")

# Tab 4
with tab4:
    st.subheader("Node Embeddings via 2-layer GCN")

    ds_key = "karate" if dataset.startswith("Karate") else "custom"
    art = f"artifacts/embeddings_{ds_key}.npy"

    use_saved = os.path.exists(art) and st.checkbox(
        f"Load pre-trained embeddings from `{art}`", value=True)

    if use_saved:
        import json
        emb = np.load(art)
        y = np.load(f"artifacts/labels_{ds_key}.npy")
        with open(f"artifacts/metrics_{ds_key}.json") as f:
            m = json.load(f)
        losses, accs = m["losses"], m["accs"]
        emb_names = m.get("names", [str(i) for i in range(emb.shape[0])])
        st.success(f"Loaded artifacts — embedding shape {emb.shape}")
    else:
        data = karate_data()[0] if ds_key == "karate" else custom_data(G)[0]
        emb, losses, accs = train_and_embed(data, do_train=train_gcn)
        y = data.y.numpy()
        emb_names = [str(x) for x in (nodes if ds_key == "custom" else range(emb.shape[0]))]

    # Safety: if saved artifact size != current graph size, fall back to saved names
    if len(emb_names) != emb.shape[0]:
        emb_names = [str(i) for i in range(emb.shape[0])]

    if losses:
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Final training loss", f"{losses[-1]:.4f}")
            st.metric("Final training accuracy", f"{accs[-1]*100:.1f}%")
        with c2:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot(losses, label="loss"); ax.plot(accs, label="accuracy")
            ax.set_xlabel("epoch"); ax.legend(); ax.set_title("GCN training")
            st.pyplot(fig)

    target = st.selectbox("Inspect embedding of node",
                          list(range(emb.shape[0])),
                          format_func=lambda i: emb_names[i])
    st.write(f"Embedding vector for **{emb_names[target]}** (dim={emb.shape[1]}):", emb[target])

    coords = PCA(n_components=2).fit_transform(emb)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(coords[:, 0], coords[:, 1], c=y, cmap="tab10", s=120)
    for i, name in enumerate(emb_names):
        ax.annotate(name, (coords[i, 0], coords[i, 1]), fontsize=7)
    ax.scatter(coords[target, 0], coords[target, 1], s=400, facecolors="none",
               edgecolors="red", linewidths=2, label="selected")
    ax.set_title("2D PCA of GCN node embeddings"); ax.legend()
    st.pyplot(fig)
    
st.sidebar.markdown("---")
st.sidebar.caption("Run: `streamlit run app.py`")
