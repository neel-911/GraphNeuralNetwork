"""Train GCN separately and save artifacts. Run:  python train.py --dataset custom"""
import argparse, os, json
import numpy as np

from src.graphs import get_graph
from src.model import karate_data, custom_data, train_and_embed

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["custom", "karate"], default="custom")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--hidden", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--out", default="artifacts")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.dataset == "karate":
        data, names = karate_data()
    else:
        G = get_graph("Custom")
        data, names = custom_data(G)

    print(f"Dataset: {args.dataset} | nodes={data.num_nodes} edges={data.num_edges//2}")
    print(f"Feature dim: {data.x.size(1)} | classes: {int(data.y.max())+1}")
    print("Training...")

    emb, losses, accs = train_and_embed(
        data, hidden=args.hidden, epochs=args.epochs, lr=args.lr, do_train=True
    )

    np.save(f"{args.out}/embeddings_{args.dataset}.npy", emb)
    np.save(f"{args.out}/labels_{args.dataset}.npy", data.y.numpy())
    with open(f"{args.out}/metrics_{args.dataset}.json", "w") as f:
        json.dump({"losses": losses, "accs": accs, "names": names}, f)

    print(f"\nFinal loss:     {losses[-1]:.4f}")
    print(f"Final accuracy: {accs[-1]*100:.1f}%")
    print(f"Embeddings saved → {args.out}/embeddings_{args.dataset}.npy  shape={emb.shape}")

if __name__ == "__main__":
    main()
