import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from models.gat_model import GATSimple        # ✅ changed here
from utils.graph_utils import build_knn_graph
from sklearn.preprocessing import normalize
import pickle
from tqdm import tqdm

# Paths (change if your files are elsewhere)
EMBED_PATH = os.path.join("features", "caltech_features.npy")
PATHS_PATH = os.path.join("features", "image_paths.npy")
SAVE_DIR = os.path.join("models", "gat")      # ✅ changed folder name
EMBED_OUT = os.path.join("features", "gat_embeddings.npy")
GRAPH_PICKLE = os.path.join("features", "caltech_graph.pkl")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_features():
    X = np.load(EMBED_PATH)  # shape (N, D)
    try:
        image_paths = np.load(PATHS_PATH, allow_pickle=True)
    except:
        image_paths = None
    return X, image_paths

def train(epochs=60, lr=1e-3, hidden_dim=256, out_dim=128, k=8):
    X, image_paths = load_features()
    N, D = X.shape
    print(f"Loaded embeddings: N={N}, D={D}")

    # Normalize input features
    X = normalize(X, norm='l2', axis=1).astype(np.float32)

    # Build kNN graph
    print("Building kNN graph...")
    A_norm, G = build_knn_graph(X, k=k, save_path=GRAPH_PICKLE)
    A_t = torch.tensor(A_norm, dtype=torch.float32, device=DEVICE)

    # Model and optimizer
    model = GATSimple(in_dim=D, hidden_dim=hidden_dim, out_dim=out_dim, dropout=0.5).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    # Loss function: adjacency reconstruction via dot product
    bce = nn.BCELoss()
    X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)

    os.makedirs(SAVE_DIR, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        Z = model(X_t, A_t)  # (N, out_dim)

        # Reconstruct adjacency
        sim = torch.sigmoid(torch.matmul(Z, Z.t()))  # (N, N)
        loss = bce(sim, A_t)
        loss.backward()
        optimizer.step()

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs} - loss: {loss.item():.6f}")

        # Save best model
        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "gat_best.pth"))

    # Save final embeddings
    model.eval()
    with torch.no_grad():
        Z_final = model(X_t, A_t).cpu().numpy()
    np.save(EMBED_OUT, Z_final)
    print(f"✅ Saved final GAT embeddings to {EMBED_OUT}")

    # Save graph object (compatible with NetworkX 3.x)
    with open(GRAPH_PICKLE, "wb") as f:
        pickle.dump(G, f)
    print(f"✅ Graph saved to {GRAPH_PICKLE}")

    # Save image paths mapping
    if image_paths is not None:
        np.save(os.path.join("features", "image_paths.npy"), image_paths)
    print("🎯 Training finished successfully.")

if __name__ == "__main__":
    train(epochs=55, lr=1e-3, hidden_dim=256, out_dim=128, k=8)
