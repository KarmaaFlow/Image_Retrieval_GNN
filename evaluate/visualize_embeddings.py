import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

def visualize_embeddings(cnn_path, gnn_path, labels_path):
    # Load features and labels
    cnn_features = np.load(cnn_path)
    gnn_features = np.load(gnn_path)
    labels = np.load(labels_path)

    # Basic sanity checks
    print(f"CNN features shape: {cnn_features.shape}")
    print(f"GNN features shape: {gnn_features.shape}")
    print(f"Labels shape: {labels.shape}")

    assert cnn_features.shape[0] == len(labels), "Mismatch: CNN samples vs labels"
    assert gnn_features.shape[0] == len(labels), "Mismatch: GNN samples vs labels"

    # Step 1: PCA reduction
    print("\nRunning PCA...")
    pca_cnn = PCA(n_components=min(50, cnn_features.shape[1]))
    pca_gnn = PCA(n_components=min(50, gnn_features.shape[1]))
    cnn_reduced = pca_cnn.fit_transform(cnn_features)
    gnn_reduced = pca_gnn.fit_transform(gnn_features)

    # Step 2: t-SNE projection
    print("Running t-SNE (this might take a while)...")
    tsne_cnn = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
    tsne_gnn = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)

    cnn_2d = tsne_cnn.fit_transform(cnn_reduced)
    gnn_2d = tsne_gnn.fit_transform(gnn_reduced)

    # Step 3: Visualization
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.scatter(cnn_2d[:, 0], cnn_2d[:, 1], c=labels, cmap='tab20', s=8)
    plt.title("CNN Features (t-SNE)")

    plt.subplot(1, 2, 2)
    plt.scatter(gnn_2d[:, 0], gnn_2d[:, 1], c=labels, cmap='tab20', s=8)
    plt.title("GNN Embeddings (t-SNE)")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_embeddings(
        "features/caltech_features.npy",
        "features/gnn_embeddings.npy",
        "features/labels.npy"
    )
