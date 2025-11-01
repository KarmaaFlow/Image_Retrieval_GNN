import numpy as np
from sklearn.neighbors import NearestNeighbors
import networkx as nx
import os
import pickle

def build_knn_graph(embeddings, k=8, metric='cosine', save_path=None):
    """
    Build undirected k-NN graph from embeddings.

    Args:
        embeddings (np.array): shape (N, D) feature embeddings
        k (int): number of neighbors
        metric (str): distance metric (e.g., 'cosine', 'euclidean')
        save_path (str, optional): where to save the graph (.gpickle)

    Returns:
        A_norm (np.ndarray): row-normalized adjacency matrix (N, N)
        G (networkx.Graph): the constructed k-NN graph
    """
    n = embeddings.shape[0]

    # Build nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=k+1, metric=metric, n_jobs=-1).fit(embeddings)
    distances, indices = nbrs.kneighbors(embeddings)  # each row includes self at idx 0

    # Create undirected graph
    G = nx.Graph()
    G.add_nodes_from(range(n))

    for i in range(n):
        for j in indices[i, 1:]:
            if not G.has_edge(i, int(j)):
                G.add_edge(i, int(j))

    # Create adjacency matrix
    A = nx.to_numpy_array(G, dtype=np.float32)

    # Add self-loops
    A = A + np.eye(n, dtype=np.float32)

    # Row-normalize
    row_sums = A.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    A_norm = A / row_sums

    # Optionally save graph
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(G, f)
        print(f"Graph saved to {save_path}")

    return A_norm, G
