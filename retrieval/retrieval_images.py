import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from PIL import Image

EMBED_PATH = os.path.join("features", "gnn_embeddings.npy")  # after training
IMAGE_PATHS = os.path.join("features", "image_paths.npy")    # should exist from Phase 3
PROCESSED_DIR = os.path.join("data", "processed")  # if you prefer to load images from processed

def load_embeddings():
    emb = np.load(EMBED_PATH)
    paths = np.load(IMAGE_PATHS, allow_pickle=True)
    return emb, paths

def show_image(path, ax=None):
    img = Image.open(path).convert("RGB")
    if ax:
        ax.imshow(img)
        ax.axis("off")
    else:
        plt.imshow(img); plt.axis("off")

def retrieve_by_index(query_idx, topk=5):
    emb, paths = load_embeddings()
    sims = cosine_similarity(emb[query_idx:query_idx+1], emb)[0]
    order = np.argsort(-sims)
    order = order[order != query_idx]
    topk_idx = order[:topk]
    # show
    plt.figure(figsize=(3*(topk+1), 4))
    # query
    ax = plt.subplot(1, topk+1, 1)
    show_image(paths[query_idx], ax)
    ax.set_title("Query")
    for i, idx in enumerate(topk_idx):
        ax = plt.subplot(1, topk+1, i+2)
        show_image(paths[idx], ax)
        ax.set_title(f"Rank {i+1}")
    plt.show()
    return topk_idx

def retrieve_by_path(query_path, topk=5):
    emb, paths = load_embeddings()
    # find nearest path if the exact path is present, else compute embedding for query path (needs CNN -> out of scope)
    try:
        q_idx = list(paths).index(query_path)
        return retrieve_by_index(q_idx, topk)
    except ValueError:
        raise ValueError("Query path is not in the dataset. For custom query, extract CNN embedding using your CNN and then use compute similarities.")

if __name__ == "__main__":
    # quick demo: change query index
    retrieve_by_index(query_idx=15, topk=6)
