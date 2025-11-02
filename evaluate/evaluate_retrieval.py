import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

def precision_at_k(query_idx, features, labels, k=5):
    query_feat = features[query_idx]
    sims = cosine_similarity([query_feat], features)[0]
    sorted_indices = np.argsort(sims)[::-1]  # descending order
    top_k = sorted_indices[1:k+1]  # exclude the query itself
    correct = sum(labels[i] == labels[query_idx] for i in top_k)
    return correct / k

def evaluate_retrieval(features_path, labels_path, k=5, sample_size=500):
    features = np.load(features_path)
    labels = np.load(labels_path)
    
    np.random.seed(42)
    sample_indices = np.random.choice(len(features), size=min(sample_size, len(features)), replace=False)

    precisions = []
    for idx in tqdm(sample_indices, desc="Evaluating retrieval"):
        p = precision_at_k(idx, features, labels, k)
        precisions.append(p)

    avg_precision = np.mean(precisions)
    print(f"Average Precision@{k}: {avg_precision:.4f}")
    return avg_precision

if __name__ == "__main__":
    print("Evaluating CNN Features:")
    evaluate_retrieval("features/caltech_features.npy", "features/labels.npy", k=5)

    print("\nEvaluating GNN Embeddings:")
    evaluate_retrieval("features/gnn_embeddings.npy", "features/labels.npy", k=5)
