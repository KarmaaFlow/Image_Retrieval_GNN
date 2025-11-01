import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict

def precision_at_k(embeddings, labels, k=5):
    # embeddings: (N, d), labels: (N,)
    sims = cosine_similarity(embeddings)
    n = embeddings.shape[0]
    precisions = []
    for i in range(n):
        order = np.argsort(-sims[i])
        # exclude self
        order = order[order != i]
        topk = order[:k]
        correct = (labels[topk] == labels[i]).sum()
        precisions.append(correct / k)
    return np.mean(precisions)

def recall_at_k(embeddings, labels, k=5):
    sims = cosine_similarity(embeddings)
    n = embeddings.shape[0]
    recalls = []
    for i in range(n):
        order = np.argsort(-sims[i])
        order = order[order != i]
        topk = order[:k]
        # number of positives in dataset (excluding self)
        total_pos = (labels == labels[i]).sum() - 1
        if total_pos <= 0:
            recalls.append(0.0)
            continue
        correct = (labels[topk] == labels[i]).sum()
        recalls.append(correct / total_pos)
    return np.mean(recalls)

def mean_average_precision(embeddings, labels, k=None):
    sims = cosine_similarity(embeddings)
    n = embeddings.shape[0]
    ap_list = []
    for i in range(n):
        order = np.argsort(-sims[i])
        order = order[order != i]
        if k:
            order = order[:k]
        relevant = (labels[order] == labels[i]).astype(int)
        if relevant.sum() == 0:
            ap_list.append(0.0)
            continue
        # compute AP
        cum = 0.0
        hit = 0
        for idx, r in enumerate(relevant, start=1):
            if r:
                hit += 1
                cum += hit / idx
        ap = cum / relevant.sum()
        ap_list.append(ap)
    return np.mean(ap_list)
