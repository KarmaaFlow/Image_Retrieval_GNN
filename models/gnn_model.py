import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphSageSimple(nn.Module):
    """
    Simple GraphSAGE-style aggregator for full-batch training.
    x -> aggregate neighbors (mean) -> linear -> ReLU -> linear out
    """

    def __init__(self, in_dim, hidden_dim=256, out_dim=128, dropout=0.5):
        super().__init__()
        self.lin_neigh = nn.Linear(in_dim, hidden_dim)
        self.lin_self = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x, adj):
        # x: (N, in_dim), adj: (N, N) normalized adjacency (float tensor)
        # neighbor aggregation: mean of neighbor features
        neigh = torch.matmul(adj, x)  # (N, in_dim) if adj row-normalized
        h_neigh = self.lin_neigh(neigh)
        h_self  = self.lin_self(x)
        h = h_neigh + h_self
        h = self.act(h)
        h = self.dropout(h)
        out = self.lin2(h)
        return out  # (N, out_dim)
