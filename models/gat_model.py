import torch
import torch.nn as nn
import torch.nn.functional as F

class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.6, alpha=0.2):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Linear(out_dim, 1, bias=False)
        self.a_dst = nn.Linear(out_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(alpha)

    def forward(self, x, adj):
        """
        x: (N, in_dim)
        adj: (N, N) binary adjacency matrix
        """
        h = self.W(x)
        N = h.size(0)

        # Compute attention scores only for existing edges
        attn_src = self.a_src(h)      # (N, 1)
        attn_dst = self.a_dst(h)      # (N, 1)
        e = attn_src + attn_dst.T     # (N, N)
        e = self.leakyrelu(e)

        # Mask non-existent edges
        e = e.masked_fill(adj == 0, float('-inf'))

        # Compute attention coefficients
        attention = F.softmax(e, dim=1)
        attention = self.dropout(attention)

        # Message passing
        h_prime = torch.matmul(attention, h)
        return F.elu(h_prime)


class GATSimple(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, out_dim=128, dropout=0.5):
        super().__init__()
        self.layer1 = GATLayer(in_dim, hidden_dim, dropout=dropout)
        self.layer2 = GATLayer(hidden_dim, out_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        h = self.layer1(x, adj)
        h = self.dropout(h)
        h = self.layer2(h, adj)
        return h
