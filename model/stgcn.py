"""Spatio-Temporal Graph Convolutional Network on a directed, current-weighted graph.

Architecture (Yu et al., 2018, "sandwich" ST-Conv blocks), adapted to ocean data:

  input  [B, C, T_in, N]
    -> ST-Conv block 1:  gated temporal conv -> directed graph conv -> gated temporal conv
    -> ST-Conv block 2:  same
    -> output layer: temporal conv over the remaining steps -> 1x1 conv -> one value per horizon
  output [B, n_horizons, N]  =  change in bottom O2 relative to the last observed day

Graph convolution uses BOTH directions of the current field (DCRNN-style diffusion):
    H = X W0 + sum_k (A_fwd^k X) Wf_k + (A_bwd^k X) Wb_k
A_fwd aggregates from UPSTREAM neighbours (where the water comes from), A_bwd from
downstream ones. Adjacencies are rebuilt for every sample from that window's currents.
With use_graph=False the graph terms are removed (temporal-only ablation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn


def batch_adjacency(u, v, src, dst, ex, ey, n_nodes, self_weight=0.1):
    """Row-normalised forward/backward adjacency for each sample.

    u, v: [B, N] mean surface currents over the input window.
    Returns A_fwd, A_bwd: [B, N, N].
    """
    B = u.shape[0]
    w = torch.relu(u[:, src] * ex + v[:, src] * ey)              # [B, E] flow src -> dst
    A = torch.zeros(B, n_nodes, n_nodes, device=u.device, dtype=u.dtype)
    A[:, dst, src] = w
    eye = torch.eye(n_nodes, device=u.device, dtype=u.dtype) * self_weight
    Af = A + eye
    Ab = A.transpose(1, 2) + eye
    Af = Af / Af.sum(-1, keepdim=True)
    Ab = Ab / Ab.sum(-1, keepdim=True)
    return Af, Ab


class TemporalGLU(nn.Module):
    """Gated 1-D temporal convolution (no recurrence -> parallel over time)."""

    def __init__(self, c_in, c_out, kt):
        super().__init__()
        self.kt = kt
        self.conv = nn.Conv2d(c_in, 2 * c_out, (kt, 1))
        self.res = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):                      # x [B, C, T, N]
        p, q = self.conv(x).chunk(2, dim=1)
        r = self.res(x[:, :, self.kt - 1:, :])
        return (p + r) * torch.sigmoid(q)


class DirectedGraphConv(nn.Module):
    def __init__(self, c_in, c_out, hops=2, use_graph=True):
        super().__init__()
        self.hops = hops if use_graph else 0
        self.lin = nn.Linear(c_in * (1 + 2 * self.hops), c_out)

    def forward(self, x, Af, Ab):              # x [B, C, T, N]
        feats = [x]
        if self.hops:
            xf, xb = x, x
            for _ in range(self.hops):
                xf = torch.einsum("bnm,bctm->bctn", Af, xf)
                xb = torch.einsum("bnm,bctm->bctn", Ab, xb)
                feats += [xf, xb]
        h = torch.cat(feats, dim=1).permute(0, 2, 3, 1)  # [B, T, N, C*]
        return self.lin(h).permute(0, 3, 1, 2)


class STConvBlock(nn.Module):
    def __init__(self, c_in, c_t, c_s, kt, hops, use_graph, dropout):
        super().__init__()
        self.t1 = TemporalGLU(c_in, c_t, kt)
        self.g = DirectedGraphConv(c_t, c_s, hops, use_graph)
        self.t2 = TemporalGLU(c_s, c_t, kt)
        self.norm = nn.BatchNorm2d(c_t)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, Af, Ab):
        x = self.t1(x)
        x = torch.relu(self.g(x, Af, Ab))
        x = self.t2(x)
        return self.drop(self.norm(x))


class STGCN(nn.Module):
    def __init__(self, c_in, t_in, n_out, hidden=64, spatial=16, kt=3, hops=2,
                 use_graph=True, dropout=0.1):
        super().__init__()
        self.b1 = STConvBlock(c_in, hidden, spatial, kt, hops, use_graph, dropout)
        self.b2 = STConvBlock(hidden, hidden, spatial, kt, hops, use_graph, dropout)
        t_left = t_in - 4 * (kt - 1)
        assert t_left >= 1, "input window too short for two ST-Conv blocks"
        self.out_t = nn.Conv2d(hidden, hidden, (t_left, 1))
        self.out = nn.Conv2d(hidden, n_out, 1)

    def forward(self, x, Af, Ab):              # x [B, C, T, N]
        x = self.b1(x, Af, Ab)
        x = self.b2(x, Af, Ab)
        x = Fn.relu(self.out_t(x))             # [B, H, 1, N]
        return self.out(x)[:, :, 0, :]         # [B, n_out, N]
