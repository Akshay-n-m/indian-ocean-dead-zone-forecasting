"""Directed, current-weighted ocean graph (NumPy version).

Nodes are ocean grid cells. For every node i we look at its 8 grid neighbours j.
An edge j -> i exists when the surface current at j flows *towards* i, with weight

    w(j -> i) = max(0, u_j * e_x + v_j * e_y)

where (e_x, e_y) is the unit vector pointing from j to i (x = east, y = north).
Each node also keeps a self-loop, and rows are normalised so that row i of A
is a weighted average of node i and its upstream neighbours. This is exactly the
row-wise aggregation Z_i = sum_j A[i, j] X_j computed by the SpMM kernels.

Grid convention: row index increases northwards (latitude ascending), column
index increases eastwards (longitude ascending), as in Copernicus files.
"""
import numpy as np

OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
SELF_WEIGHT = 0.1  # m/s-equivalent weight of "the water already here"


def edge_structure(node_rows, node_cols, H, W):
    """All candidate edges src -> dst between 8-neighbouring nodes.

    Returns src, dst (int arrays) and ex, ey: unit vector from src to dst.
    """
    N = len(node_rows)
    index = -np.ones((H, W), dtype=np.int64)
    index[node_rows, node_cols] = np.arange(N)
    src, dst, ex, ey = [], [], [], []
    for dr, dc in OFFSETS:
        r = node_rows + dr
        c = node_cols + dc
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        nb = np.full(N, -1, dtype=np.int64)
        nb[ok] = index[r[ok], c[ok]]
        has = nb >= 0
        length = np.hypot(dr, dc)
        # neighbour nb (source) sits at (+dr, +dc); direction source -> node is (-dc, -dr)
        src.append(nb[has])
        dst.append(np.nonzero(has)[0])
        ex.append(np.full(has.sum(), -dc / length))
        ey.append(np.full(has.sum(), -dr / length))
    return (np.concatenate(src), np.concatenate(dst),
            np.concatenate(ex).astype(np.float32), np.concatenate(ey).astype(np.float32))


def edge_weights(u, v, src, ex, ey):
    """Flow of the source node's current towards the destination (>= 0)."""
    return np.maximum(0.0, u[src] * ex + v[src] * ey).astype(np.float32)


def dense_adjacency(N, src, dst, w, self_weight=SELF_WEIGHT):
    """Row-normalised dense forward adjacency (small graphs only)."""
    A = np.zeros((N, N), dtype=np.float32)
    A[dst, src] = w
    A[np.arange(N), np.arange(N)] += self_weight
    return A / A.sum(axis=1, keepdims=True)


def to_csr(N, src, dst, w, self_weight=SELF_WEIGHT, prune=True):
    """Row-normalised CSR (rowPtr, colInd, val) with rows = destination nodes."""
    keep = w > 0 if prune else np.ones_like(w, dtype=bool)
    rows = np.concatenate([dst[keep], np.arange(N)])
    cols = np.concatenate([src[keep], np.arange(N)])
    vals = np.concatenate([w[keep], np.full(N, self_weight, dtype=np.float32)])
    order = np.lexsort((cols, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    row_ptr = np.zeros(N + 1, dtype=np.int64)
    np.add.at(row_ptr, rows + 1, 1)
    row_ptr = np.cumsum(row_ptr)
    sums = np.add.reduceat(vals, row_ptr[:-1])
    vals = vals / np.repeat(sums, np.diff(row_ptr))
    return row_ptr.astype(np.int32), cols.astype(np.int32), vals.astype(np.float32)


def csr_spmm(row_ptr, col_ind, val, X):
    """Reference Y = A X for CSR A (used in tests)."""
    N = len(row_ptr) - 1
    Y = np.zeros((N, X.shape[1]), dtype=np.float64)
    for i in range(N):
        s, e = row_ptr[i], row_ptr[i + 1]
        Y[i] = val[s:e] @ X[col_ind[s:e]]
    return Y
