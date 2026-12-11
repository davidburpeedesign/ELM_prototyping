"""Stochastic, graded beam-and-node lattices and their voxelization."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree

# Genome bounds: (low, high). The optimizer and agents keep genes inside these.
BOUNDS = {
    "spacing_mm": (0.45, 2.0),        # mean node spacing
    "spacing_grad_z": (-0.6, 0.6),    # +: sparser at the top, denser at the base
    "radius_um": (103.0, 450.0),      # mean strut radius
    "radius_grad_z": (-0.6, 0.6),     # +: thicker struts at the top
    "radius_grad_core": (-0.6, 0.6),  # +: thicker struts in the core than at the skin
    "connectivity": (3.0, 8.0),       # struts kept per node (before repair)
    "jitter": (0.0, 1.0),             # 0 = evenly spread nodes, 1 = highly irregular
}


@dataclass(frozen=True)
class Genome:
    spacing_mm: float = 1.0
    spacing_grad_z: float = 0.0
    radius_um: float = 180.0
    radius_grad_z: float = 0.0
    radius_grad_core: float = 0.0
    connectivity: float = 5.0
    jitter: float = 0.5
    seed: int = 0

    def clipped(self) -> "Genome":
        vals = {k: float(np.clip(getattr(self, k), *BOUNDS[k])) for k in BOUNDS}
        return replace(self, **vals)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Lattice:
    nodes: np.ndarray   # (n, 3) mm
    edges: np.ndarray   # (m, 2) int
    radii: np.ndarray   # (m,) um
    size_mm: float

    def to_json(self) -> dict:
        return {
            "units": {"nodes": "mm", "radii": "um"},
            "size_mm": self.size_mm,
            "nodes": self.nodes.round(5).tolist(),
            "edges": self.edges.tolist(),
            "radii_um": self.radii.round(2).tolist(),
        }


def _norm_coords(p: np.ndarray, size: float):
    zn = p[..., 2] / size * 2 - 1                      # -1 base .. +1 top
    c = size / 2
    rn = np.sqrt((p[..., 0] - c) ** 2 + (p[..., 1] - c) ** 2) / (c * np.sqrt(2))
    return zn, np.clip(rn, 0, 1)                        # 0 axis .. 1 corner


def local_spacing(g: Genome, p: np.ndarray, size: float) -> np.ndarray:
    zn, _ = _norm_coords(p, size)
    return g.spacing_mm * (1 + g.spacing_grad_z * zn)


def generate(g: Genome, size_mm: float, min_radius_um: float) -> Lattice:
    """Variable-density Poisson-disc nodes, Delaunay struts pruned to a target
    connectivity, then reconnected so the lattice is one printable piece."""
    rng = np.random.default_rng(g.seed)
    # 1. nodes by dart throwing with a position-dependent exclusion radius
    excl_frac = 0.85 - 0.45 * g.jitter
    est = int(3 * (size_mm / max(g.spacing_mm * (1 - abs(g.spacing_grad_z)), 0.2)) ** 3) + 200
    cand = rng.uniform(0, size_mm, size=(min(est * 6, 60000), 3))
    excl = excl_frac * local_spacing(g, cand, size_mm)
    pts: list[np.ndarray] = []
    pts_r: list[float] = []
    tree_pts = np.empty((0, 3))
    for i in range(len(cand)):
        c = cand[i]
        if len(pts):
            d = np.linalg.norm(tree_pts - c, axis=1)
            if np.any(d < np.minimum(excl[i], np.asarray(pts_r))):
                continue
        pts.append(c)
        pts_r.append(excl[i])
        tree_pts = np.asarray(pts)
    nodes = np.asarray(pts)

    # 2. candidate struts from Delaunay, pruned by length and per-node degree
    tri = Delaunay(nodes)
    s = tri.simplices
    e = np.vstack([s[:, [0, 1]], s[:, [0, 2]], s[:, [0, 3]], s[:, [1, 2]], s[:, [1, 3]], s[:, [2, 3]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    length = np.linalg.norm(nodes[e[:, 0]] - nodes[e[:, 1]], axis=1)
    mid = 0.5 * (nodes[e[:, 0]] + nodes[e[:, 1]])
    ok = length <= 1.7 * local_spacing(g, mid, size_mm)
    e_all, len_all = e, length
    e, length = e[ok], length[ok]
    k = int(round(g.connectivity))
    keep = np.zeros(len(e), bool)
    order = np.argsort(length)
    count = np.zeros(len(nodes), int)
    for idx in order:
        a, b = e[idx]
        if count[a] < k or count[b] < k:
            keep[idx] = True
            count[a] += 1
            count[b] += 1
    e = e[keep]

    # 3. reconnect: add the shortest Delaunay edges that join separate pieces
    n = len(nodes)
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    ncomp, labels = connected_components(adj, directed=False)
    if ncomp > 1:
        cross = labels[e_all[:, 0]] != labels[e_all[:, 1]]
        ce, cl = e_all[cross], len_all[cross]
        comp_graph = coo_matrix((cl, (labels[ce[:, 0]], labels[ce[:, 1]])), shape=(ncomp, ncomp)).tocsr()
        # keep the shortest edge per component pair, then MST over components
        best = {}
        for (a, b), L in zip(ce, cl):
            key = tuple(sorted((labels[a], labels[b])))
            if key not in best or L < best[key][1]:
                best[key] = ((a, b), L)
        rows = [k_[0] for k_ in best]; cols = [k_[1] for k_ in best]; w = [v[1] for v in best.values()]
        mst = minimum_spanning_tree(coo_matrix((w, (rows, cols)), shape=(ncomp, ncomp))).tocoo()
        add = [best[tuple(sorted((r, c)))][0] for r, c in zip(mst.row, mst.col)]
        if add:
            e = np.vstack([e, np.asarray(add)])
        del comp_graph

    # 4. graded strut radii
    mid = 0.5 * (nodes[e[:, 0]] + nodes[e[:, 1]])
    zn, rn = _norm_coords(mid, size_mm)
    core = 1 - 2 * rn  # +1 on axis, -1 at corners
    r = g.radius_um * (1 + g.radius_grad_z * zn) * (1 + g.radius_grad_core * core)
    r = np.maximum(r, min_radius_um)
    return Lattice(nodes=nodes, edges=e.astype(int), radii=r, size_mm=size_mm)


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def voxelize(lat: Lattice, voxel_um: float) -> np.ndarray:
    """Boolean gel mask on a cubic grid (index order x, y, z)."""
    h = voxel_um / 1000.0
    n = int(round(lat.size_mm / h))
    solid = np.zeros((n, n, n), bool)
    floor_r = 0.55 * h  # keeps sub-voxel struts connected on coarse grids
    for (i, j), r_um in zip(lat.edges, lat.radii):
        a, b = lat.nodes[i], lat.nodes[j]
        r = max(r_um / 1000.0, floor_r)
        lo = np.maximum(np.floor((np.minimum(a, b) - r) / h).astype(int), 0)
        hi = np.minimum(np.ceil((np.maximum(a, b) + r) / h).astype(int) + 1, n)
        ix, iy, iz = [np.arange(lo[d], hi[d]) for d in range(3)]
        if min(len(ix), len(iy), len(iz)) == 0:
            continue
        X, Y, Z = np.meshgrid(ix, iy, iz, indexing="ij")
        P = (np.stack([X, Y, Z], -1).reshape(-1, 3) + 0.5) * h
        inside = _seg_dist(P, a, b) <= r
        solid[X.ravel()[inside], Y.ravel()[inside], Z.ravel()[inside]] = True
    return solid


def strut_gap_violations(lat: Lattice, min_gap_um: float) -> tuple[int, float]:
    """Count pairs of non-touching struts closer than the printable gap.
    Returns (violations, smallest gap in um)."""
    nodes, e = lat.nodes, lat.edges
    a, b = nodes[e[:, 0]], nodes[e[:, 1]]
    mid = 0.5 * (a + b)
    half = 0.5 * np.linalg.norm(b - a, axis=1)
    tree = cKDTree(mid)
    reach = 2 * half.max() + 2 * lat.radii.max() / 1000 + min_gap_um / 1000
    pairs = tree.query_pairs(reach, output_type="ndarray")
    if len(pairs) == 0:
        return 0, float("inf")
    shared = (e[pairs[:, 0], None, :] == e[pairs[:, 1], :, None]).any(axis=(1, 2))
    pairs = pairs[~shared]
    if len(pairs) == 0:
        return 0, float("inf")
    d = _segseg(a[pairs[:, 0]], b[pairs[:, 0]], a[pairs[:, 1]], b[pairs[:, 1]])
    gap = d * 1000 - lat.radii[pairs[:, 0]] - lat.radii[pairs[:, 1]]
    # gap <= 0 means the struts fuse, which prints fine; a thin open slit does not
    slit = (gap > 0) & (gap < min_gap_um)
    open_gaps = gap[gap > 0]
    return int(slit.sum()), float(open_gaps.min()) if len(open_gaps) else float("inf")


def _segseg(p1, q1, p2, q2):
    """Vectorised closest distance between segment pairs."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(1); e = (d2 * d2).sum(1); f = (d2 * r).sum(1)
    c = (d1 * r).sum(1); b = (d1 * d2).sum(1)
    denom = a * e - b * b
    s = np.where(denom > 1e-12, np.clip((b * f - c * e) / np.where(denom > 1e-12, denom, 1), 0, 1), 0)
    t = (b * s + f) / np.where(e > 1e-12, e, 1)
    t_c = np.clip(t, 0, 1)
    s = np.where(t < 0, np.clip(-c / np.where(a > 1e-12, a, 1), 0, 1), np.where(t > 1, np.clip((b - c) / np.where(a > 1e-12, a, 1), 0, 1), s))
    c1 = p1 + d1 * s[:, None]; c2 = p2 + d2 * t_c[:, None]
    return np.linalg.norm(c1 - c2, axis=1)
