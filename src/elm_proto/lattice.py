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
    "skin_mm": (0.0, 0.8),            # thickness of a denser outer skin (sides and top)
    "skin_density": (0.4, 1.0),       # node spacing multiplier inside the skin (<1 = denser)
    "node_bulb": (1.0, 2.2),          # node sphere radius / thickest strut at that node (water reservoirs)
    "aniso_z": (0.6, 1.6),            # >1 prefers vertical struts (wicking paths), <1 horizontal
    "flow_adapt": (0.0, 1.0),         # Physarum-style growth: 0 = off, 1 = radii fully set by water flow
    # space-colonization channels (Runions et al. 2007) grown from the hydration sources
    "sc_strength": (0.0, 1.0),        # 0 = off; sets how many demand attractors the channels chase
    "sc_radius_um": (103.0, 190.0),   # open bore radius of a capillary channel at its tips
    "sc_influence_mm": (0.8, 3.0),    # how far an attractor can pull a channel tip
    "sc_pipe_exp": (2.0, 3.0),        # Murray-style branching: r_parent^n = sum r_child^n
}
FIELD_BOUNDS = {"radius_field": (-0.5, 0.5), "spacing_field": (-0.35, 0.35), "demand_field": (0.0, 1.0)}
N_REGIONS = 8  # octants: index = 4*ix + 2*iy + iz, each 0 (low) or 1 (high)


@dataclass(frozen=True)
class Genome:
    spacing_mm: float = 1.0
    spacing_grad_z: float = 0.0
    radius_um: float = 180.0
    radius_grad_z: float = 0.0
    radius_grad_core: float = 0.0
    connectivity: float = 5.0
    jitter: float = 0.5
    skin_mm: float = 0.0
    skin_density: float = 1.0
    node_bulb: float = 1.0
    aniso_z: float = 1.0
    flow_adapt: float = 0.0
    sc_strength: float = 0.0
    sc_radius_um: float = 120.0
    sc_influence_mm: float = 1.5
    sc_pipe_exp: float = 2.5
    # per-region grading: one multiplier offset per octant, blended smoothly between octants
    radius_field: tuple = (0.0,) * N_REGIONS
    spacing_field: tuple = (0.0,) * N_REGIONS
    demand_field: tuple = (0.5,) * N_REGIONS   # where channels should reach (written by agents)
    seed: int = 0

    def clipped(self) -> "Genome":
        vals = {k: float(np.clip(getattr(self, k), *BOUNDS[k])) for k in BOUNDS}
        for k, (lo, hi) in FIELD_BOUNDS.items():
            vals[k] = tuple(float(np.clip(v, lo, hi)) for v in getattr(self, k))
        return replace(self, **vals)

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in FIELD_BOUNDS:
            d[k] = list(d[k])
        return d


@dataclass
class Lattice:
    nodes: np.ndarray   # (n, 3) mm
    edges: np.ndarray   # (m, 2) int
    radii: np.ndarray   # (m,) um
    size_mm: float
    node_radii: np.ndarray | None = None  # (n,) um, node spheres
    kind: np.ndarray | None = None        # (m,) 0 = background strut, 1 = hollow capillary channel (radius = bore)
    wall_um: float = 206.0                # channel wall thickness (printable minimum feature)
    sources: np.ndarray | None = None     # (k, 2) mm hydration points on the base

    def to_json(self) -> dict:
        out = {
            "units": {"nodes": "mm", "radii": "um"},
            "size_mm": self.size_mm,
            "nodes": self.nodes.round(5).tolist(),
            "edges": self.edges.tolist(),
            "radii_um": self.radii.round(2).tolist(),
        }
        if self.kind is not None:
            out["edge_kind"] = self.kind.tolist()
        if self.sources is not None:
            out["hydration_sources_mm"] = self.sources.round(4).tolist()
        if self.node_radii is not None:
            out["node_radii_um"] = self.node_radii.round(2).tolist()
        return out


def _norm_coords(p: np.ndarray, size: float):
    zn = p[..., 2] / size * 2 - 1                      # -1 base .. +1 top
    c = size / 2
    rn = np.sqrt((p[..., 0] - c) ** 2 + (p[..., 1] - c) ** 2) / (c * np.sqrt(2))
    return zn, np.clip(rn, 0, 1)                        # 0 axis .. 1 corner


def region_anchors(size: float) -> np.ndarray:
    a = np.array([0.25, 0.75]) * size
    return np.array([[a[i], a[j], a[k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def region_weights(p: np.ndarray, size: float) -> np.ndarray:
    """Smooth partition of unity over the 8 octants, shape (..., 8)."""
    A = region_anchors(size)
    d2 = ((p[..., None, :] - A) ** 2).sum(-1)
    w = np.exp(-d2 / (2 * (0.3 * size) ** 2))
    return w / w.sum(-1, keepdims=True)


def region_index(shape, voxel_um: float) -> np.ndarray:
    """Octant index for every voxel of a grid."""
    idx = [(np.arange(n) * 2 // n) for n in shape]
    I, J, K = np.meshgrid(*idx, indexing="ij")
    return 4 * I + 2 * J + K


def field_multiplier(coeffs, p: np.ndarray, size: float) -> np.ndarray:
    return 1 + region_weights(p, size) @ np.asarray(coeffs, float)


def _skin_factor(g: Genome, p: np.ndarray, size: float) -> np.ndarray:
    if g.skin_mm <= 1e-6 or g.skin_density >= 0.999:
        return np.ones(p.shape[:-1])
    d = np.minimum.reduce([p[..., 0], size - p[..., 0], p[..., 1], size - p[..., 1], size - p[..., 2]])
    s = 1 / (1 + np.exp((d - g.skin_mm) / 0.08))     # ~1 inside the skin, ~0 outside
    return 1 - (1 - g.skin_density) * s


def local_spacing(g: Genome, p: np.ndarray, size: float) -> np.ndarray:
    zn, _ = _norm_coords(p, size)
    return (g.spacing_mm * (1 + g.spacing_grad_z * zn) * field_multiplier(g.spacing_field, p, size)
            * _skin_factor(g, p, size))


def local_radius(g: Genome, p: np.ndarray, size: float) -> np.ndarray:
    zn, rn = _norm_coords(p, size)
    core = 1 - 2 * rn  # +1 on axis, -1 at corners
    return (g.radius_um * (1 + g.radius_grad_z * zn) * (1 + g.radius_grad_core * core)
            * field_multiplier(g.radius_field, p, size))


def generate(g: Genome, size_mm: float, min_radius_um: float, sources=None) -> Lattice:
    """Variable-density Poisson-disc nodes, Delaunay struts pruned to a target
    connectivity, then reconnected so the lattice is one printable piece.
    With hydration `sources` (k x 2, mm), the lattice is anchored on them, Physarum
    flow starts there, and space-colonization channels grow out of them."""
    rng = np.random.default_rng(g.seed)
    src = None if sources is None or len(sources) == 0 else np.asarray(sources, float)
    # 1. nodes by dart throwing with a position-dependent exclusion radius
    excl_frac = 0.85 - 0.45 * g.jitter
    est = int(3 * (size_mm / max(g.spacing_mm * (1 - abs(g.spacing_grad_z)) * 0.65 * min(1, g.skin_density + 0.2), 0.2)) ** 3) + 200
    cand = rng.uniform(0, size_mm, size=(min(est * 6, 60000), 3))
    excl = excl_frac * local_spacing(g, cand, size_mm)
    pts: list[np.ndarray] = []
    pts_r: list[float] = []
    if src is not None:   # anchor nodes sitting on the source pads
        for x, y in src:
            c = np.array([x, y, 0.12])
            pts.append(c)
            pts_r.append(float(0.6 * local_spacing(g, c[None], size_mm)[0]))
    tree_pts = np.asarray(pts) if pts else np.empty((0, 3))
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
    scale = np.array([1.0, 1.0, 1.0 / g.aniso_z])  # vertical struts look shorter when aniso_z > 1
    tri = Delaunay(nodes * scale)
    s = tri.simplices
    e = np.vstack([s[:, [0, 1]], s[:, [0, 2]], s[:, [0, 3]], s[:, [1, 2]], s[:, [1, 3]], s[:, [2, 3]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    length = np.linalg.norm((nodes[e[:, 0]] - nodes[e[:, 1]]) * scale, axis=1)
    mid = 0.5 * (nodes[e[:, 0]] + nodes[e[:, 1]])
    ok = length <= 1.7 * local_spacing(g, mid, size_mm) * max(1.0, 1.0 / g.aniso_z)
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

    # 4. graded strut radii and node reservoirs
    mid = 0.5 * (nodes[e[:, 0]] + nodes[e[:, 1]])
    r = np.maximum(local_radius(g, mid, size_mm), min_radius_um)
    if g.flow_adapt > 0.01:
        r_flow = physarum_radii(nodes, e, r, size_mm, local_spacing(g, nodes, size_mm), min_radius_um,
                                src_idx=None if src is None else np.arange(len(src)))
        r = (1 - g.flow_adapt) * r + g.flow_adapt * r_flow
    node_r = np.zeros(len(nodes))
    np.maximum.at(node_r, e[:, 0], r)
    np.maximum.at(node_r, e[:, 1], r)
    node_r = node_r * g.node_bulb
    kind = np.zeros(len(e), int)
    e = e.astype(int)
    # 5. space-colonization channels from the sources toward demand
    if src is not None and g.sc_strength > 0.02:
        cn, ce, cr = space_colonization(g, src, size_mm, min_radius_um, rng)
        if len(ce):
            off = len(nodes)
            # channel roots coincide with the anchor nodes (first len(src) nodes)
            ce = np.where(ce < len(src), ce, ce - len(src) + off)
            nodes = np.vstack([nodes, cn[len(src):]])
            e = np.vstack([e, ce])
            r = np.concatenate([r, cr])
            nr = np.zeros(len(nodes))
            nr[: len(node_r)] = node_r
            np.maximum.at(nr, ce[:, 1], cr + 2 * min_radius_um)   # channel joints: outer wall
            node_r = nr
            kind = np.concatenate([kind, np.ones(len(ce), int)])
    return Lattice(nodes=nodes, edges=e, radii=r, size_mm=size_mm, node_radii=node_r, kind=kind,
                   sources=src, wall_um=2 * min_radius_um)


def space_colonization(g: Genome, src: np.ndarray, size: float, min_r_um: float, rng,
                       step_mm: float = 0.25, kill_mm: float = 0.4, max_iter: int = 80):
    """Grow branching channels from the source points toward attractors sampled
    where the demand field is high (Runions et al. 2007). Returns
    (nodes, edges, radii_um); the first len(src) nodes are the roots."""
    n_attr = int(10 + 150 * g.sc_strength)
    cand = rng.uniform(0, size, (n_attr * 8, 3))
    dem = region_weights(cand, size) @ np.asarray(g.demand_field, float)
    prob = 0.1 + 0.9 * np.clip(dem, 0, 1)
    attr = cand[rng.random(len(cand)) < prob / prob.max() * 0.25][:n_attr]
    nodes = [np.array([x, y, 0.12]) for x, y in src]
    parent = [-1] * len(nodes)
    alive = np.ones(len(attr), bool)
    di = g.sc_influence_mm
    for _ in range(max_iter):
        if not alive.any():
            break
        T = np.asarray(nodes)
        tree = cKDTree(T)
        A = attr[alive]
        d, nearest = tree.query(A, distance_upper_bound=di)
        pulled = np.isfinite(d)
        if not pulled.any():
            break
        grow = {}
        for a, ni in zip(A[pulled], nearest[pulled]):
            v = a - T[ni]
            grow.setdefault(ni, []).append(v / (np.linalg.norm(v) + 1e-9))
        added = 0
        for ni, vs in grow.items():
            dirv = np.sum(vs, axis=0)
            if np.linalg.norm(dirv) < 1e-6:
                continue
            new = np.clip(T[ni] + step_mm * dirv / np.linalg.norm(dirv), 0.05, size - 0.05)
            if np.min(np.linalg.norm(T - new, axis=1)) < 0.5 * step_mm:
                continue
            nodes.append(new); parent.append(ni); added += 1
        if not added:
            break
        T = np.asarray(nodes)
        dk, _ = cKDTree(T).query(attr, distance_upper_bound=kill_mm)
        alive &= ~np.isfinite(dk)
    nodes = np.asarray(nodes)
    parent = np.asarray(parent)
    child = np.where(parent >= 0)[0]
    if len(child) == 0:
        return nodes, np.empty((0, 2), int), np.empty(0)
    # Murray-style radii: count leaves below each node, r = r_tip * leaves^(1/n)
    leaves = np.zeros(len(nodes))
    is_parent = np.zeros(len(nodes), bool)
    is_parent[parent[child]] = True
    leaves[~is_parent] = 1
    for i in range(len(nodes) - 1, -1, -1):   # children always come after their parent
        if parent[i] >= 0:
            leaves[parent[i]] += leaves[i]
    # bores stay capillary (diameter below ~400 um) so the channel always wicks
    r_node = np.minimum(g.sc_radius_um * leaves ** (1.0 / g.sc_pipe_exp), max(190.0, g.sc_radius_um))
    edges = np.stack([parent[child], child], 1)
    radii = r_node[child]
    return nodes, edges.astype(int), radii


def physarum_radii(nodes, e, r_um, size, spacing, min_r_um, iters=20, mu=0.9, src_idx=None):
    """Physarum-style adaptation (Tero et al. 2010) of strut radii on a fixed graph.

    Water enters at the wetted base and leaves where the lattice loses it to
    air (nodes near the sides and top). Struts that carry more of that flow
    thicken; idle struts thin toward the printable minimum. Total gel volume is
    held constant, so the result redistributes material rather than adding it.
    Conductance of a gel strut for diffusive transport ~ r^2 / L.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve

    n = len(nodes)
    L = np.linalg.norm(nodes[e[:, 0]] - nodes[e[:, 1]], axis=1) + 1e-9
    vol0 = float((r_um**2 * L).sum())
    z = nodes[:, 2]
    side = np.minimum.reduce([nodes[:, 0], size - nodes[:, 0], nodes[:, 1], size - nodes[:, 1], size - z])
    if src_idx is not None and len(src_idx):
        src = np.zeros(n, bool)
        anchors = nodes[src_idx]
        dmin = np.min(np.linalg.norm(nodes[:, None, :] - anchors[None], axis=2), axis=1)
        src = dmin < 0.6 * np.atleast_1d(spacing).mean()
        src[src_idx] = True
    else:
        src = z < 0.6 * spacing
    snk = (side < 0.6 * spacing) & ~src
    if src.sum() == 0 or snk.sum() == 0:
        return r_um
    b = np.zeros(n)
    b[src] = 1.0 / src.sum()
    b[snk] = -1.0 / snk.sum()
    D = r_um**2 / L
    r = r_um.copy()
    for _ in range(iters):
        w = D / L
        A = csr_matrix((np.concatenate([w, w, -w, -w]),
                        (np.concatenate([e[:, 0], e[:, 1], e[:, 0], e[:, 1]]),
                         np.concatenate([e[:, 0], e[:, 1], e[:, 1], e[:, 0]]))), shape=(n, n))
        A = A + csr_matrix((np.full(n, 1e-9 * w.mean()), (np.arange(n), np.arange(n))), shape=(n, n))
        pot = spsolve(A.tocsc(), b)
        Q = np.abs(w * (pot[e[:, 0]] - pot[e[:, 1]]))
        D = 0.5 * D + 0.5 * (Q / (Q.max() + 1e-30)) ** mu * D.max()
        r = np.sqrt(np.maximum(D * L, 1e-12))
        r *= np.sqrt(vol0 / float((r**2 * L).sum()))   # conserve strut volume
        r = np.maximum(r, min_r_um)
        D = r**2 / L
    return np.minimum(r, 3 * r_um.max())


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
    kind = lat.kind if lat.kind is not None else np.zeros(len(lat.edges), int)
    bores = []
    for (i, j), r_um, kd in zip(lat.edges, lat.radii, kind):
        a, b = lat.nodes[i], lat.nodes[j]
        if kd == 1:   # hollow channel: solid wall now, open bore carved at the end
            bores.append((a, b, max(r_um / 1000.0, floor_r)))
            r_um = r_um + lat.wall_um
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
    if lat.node_radii is not None:
        for c, r_um in zip(lat.nodes, lat.node_radii):  # bulb 1.0 just rounds the joint
            r = max(r_um / 1000.0, floor_r)
            lo = np.maximum(np.floor((c - r) / h).astype(int), 0)
            hi = np.minimum(np.ceil((c + r) / h).astype(int) + 1, n)
            ix, iy, iz = [np.arange(lo[d], hi[d]) for d in range(3)]
            if min(len(ix), len(iy), len(iz)) == 0:
                continue
            X, Y, Z = np.meshgrid(ix, iy, iz, indexing="ij")
            P = (np.stack([X, Y, Z], -1).reshape(-1, 3) + 0.5) * h
            inside = np.linalg.norm(P - c, axis=1) <= r
            solid[X.ravel()[inside], Y.ravel()[inside], Z.ravel()[inside]] = True
    for a, b, r in bores:
        lo = np.maximum(np.floor((np.minimum(a, b) - r) / h).astype(int), 0)
        hi = np.minimum(np.ceil((np.maximum(a, b) + r) / h).astype(int) + 1, n)
        ix, iy, iz = [np.arange(lo[d], hi[d]) for d in range(3)]
        if min(len(ix), len(iy), len(iz)) == 0:
            continue
        X, Y, Z = np.meshgrid(ix, iy, iz, indexing="ij")
        P = (np.stack([X, Y, Z], -1).reshape(-1, 3) + 0.5) * h
        inside = _seg_dist(P, a, b) <= r
        solid[X.ravel()[inside], Y.ravel()[inside], Z.ravel()[inside]] = False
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
