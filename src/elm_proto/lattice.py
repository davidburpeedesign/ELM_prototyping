"""Lattices grown from the hydration sources, and their voxelization.

There is no pre-made network. Struts grow out of the hydration point sources by
space colonization (Runions et al. 2007): attractor points are scattered where
the design needs material, and branch tips step toward the attractors that pull
on them. Tips that meet other branches fuse (anastomosis), which closes loops and
turns the trees into a lattice. Radii follow a Murray-style pipe law and can then
adapt to water flow (Physarum, Tero et al. 2010). Where attractors go is set by a
coarse per-region demand field and a finer need map; both are written by the
agents from the simulated hydration, nutrient, livability and growth fields.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Genome bounds: (low, high). The optimizer and agents keep genes inside these.
BOUNDS = {
    "attractor_density": (1.0, 20.0),  # attractors per mm3: how much material the growth reaches for
    "influence_mm": (0.6, 3.0),       # how far an attractor pulls a branch tip
    "kill_mm": (0.25, 0.9),           # an attractor is satisfied once a branch gets this close
    "step_mm": (0.2, 0.5),            # growth step (strut length)
    "tropism": (-0.6, 0.6),           # +: branches prefer to climb, -: to spread sideways
    "height_bias": (-0.8, 0.8),       # +: more attractors high up, -: near the base
    "link_mm": (0.0, 1.4),            # tips fuse with other branches within this distance (0 = pure trees)
    "link_per_node": (0.0, 3.0),      # how many fusions a node may make
    "tip_radius_um": (103.0, 260.0),  # radius of the finest branches
    "pipe_exp": (2.0, 3.5),           # Murray-style branching: r_parent^n = sum r_child^n
    "radius_cap_um": (180.0, 450.0),  # thickest allowed trunk
    "hollow_trunks": (0.0, 0.6),      # share of the most-fed trunks printed as hollow capillaries
    "flow_adapt": (0.0, 1.0),         # Physarum flow adaptation of radii after growth
    "node_bulb": (1.0, 2.0),          # node sphere radius / thickest strut at that node (water reservoirs)
    "need_gain": (0.0, 1.0),          # how much the fine need map (vs. the regional demand) places attractors
    # grown geometry mode: the printed part is only a feeding scaffold, the rest is grown
    "scaffold_density": (0.3, 4.0),   # attractors per mm3 for the printed feeding scaffold
    "grow_steps": (6.0, 40.0),        # growth layers added
    "grow_oxygen_exp": (0.5, 4.0),    # how sharply growth follows oxygen: the branchiness exponent
    "grow_noise": (0.0, 0.8),         # randomness at the growth front
    "grow_fraction": (0.02, 0.20),    # share of the front that advances each layer
    "grow_supply_mm": (0.3, 3.0),     # wicking length of medium through the grown solid
}
FIELD_BOUNDS = {"demand_field": (0.0, 1.0)}
N_REGIONS = 8  # octants of the domain: index = 4*ix + 2*iy + iz, each 0 (low) or 1 (high)
NEED_CELL_MM = 1.0   # need-map cell size


@dataclass(frozen=True)
class Genome:
    attractor_density: float = 6.0
    influence_mm: float = 1.5
    kill_mm: float = 0.45
    step_mm: float = 0.3
    tropism: float = 0.15
    height_bias: float = 0.0
    link_mm: float = 0.7
    link_per_node: float = 1.5
    tip_radius_um: float = 120.0
    pipe_exp: float = 2.6
    radius_cap_um: float = 300.0
    hollow_trunks: float = 0.0
    flow_adapt: float = 0.0
    node_bulb: float = 1.2
    need_gain: float = 0.0
    scaffold_density: float = 1.5
    grow_steps: float = 24.0
    grow_oxygen_exp: float = 1.5
    grow_noise: float = 0.3
    grow_fraction: float = 0.08
    grow_supply_mm: float = 1.2
    demand_field: tuple = (0.5,) * N_REGIONS   # where growth should reach, by region (written by agents)
    need_map: tuple = ()                       # finer need map, 1 mm cells, flattened (written by agents)
    need_shape: tuple = ()
    seed: int = 0

    def clipped(self) -> "Genome":
        vals = {k: float(np.clip(getattr(self, k), *BOUNDS[k])) for k in BOUNDS}
        for k, (lo, hi) in FIELD_BOUNDS.items():
            vals[k] = tuple(float(np.clip(v, lo, hi)) for v in getattr(self, k))
        return replace(self, **vals)

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in (*FIELD_BOUNDS, "need_map", "need_shape"):
            d[k] = list(d[k])
        return d


@dataclass
class Lattice:
    nodes: np.ndarray   # (n, 3) mm
    edges: np.ndarray   # (m, 2) int
    radii: np.ndarray   # (m,) um
    size_mm: tuple      # (x, y, z) mm
    node_radii: np.ndarray | None = None  # (n,) um, node spheres
    kind: np.ndarray | None = None        # (m,) 0 = solid strut, 1 = hollow capillary (radius = bore)
    sources: np.ndarray | None = None     # (k, 2) mm hydration points on the base
    wall_um: float = 206.0                # hollow capillary wall thickness

    def to_json(self) -> dict:
        out = {
            "units": {"nodes": "mm", "radii": "um"},
            "size_mm": list(map(float, self.size_mm)),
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


def as_size(size) -> np.ndarray:
    return np.broadcast_to(np.asarray(size, float), (3,)).copy()


def region_anchors(size) -> np.ndarray:
    S = as_size(size)
    a = np.array([0.25, 0.75])
    return np.array([[a[i] * S[0], a[j] * S[1], a[k] * S[2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def region_weights(p: np.ndarray, size) -> np.ndarray:
    """Smooth partition of unity over the 8 octants, shape (..., 8)."""
    S = as_size(size)
    A = region_anchors(S)
    d2 = (((p[..., None, :] - A) / (0.3 * S)) ** 2).sum(-1)
    w = np.exp(-d2 / 2)
    return w / w.sum(-1, keepdims=True)


def region_index(shape, voxel_um: float = 0) -> np.ndarray:
    """Octant index for every voxel of a grid."""
    idx = [(np.arange(n) * 2 // n) for n in shape]
    I, J, K = np.meshgrid(*idx, indexing="ij")
    return 4 * I + 2 * J + K


def need_shape(size) -> tuple:
    return tuple(max(1, int(round(L / NEED_CELL_MM))) for L in as_size(size))


def need_at(g: Genome, p: np.ndarray, size) -> np.ndarray:
    """Need-map value at points (nearest 1 mm cell); 0.5 everywhere if no map yet."""
    if not g.need_map:
        return np.full(len(p), 0.5)
    shp = tuple(int(x) for x in g.need_shape)
    M = np.asarray(g.need_map, float).reshape(shp)
    S = as_size(size)
    idx = [np.clip((p[:, a] / S[a] * shp[a]).astype(int), 0, shp[a] - 1) for a in range(3)]
    return M[idx[0], idx[1], idx[2]]


def attractor_density(g: Genome, p: np.ndarray, size) -> np.ndarray:
    """Relative attractor density (0..1) at points: regional demand blended with the need map."""
    S = as_size(size)
    dem = region_weights(p, S) @ np.asarray(g.demand_field, float)
    d = (1 - g.need_gain) * dem + g.need_gain * need_at(g, p, S)
    zn = p[:, 2] / S[2] * 2 - 1
    d = np.clip(d, 0, 1) * np.clip(1 + g.height_bias * zn, 0.1, None)
    d = d / max(d.max(), 1e-9)
    return 0.03 + 0.97 * d**2


def _colonize(nodes: list, parent: list, attr: np.ndarray, g: "Genome", S: np.ndarray, max_iter: int):
    """Space colonization (Runions et al. 2007), extending `nodes`/`parent` in place."""
    alive = np.ones(len(attr), bool)
    up = np.array([0.0, 0.0, 1.0])
    lo, hi = np.full(3, 0.06), S - 0.06
    for _ in range(max_iter):
        if not alive.any():
            break
        T = np.asarray(nodes)
        A = attr[alive]
        d, nearest = cKDTree(T).query(A, distance_upper_bound=g.influence_mm)
        pulled = np.isfinite(d)
        if not pulled.any():
            break
        idx = nearest[pulled]
        v = A[pulled] - T[idx]
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        acc = np.zeros((len(T), 3))
        np.add.at(acc, idx, v)
        growers = np.unique(idx)
        dirs = acc[growers]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
        dirs = dirs + g.tropism * up
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
        new = np.clip(T[growers] + g.step_mm * dirs, lo, hi)
        dd, _ = cKDTree(T).query(new)
        ok = dd > 0.45 * g.step_mm
        if not ok.any():
            break
        for gi, nw in zip(growers[ok], new[ok]):
            nodes.append(nw); parent.append(int(gi))
        dk, _ = cKDTree(np.asarray(nodes)).query(attr, distance_upper_bound=g.kill_mm)
        alive &= ~np.isfinite(dk)


def generate(g: Genome, size_mm, min_radius_um: float, sources=None, max_iter: int = 260,
             max_pore_um: float = 1000.0) -> Lattice:
    """Grow a lattice from the hydration sources (space colonization + fusion)."""
    rng = np.random.default_rng(g.seed)
    S = as_size(size_mm)
    if sources is None or len(sources) == 0:
        src = rng.uniform(0.15, 0.85, (4, 2)) * S[:2]
    else:
        src = np.asarray(sources, float)
    # 1. attractors where the design needs material
    n_attr = int(min(g.attractor_density * S.prod(), 8000))
    cand = rng.uniform(0, 1, (n_attr * 6, 3)) * S
    keep = rng.random(len(cand)) < attractor_density(g, cand, S)
    attr = cand[keep]
    attr = attr[rng.permutation(len(attr))[:n_attr]]
    # 2. space colonization from the source roots
    nodes = [np.array([x, y, 0.12]) for x, y in src]
    parent = [-1] * len(nodes)
    _colonize(nodes, parent, attr, g, S, max_iter)
    # 2b. refill: any gap wider than the printable pore limit seeds new attractors
    gap = 0.5 * max_pore_um / 1000 + 0.5 * g.step_mm - g.tip_radius_um / 1000
    grid = np.stack(np.meshgrid(*[np.arange(0.15, L - 0.1, 0.25) for L in S], indexing="ij"), -1).reshape(-1, 3)
    for _ in range(3):
        d, _ = cKDTree(np.asarray(nodes)).query(grid)
        holes = grid[d > gap]
        if not len(holes):
            break
        _colonize(nodes, parent, holes, replace(g, influence_mm=max(g.influence_mm, 1.5),
                                               kill_mm=min(g.kill_mm, 0.8 * gap)), S, max_iter)
    nodes = np.asarray(nodes)
    parent = np.asarray(parent)
    n = len(nodes)
    child = np.where(parent >= 0)[0]
    tree_e = np.stack([parent[child], child], 1) if len(child) else np.empty((0, 2), int)
    # 3. Murray-style radii from the number of tips each branch feeds
    leaves = np.zeros(n)
    is_parent = np.zeros(n, bool)
    if len(child):
        is_parent[parent[child]] = True
    leaves[~is_parent] = 1
    for i in range(n - 1, -1, -1):          # children always come after their parent
        if parent[i] >= 0:
            leaves[parent[i]] += leaves[i]
    r_node = np.minimum(g.tip_radius_um * leaves ** (1.0 / g.pipe_exp), g.radius_cap_um)
    r_tree = np.maximum(r_node[child], min_radius_um) if len(child) else np.empty(0)
    # 4. fusion: tips and twigs join nearby branches of other lineages, closing loops
    links = []
    if g.link_mm > 0.05 and g.link_per_node >= 0.5 and n > 2:
        tree = cKDTree(nodes)
        pairs = tree.query_pairs(g.link_mm, output_type="ndarray")
        if len(pairs):
            # skip pairs that are already close along the tree (would make tiny triangles)
            adj = coo_matrix((np.ones(len(tree_e)), (tree_e[:, 0], tree_e[:, 1])), shape=(n, n)) if len(tree_e) else None
            L = np.linalg.norm(nodes[pairs[:, 0]] - nodes[pairs[:, 1]], axis=1)
            order = np.argsort(L)
            cap = int(round(g.link_per_node))
            used = np.zeros(n, int)
            depth_ok = _tree_hops_far(pairs, parent, min_hops=6)
            for k in order:
                a, b = pairs[k]
                if not depth_ok[k] or used[a] >= cap or used[b] >= cap:
                    continue
                # prefer joining tips (leaves) so branches end in junctions, like a lattice
                if not (leaves[a] <= 2 or leaves[b] <= 2):
                    continue
                links.append((a, b)); used[a] += 1; used[b] += 1
            del adj
    links = np.asarray(links, int).reshape(-1, 2)
    e = np.vstack([tree_e, links]).astype(int)
    r_link = (np.maximum(np.minimum(r_node[links[:, 0]], r_node[links[:, 1]]), min_radius_um)
              if len(links) else np.empty(0))
    r = np.concatenate([r_tree, r_link])
    # 5. one printable piece: join separate trees by their closest nodes
    e, r = _reconnect(nodes, e, r, min_radius_um, g.tip_radius_um)
    # 6. Physarum flow adaptation from the sources
    if g.flow_adapt > 0.01 and len(e):
        r_flow = physarum_radii(nodes, e, r, S, 2 * g.step_mm, min_radius_um, src_idx=np.arange(len(src)))
        r = (1 - g.flow_adapt) * r + g.flow_adapt * r_flow
    r = np.minimum(r, g.radius_cap_um)
    # 7. hollow capillary trunks: the branches that feed the most tips
    kind = np.zeros(len(e), int)
    if g.hollow_trunks > 0.02 and len(tree_e):
        feed = leaves[tree_e[:, 1]]
        cut = np.quantile(feed, 1 - g.hollow_trunks)
        hollow = np.zeros(len(e), bool)
        hollow[: len(tree_e)] = (feed >= max(cut, 3)) & (r[: len(tree_e)] >= min_radius_um + 1e-6)
        kind[hollow] = 1
        # bore stays capillary (diameter below ~380 um) and printable (>= min gap)
        r[hollow] = np.clip(r[hollow] - 2 * min_radius_um * 0.5, min_radius_um, 190.0)
    node_r = np.zeros(n)
    if len(e):
        np.maximum.at(node_r, e[:, 0], np.where(kind == 1, r + 2 * min_radius_um, r))
        np.maximum.at(node_r, e[:, 1], np.where(kind == 1, r + 2 * min_radius_um, r))
    node_r = np.where(np.bincount(e[:, 0], minlength=n) + np.bincount(e[:, 1], minlength=n) > 0,
                      node_r * g.node_bulb, 0) if len(e) else node_r
    if len(e):
        hollow_nodes = np.zeros(n, bool)
        hollow_nodes[e[kind == 1].ravel()] = True
        node_r[hollow_nodes] = np.minimum(node_r[hollow_nodes], node_r[hollow_nodes] / g.node_bulb)
    return Lattice(nodes=nodes, edges=e, radii=r, size_mm=tuple(S), node_radii=node_r, kind=kind,
                   sources=src if sources is not None and len(sources) else None, wall_um=2 * min_radius_um)


def _tree_hops_far(pairs, parent, min_hops=6):
    """True for node pairs more than `min_hops` apart along the growth tree."""
    depth = np.zeros(len(parent), int)
    for i in range(len(parent)):
        if parent[i] >= 0:
            depth[i] = depth[parent[i]] + 1
    out = np.ones(len(pairs), bool)
    for k, (a, b) in enumerate(pairs):
        hops = 0
        while a != b and hops <= min_hops:
            if depth[a] >= depth[b]:
                a = parent[a]
            else:
                b = parent[b]
            hops += 1
            if a < 0 or b < 0:
                hops = min_hops + 1   # different trees
                break
        out[k] = hops > min_hops
    return out


def _reconnect(nodes, e, r, min_r, tip_r):
    n = len(nodes)
    if n < 2:
        return e, r
    for _ in range(64):
        adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)) if len(e) else coo_matrix((n, n))
        ncomp, lab = connected_components(adj, directed=False)
        sizes = np.bincount(lab)
        main = np.argmax(sizes)
        if ncomp == 1:
            break
        # attach the largest stray piece to the rest by its closest node pair
        others = [c for c in np.argsort(-sizes) if c != main]
        c = others[0]
        A = np.where(lab == c)[0]
        B = np.where(lab != c)[0]
        d, j = cKDTree(nodes[B]).query(nodes[A])
        i = int(np.argmin(d))
        e = np.vstack([e, [[A[i], B[j[i]]]]]) if len(e) else np.array([[A[i], B[j[i]]]])
        r = np.concatenate([r, [max(tip_r, min_r)]])
    return e.astype(int), r


def physarum_radii(nodes, e, r_um, size, spacing, min_r_um, iters=20, mu=0.9, src_idx=None):
    """Physarum-style adaptation (Tero et al. 2010) of strut radii on a fixed graph.

    Water enters at the hydration sources and leaves where the lattice loses it to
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
    S = np.broadcast_to(np.asarray(size, float), (3,))
    side = np.minimum.reduce([nodes[:, 0], S[0] - nodes[:, 0], nodes[:, 1], S[1] - nodes[:, 1], S[2] - z])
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
    n = np.array([int(round(L / h)) for L in np.broadcast_to(np.asarray(lat.size_mm, float), (3,))])
    solid = np.zeros(tuple(n), bool)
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


