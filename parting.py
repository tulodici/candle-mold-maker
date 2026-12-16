"""
parting.py - find planar parting surfaces for a multi-piece mold by first
analysing the geometry (used by candle_mold.py --method planes).

Idea
----
A mold piece can be pulled off the wax along direction d only if every wax
surface point it touches can "see" infinity along d (normal not facing away,
ray not blocked by the wax). So:

1. Visibility map   V[i, j]: can surface sample i be released along direction j?
                    (~400 directions over the whole sphere, rays on a decimated mesh)
2. Direction cover  smallest set S of directions such that every sample is
                    released by at least one of them (beam search).
3. Planar cells     each sample gets a label in S; a multiclass linear classifier
                    on the sample positions turns the labels into convex cells with
                    planar boundaries (= the parting planes). Labels and planes are
                    refined together until each cell's samples are released by
                    the cell's direction.
4. Release cones    for every cell, all directions that free it - own samples
                    visible AND the cell's material doesn't sweep through wax that
                    belongs to other cells ("shadow" test).
5. Demold plan      an order in which each piece can slide off along a direction in
                    its release cone without moving into a piece still in place;
                    registration keys only where that order allows them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.spatial import cKDTree

GRAZE = 0.02          # n.d >= -GRAZE counts as releasable (vertical walls)
KEY_RELEASE_DEG = 40  # key cones (45 deg flanks) release within this angle


# --------------------------------------------------------------------------- #
# 1. visibility
# --------------------------------------------------------------------------- #
def sphere_dirs(n_half: int = 200) -> np.ndarray:
    """Symmetric direction set: Fibonacci half-sphere plus antipodes.
    dirs[j + n_half] == -dirs[j]."""
    i = np.arange(n_half) + 0.5
    z = i / n_half                       # (0,1]: upper hemisphere
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    up = np.c_[r * np.cos(phi), r * np.sin(phi), z]
    return np.vstack([up, -up])


def antipode(j, n_dirs):
    h = n_dirs // 2
    return (j + h) % n_dirs


def first_hit(mesh: trimesh.Trimesh, origins, dirs) -> np.ndarray:
    """Distance to first hit along each ray (inf if none)."""
    out = np.full(len(origins), np.inf)
    if len(origins) == 0:
        return out
    try:
        tri, ray, loc = mesh.ray.intersects_id(origins, dirs, multiple_hits=False,
                                               return_locations=True)
    except TypeError:
        tri, ray, loc = mesh.ray.intersects_id(origins, dirs, return_locations=True)
    if len(ray):
        d = np.linalg.norm(loc - origins[ray], axis=1)
        np.minimum.at(out, ray, d)
    return out


def hit_matrix(mesh, pts, nrm, dirs) -> np.ndarray:
    """Hit[i, j] = distance from sample i along dirs[j] to the wax (inf = free).
    Only computed where the ray leaves the surface (n.d > 0); elsewhere 0."""
    eps = 1e-3 * float(mesh.scale)
    N, M = len(pts), len(dirs)
    H = np.zeros((N, M))
    nd = nrm @ dirs.T
    for j in range(M):
        out = nd[:, j] > 0
        H[out, j] = first_hit(mesh, pts[out] + nrm[out] * eps + dirs[j] * eps,
                              np.tile(dirs[j], (out.sum(), 1)))
        graze = (nd[:, j] <= 0) & (nd[:, j] >= -GRAZE)
        H[graze, j] = first_hit(mesh, pts[graze] + nrm[graze] * eps + dirs[j] * eps,
                                np.tile(dirs[j], (graze.sum(), 1)))
    return H


def visibility(H, nrm, dirs):
    return (nrm @ dirs.T >= -GRAZE) & np.isinf(H)


# --------------------------------------------------------------------------- #
# 2. direction cover
# --------------------------------------------------------------------------- #
def beam_cover(V: np.ndarray, k: int, beam: int = 40, keep: int = 6):
    """Best direction sets of size k by uncovered fraction (beam search)."""
    N, M = V.shape
    U = ~V
    beams = [((), np.ones(N, bool))]
    for _ in range(k):
        cand = {}
        for S, unc in beams:
            # uncovered count if we add each direction
            c = (unc[:, None] & U).sum(0)
            for j in np.argsort(c)[: beam * 2]:
                if j in S:
                    continue
                key = tuple(sorted(S + (int(j),)))
                if key not in cand:
                    cand[key] = c[j]
        best = sorted(cand.items(), key=lambda kv: kv[1])[:beam]
        beams = [(S, U[:, list(S)].all(1)) for S, _ in best]
    res = [(float(unc.mean()), S) for S, unc in beams]
    # drop near-duplicate sets (directions within ~10 deg of each other)
    return res[:keep]


# --------------------------------------------------------------------------- #
# 3. planar cells: recursive plane splits (BSP), scored on the visibility map
# --------------------------------------------------------------------------- #
@dataclass
class Cells:
    """Convex pieces, each an intersection of half-spaces g.x + c >= 0."""
    G: list                  # per cell: (m,3) array
    C: list                  # per cell: (m,) array
    dirs: np.ndarray         # K x 3 pull directions
    labels: np.ndarray = None
    violation: float = 1.0
    release: list = field(default_factory=list)
    viol_by_cell: np.ndarray = None
    splits: list = field(default_factory=list)   # (n, o) planes n.x = o
    paths: list = field(default_factory=list)    # per cell: [(split index, +1/-1)]

    @property
    def K(self):
        return len(self.G)

    def inside(self, k, X, tol=1e-9):
        if len(self.C[k]) == 0:
            return np.ones(len(X), bool)
        return np.all(X @ self.G[k].T + self.C[k] >= -tol, axis=1)

    def assign(self, X):
        lab = np.full(len(X), -1)
        for k in range(self.K):
            lab[(lab < 0) & self.inside(k, X)] = k
        return lab


def bsp_cells(pts, V, dirs, S=None, k_max=6, tol_pts=0, n_normals=120, n_offsets=24,
              min_frac=0.03, beam=(3, 2, 2, 1, 1, 1), log=None, obvious=False):
    """Recursive plane splits. A node becomes a piece when one direction releases
    all its samples (<= tol_pts violations).

    Split planes are scored by how many directions of the cover set S each side
    still needs (greedy set cover on the allowed matrix), then by the samples left
    locked. That favours cuts that separate groups of surface that release in
    different directions, even when both sides still need further cuts."""
    U = (~V).astype(np.float32)             # N x M
    N = len(pts)
    if S is None:
        S = list(np.argsort(U.sum(0))[:8])
    A = V[:, list(S)]                       # N x K allowed (cover directions)
    Af = A.astype(np.float32)
    normals = sphere_dirs(n_normals // 2)[: n_normals // 2]
    proj = pts @ normals.T

    def need(masks):
        """Greedy cover of each column-mask by the K cover directions.
        Returns (directions needed, samples left uncovered)."""
        unc = masks.copy()
        cnt = np.zeros(masks.shape[1])
        for _ in range(A.shape[1]):
            left = unc.sum(0)
            active = left > tol_pts
            if not active.any():
                break
            gain = Af.T @ unc.astype(np.float32)          # K x C
            pick = np.argmax(gain, 0)
            useful = gain[pick, np.arange(masks.shape[1])] > 0
            step = active & useful
            cnt += step
            unc &= ~(A[:, pick] & step[None, :])
        return cnt, unc.sum(0)

    def single(mask):
        v = U.T @ mask.astype(np.float32)
        j = int(np.argmin(v))
        return float(v[j]), j

    def score_planes(mask, nrms, offs):
        L = ((pts @ nrms.T) > offs[None, :]) & mask[:, None]
        R = mask[:, None] & ~L
        okc = (L.sum(0) >= min_frac * N) & (R.sum(0) >= min_frac * N)
        nL, uL = need(L)
        nR, uR = need(R)
        vL = (U.T @ L.astype(np.float32)).min(0)
        vR = (U.T @ R.astype(np.float32)).min(0)
        # pieces needed first, then what single pieces would leave locked
        sc = (nL + nR) * N + np.minimum(vL + vR, N - 1) + 0.5 * (uL + uR)
        return np.where(okc, sc, np.inf), L, R

    def refine(mask, n, o, sc):
        idx = np.where(mask)[0]
        span = np.ptp(pts[idx] @ n)
        step_a, step_o = 0.12, span / 40
        for _ in range(4):
            t1 = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
            t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
            nn = [n]
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    if a or b:
                        v = n + step_a * (a * t1 + b * t2)
                        nn.append(v / np.linalg.norm(v))
            P_n = np.repeat(np.array(nn), 9, axis=0)
            P_o = np.tile(o + step_o * np.arange(-4, 5), len(nn))
            sc_all, _, _ = score_planes(mask, P_n, P_o)
            c = int(np.argmin(sc_all))
            if sc_all[c] < sc:
                sc, n, o = sc_all[c], P_n[c], float(P_o[c])
            else:
                step_a /= 2; step_o /= 2
        sc_all, L, R = score_planes(mask, n[None, :], np.array([o]))
        return sc_all[0], n, o, L[:, 0], R[:, 0]

    def candidates(mask):
        idx = np.where(mask)[0]
        if obvious:   # vertical planes through the wick axis + level cuts, no tilting
            a = np.radians(np.arange(0, 180, 2.5))
            lv = np.quantile(pts[idx, 2], np.linspace(0.04, 0.96, 48))
            nrm_o = np.vstack([np.c_[np.cos(a), np.sin(a), np.zeros_like(a)], np.tile([0, 0, 1.0], (len(lv), 1))])
            off_o = np.r_[np.zeros(len(a)), lv]
            sc, L_, R_ = score_planes(mask, nrm_o, off_o)
            out = []
            for c in np.argsort(sc)[:4]:
                if np.isfinite(sc[c]):
                    out.append((sc[c], nrm_o[c], float(off_o[c]), L_[:, c], R_[:, c]))
            return out
        q = np.linspace(0.04, 0.96, n_offsets)
        offs = np.quantile(proj[idx], q, axis=0)
        nrm_flat = np.tile(normals, (n_offsets, 1))
        off_flat = offs.reshape(-1)
        a = np.radians(np.arange(0, 180, 5))       # planes through the wick axis
        ax_n = np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
        nrm_flat = np.vstack([nrm_flat, ax_n]); off_flat = np.r_[off_flat, np.zeros(len(a))]
        sc, _, _ = score_planes(mask, nrm_flat, off_flat)
        out = []
        for c in np.argsort(sc)[:4]:
            if not np.isfinite(sc[c]):
                break
            out.append(refine(mask, nrm_flat[c], float(off_flat[c]), sc[c]))
        out.sort(key=lambda t: t[0])
        uniq = []
        for t in out:
            if all(abs(t[1] @ u[1]) < 0.995 or abs(t[2] - u[2]) > 1.0 for u in uniq):
                uniq.append(t)
        return uniq

    def build(mask, depth, budget):
        v, j = single(mask)
        leaf = dict(viol=v, leaves=[(mask, j)], splits=[])
        if v <= tol_pts or budget <= 1 or depth >= len(beam):
            return leaf
        best = leaf
        key = lambda r: ((r["viol"] > tol_pts), r["viol"] if r["viol"] > tol_pts else 0,
                         len(r["leaves"]))
        for tried, (sc, n, o, Lm, Rm) in enumerate(candidates(mask)):
            if tried >= beam[depth]:
                break
            left = build(Lm, depth + 1, budget - 1)
            right = build(Rm, depth + 1, budget - len(left["leaves"]))
            if len(left["leaves"]) + len(right["leaves"]) > budget:
                continue
            res = dict(viol=left["viol"] + right["viol"], left=left, right=right,
                       plane=(n, o), leaves=left["leaves"] + right["leaves"])
            if key(res) < key(best):
                best = res
            if best["viol"] <= tol_pts and len(best["leaves"]) == 2:
                break
        return best

    tree = build(np.ones(N, bool), 0, k_max)

    # flatten tree -> half-space lists
    G, C, J, planes, paths = [], [], [], [], []

    def walk(node, hs, path):
        if "plane" not in node:
            mask, j = node["leaves"][0]
            G.append(np.array([h[0] for h in hs]).reshape(-1, 3))
            C.append(np.array([h[1] for h in hs]))
            J.append(j)
            paths.append(path)
            return
        n, o = node["plane"]
        planes.append((n, o))
        i = len(planes) - 1
        walk(node["left"], hs + [(n, -o)], path + [(i, +1)])      # n.x - o >= 0
        walk(node["right"], hs + [(-n, o)], path + [(i, -1)])     # -n.x + o >= 0

    walk(tree, [], [])
    cells = Cells(G=G, C=C, dirs=dirs[J].copy(), splits=planes, paths=paths)
    cells.labels = cells.assign(pts)
    cells.violation = tree["viol"] / N
    return cells


# --------------------------------------------------------------------------- #
# 4. release cones (own visibility + shadow test)
# --------------------------------------------------------------------------- #
def _ray_in_cell(cells: Cells, k, Y, d, tmax):
    """For rays y - t d, t in (eps, tmax): does the ray pass through cell k?"""
    lo = np.full(len(Y), 1e-3); hi = tmax.copy()
    for g, c in zip(cells.G[k], cells.C[k]):
        a = Y @ g + c                  # constraint value at t=0 (need >= 0)
        s = -(g @ d)                   # slope in t
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -a / s
        pos = s > 1e-12; neg = s < -1e-12; zero = ~(pos | neg)
        lo = np.where(pos, np.maximum(lo, t), lo)
        hi = np.where(neg, np.minimum(hi, t), hi)
        hi = np.where(zero & (a < 0), -1, hi)
    return lo < hi


def box_exit(Y, d, bmin, bmax):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (bmin - Y) / d; t2 = (bmax - Y) / d
    tf = np.where(np.isfinite(t1), np.maximum(t1, t2), np.inf)
    return np.nanmin(tf, axis=1)


def release_cones(cells: Cells, pts, nrm, H, V, dirs, bmin, bmax, tol_pts=0):
    """Per cell: violation count for every direction, and the release cone."""
    M = len(dirs)
    lab = cells.labels
    viol = np.zeros((cells.K, M), int)
    nd = nrm @ dirs.T
    for j in range(M):
        d = dirs[j]
        # samples facing -d: material approaching them moves along d
        facing_back = nd[:, j] < -GRAZE
        Y = pts[facing_back]
        tmax = np.minimum(H[facing_back, antipode(j, M)],
                          box_exit(Y, -d, bmin, bmax))
        for k in range(cells.K):
            own = (lab == k)
            v_own = int((~V[own, j]).sum())
            others = facing_back & (lab != k)
            sel = others[facing_back]
            v_sh = int(_ray_in_cell(cells, k, Y[sel], d, tmax[sel]).sum()) if sel.any() else 0
            viol[k, j] = v_own + v_sh
    cells.viol_by_cell = viol
    best = viol.min(1)
    # release cone = directions as good as the best one for this piece
    cells.release = [np.where(viol[k] <= best[k])[0] for k in range(cells.K)]
    cells.violation = float(best.sum()) / len(pts)
    cells.labels = lab
    # use the most central direction of each release cone as pull direction
    for k in range(cells.K):
        R = cells.release[k]
        if len(R) == 0:
            cells.dirs[k] = dirs[int(np.argmin(viol[k]))]
        else:
            c = dirs[R].sum(0)
            c /= np.linalg.norm(c) + 1e-12
            cells.dirs[k] = dirs[R[np.argmax(dirs[R] @ c)]]
    return cells


# --------------------------------------------------------------------------- #
# 5. adjacency, demold order, keys
# --------------------------------------------------------------------------- #
def interfaces(cells: Cells, bmin, bmax, n=30000, seed=0):
    """Shared faces between pieces inside the block.
    Returns {(k, j): (points_on_face, unit normal pointing from k into j)}."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(bmin, bmax, (n, 3))
    out = {}
    delta = 1e-3 * float(np.linalg.norm(bmax - bmin))
    for nrm, o in cells.splits:
        P = X - (X @ nrm - o)[:, None] * nrm  # noqa
        P = P[np.all((P >= bmin) & (P <= bmax), 1)]
        a = cells.assign(P + delta * nrm)      # side n.x > o
        b = cells.assign(P - delta * nrm)
        for k, j in set(zip(a.tolist(), b.tolist())):
            if k < 0 or j < 0 or k == j:
                continue
            sel = (a == k) & (b == j)
            if sel.sum() < 15:
                continue
            # normal from j (side n.x<o) into k is +n ; store both orientations
            if (j, k) in out and len(out[(j, k)][0]) >= sel.sum():
                continue                           # keep the larger shared patch
            out[(j, k)] = (P[sel], separating_normal(cells, j, k))
            out[(k, j)] = (P[sel], separating_normal(cells, k, j))
    return out


def separating_normal(cells: Cells, k, j):
    """Unit normal of the plane that separates pieces k and j in the split tree
    (their lowest common ancestor), pointing from k into j. Convex pieces on
    opposite sides of it can't collide while k moves with d.n <= 0."""
    for (ik, sk), (ij, sj) in zip(cells.paths[k], cells.paths[j]):
        if ik != ij:
            break
        if sk != sj:
            n, _ = cells.splits[ik]
            return -n if sk > 0 else n
    raise ValueError("cells not separated")


def unit_normal(ifaces, k, j, cells=None):
    """Normal of the k|j interface pointing from piece k into piece j."""
    if cells is not None:
        return separating_normal(cells, k, j)
    return ifaces[(k, j)][1]


def demold_order(cells: Cells, dirs, ifaces):
    """Greedy removal order. Returns [(cell, direction)] or None."""
    remaining = set(range(cells.K))
    order = []
    cos_key = math.cos(math.radians(KEY_RELEASE_DEG))
    while remaining:
        best = None
        for p in remaining:
            R = cells.release[p] if len(cells.release[p]) else [int(np.argmin(cells.viol_by_cell[p]))]
            nbrs = [q for q in remaining if q != p]
            for j in R:
                d = dirs[j]
                # must not move into a neighbour still in place
                m = min([-(d @ separating_normal(cells, p, q)) for q in nbrs], default=1.0)
                if m < 0.0:            # strictly away from (or along) every neighbour
                    continue
                keys = sum(1 for q in nbrs if (p, q) in ifaces
                           and d @ (-separating_normal(cells, p, q)) >= cos_key)
                score = (keys, m)
                if best is None or score > best[0]:
                    best = (score, p, j)
        if best is None:
            return None
        _, p, j = best
        order.append((p, int(j)))
        remaining.remove(p)
    return order


def solve(mesh_an: trimesh.Trimesh, bmin, bmax, k_max=6, samples=5000,
          n_half_dirs=200, tol=0.002, seed=1, log=print, symmetry=None,
          tilt="auto", tilt_gain=(0.005, 0.2)):
    """Plane search in tiers.
      obvious  only vertical planes through the wick axis and level cuts
      tilted   any plane (tilted, off-axis), refined
    tilt="auto": the tilted tier runs only if the obvious one isn't clean, and is
    used only if it locks at least tilt_gain = (absolute fraction, relative
    fraction) less of the surface. "off": obvious only. "on": tilted only.
    Returns (best Cells, demold order, interfaces, table of tried options)."""
    pts, fidx = trimesh.sample.sample_surface(mesh_an, samples, seed=seed)
    nrm = mesh_an.face_normals[fidx]
    keep = pts[:, 2] < bmax[2] - 1e-3          # ignore the free top of the pour opening
    pts, nrm = pts[keep], nrm[keep]
    dirs = sphere_dirs(n_half_dirs)
    log(f"  visibility: {len(pts)} samples x {len(dirs)} directions")
    H = hit_matrix(mesh_an, pts, nrm, dirs)
    V = visibility(H, nrm, dirs)
    never = ~V.any(1)
    if never.mean() > 0:
        log(f"  {100*never.mean():.2f}% of the surface can't be released in ANY direction "
            "(enclosed pockets) - no rigid mold can free it")
    tol_pts = int(tol * len(pts))
    table = []

    def finish(cells):
        if symmetry is not None:
            ns_, os__ = symmetry
            Mref = np.eye(3) - 2 * np.outer(ns_, ns_)
            cents = [pts[cells.labels == k].mean(0) if (cells.labels == k).any() else np.zeros(3)
                     for k in range(cells.K)]
            cells.mirror = {}
            for k in range(cells.K):
                mc = Mref @ cents[k] + 2 * os__ * ns_
                q = int(np.argmin([np.linalg.norm(mc - c) for c in cents]))
                if q != k and np.linalg.norm(mc - cents[q]) < 0.2 * np.linalg.norm(bmax - bmin):
                    cells.mirror[k] = q
            cells.mirror_dir = np.argmax(dirs @ (dirs @ Mref).T, axis=1)
        cells.samples = (pts, nrm, V, H, dirs)
        return cells

    def sym_search(obvious):
        tier = "obvious" if obvious else "tilted"
        res = symmetric_cells(pts, V, dirs, symmetry, k_max=k_max, log=log, obvious=obvious)
        best = None
        for viol, k, kind, splits, paths, jd in res[:12]:
            cells = cells_from_layout(splits, paths, jd, dirs)
            cells.labels = cells.assign(pts)
            cells.layout = kind
            release_cones(cells, pts, nrm, H, V, dirs, bmin, bmax, tol_pts)
            ifs = interfaces(cells, bmin, bmax)
            order = demold_order(cells, dirs, ifs)
            rank = (round(cells.violation, 3) + (0 if order else 1), cells.K)
            table.append(dict(tier=tier, layout=kind, pieces=cells.K,
                              locked_pct=round(100 * cells.violation, 2), demold_order=order is not None))
            if best is None or rank < best[0]:
                best = (rank, cells, order, ifs)
        _, cells, order, ifs = best
        return cells, order, ifs

    covers = {}

    def cover_sets():
        if not covers:
            for kc in range(2, k_max + 1):
                sets = beam_cover(V, kc, keep=3)
                covers[kc] = sets
                if sets[0][0] * len(pts) <= tol_pts:
                    break
            kc = max(covers)
            log(f"  direction cover: {kc} directions free {100*(1-covers[kc][0][0]):.2f}% of the surface")
        kc = max(covers)
        return [S for _, S in covers[kc]] + [S for _, S in covers.get(kc + 1, [])]

    def free_search(obvious):
        tier = "obvious" if obvious else "tilted"
        results = {}

        def run(k):
            best_k = None
            for S in cover_sets()[:2]:
                cells = bsp_cells(pts, V, dirs, S=S, k_max=k, tol_pts=tol_pts, obvious=obvious)
                if cells.K < 2:
                    continue
                release_cones(cells, pts, nrm, H, V, dirs, bmin, bmax, tol_pts)
                ifs = interfaces(cells, bmin, bmax)
                order = demold_order(cells, dirs, ifs)
                ok = cells.violation <= tol and order is not None
                rank = (not ok, round(cells.violation, 3), cells.K)
                if best_k is None or rank < best_k[0]:
                    best_k = (rank, cells, order, ifs)
            if best_k is None:
                return None
            rank, cells, order, ifs = best_k
            table.append(dict(tier=tier, max_pieces=k, pieces=cells.K,
                              locked_pct=round(100 * cells.violation, 2), demold_order=order is not None))
            log(f"    up to {k} pieces: {cells.K} pieces, locked {100*cells.violation:.2f}%"
                f"{'' if order else ', no collision-free removal order'}")
            results[k] = best_k
            return not rank[0]

        if run(k_max):            # clean: look for the fewest pieces that still are
            lo, hi = 2, results[k_max][1].K - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if run(mid):
                    hi = min(mid, results[mid][1].K) - 1
                else:
                    lo = mid + 1
        if not results:
            return None
        _, cells, order, ifs = min(results.values(), key=lambda r: r[0])
        return cells, order, ifs

    search = sym_search if symmetry is not None else free_search
    kind = "symmetric" if symmetry is not None else "free-form"
    clean = lambda r: r is not None and r[0].violation <= tol and r[1] is not None

    first = None
    if tilt != "on":
        log(f"  tier 1 - obvious planes ({kind}: vertical through the wick axis, level cuts):")
        first = search(True)
        if first is not None:
            log(f"    -> {first[0].K} pieces, locked {100*first[0].violation:.2f}%")
            first[0].tier = "obvious"
    if tilt == "off" or clean(first):
        if clean(first):
            log("  obvious planes release cleanly - no tilted search needed")
        if first is None:
            return None, None, None, table
        finish(first[0])
        return (*first[:3], table)
    log(f"  tier 2 - tilted planes ({kind}):")
    second = search(False)
    if second is not None:
        second[0].tier = "tilted"
        log(f"    -> {second[0].K} pieces, locked {100*second[0].violation:.2f}%")
    if first is None:
        best = second
    elif second is None:
        best = first
    else:
        gain = first[0].violation - second[0].violation
        need = max(tilt_gain[0], tilt_gain[1] * first[0].violation)
        coll = lambda r: r[1] is None
        if (gain >= need and not coll(second)) or (coll(first) and not coll(second)):
            best = second
            log(f"  using tilted planes: {100*gain:.2f} points less locked")
        else:
            best = first
            log(f"  keeping obvious planes: tilted ones would free only {100*max(gain,0):.2f} "
                f"points more (need {100*need:.2f})")
    cells, order, ifs = best
    finish(cells)
    return cells, order, ifs, table


# --------------------------------------------------------------------------- #
# symmetric splits (<= 4 pieces)
# --------------------------------------------------------------------------- #
def find_mirror_plane(mesh: trimesh.Trimesh, samples=60000, seed=0):
    """Best vertical mirror plane n.x = o (n horizontal). Returns (n, o, mean_dev, p95_dev)."""
    P, _ = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    tree = cKDTree(P)
    Q = P[:: max(1, samples // 2500)]

    def dev(a, o):
        n = np.array([math.cos(a), math.sin(a), 0.0])
        R = Q - 2 * (Q @ n - o)[:, None] * n
        d, _ = tree.query(R)
        return d.mean(), np.percentile(d, 95), n

    best = min(((dev(a, 0.0)[0], a, 0.0) for a in np.radians(np.arange(0, 180, 1.0))))
    _, a0, o0 = best
    span = float(np.ptp(P, 0).max())
    for da, do in ((np.radians(1.0), span / 50), (np.radians(0.2), span / 250)):
        cand = [(dev(a, o)[0], a, o) for a in a0 + da * np.arange(-5, 6)
                for o in o0 + do * np.arange(-5, 6)]
        _, a0, o0 = min(cand)
    m, p95, n = dev(a0, o0)
    return n, float(o0), float(m), float(p95)


def mirror_plane_of(n, o, ns, os_):
    """Mirror image of plane n.x = o in the plane ns.x = os_ (sides preserved)."""
    M = np.eye(3) - 2 * np.outer(ns, ns)
    return M @ n, o - 2 * os_ * float(n @ ns)


def cells_from_layout(splits, paths, dirs_idx, dirs):
    G, C = [], []
    for path in paths:
        g, c = [], []
        for i, sg in path:
            n, o = splits[i]
            g.append(n * sg); c.append(-o * sg)
        G.append(np.array(g).reshape(-1, 3)); C.append(np.array(c))
    return Cells(G=G, C=C, dirs=dirs[dirs_idx].copy(), splits=[(np.asarray(n), float(o)) for n, o in splits],
                 paths=paths)


def symmetric_cells(pts, V, dirs, sym, k_max=4, n_ang=90, n_off=36, log=print, obvious=False):
    """Search mirror-symmetric layouts with <= k_max pieces on the visibility map.

    Layouts (S = mirror plane, P = plane symmetric about S, i.e. normal in S):
      A  S                       -> left | right                      (2)
      B  P, then S on one side   -> centre | left | right             (3)
      D  P, then S on both sides -> 2 mirrored pairs                  (4)
      C  S, then Q / mirror(Q)   -> 2 mirrored pairs, any Q           (4)
      F  P1, P2, then S          -> centre | centre | left | right    (4)
    Grid search, then local refinement of every layout's planes. Mirrored
    pieces get mirrored pull directions."""
    ns, os_ = sym
    U = (~V).astype(np.float32)
    N, Mdir = U.shape
    Mref = np.eye(3) - 2 * np.outer(ns, ns)
    mir = np.argmax(dirs @ (dirs @ Mref).T, axis=1)
    left = pts @ ns - os_ > 0
    e1 = np.array([0, 0, 1.0]); e2 = np.cross(ns, e1)
    L = left[:, None]; R = ~left[:, None]

    def G(masks):
        return U.T @ masks.astype(np.float32)

    def single(m):
        g = G(m); j = g.argmin(0); return g[j, np.arange(g.shape[1])], j

    def pair(mL, mR):
        g = G(mL) + G(mR)[mir, :]; j = g.argmin(0); return g[j, np.arange(g.shape[1])], j

    def symn(a):
        a = np.atleast_1d(a)
        return np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2

    zm = float(np.median(pts[:, 2]))

    def pen(n, o):
        """Tie-breaker worth < 1 sample: prefer vertical planes through the wick
        axis. Horizontal-ish cuts are left free: levelling them can tip a pull
        direction into the neighbouring piece."""
        n = np.atleast_2d(n); o = np.atleast_1d(o); nz = np.abs(n[:, 2])
        horiz = nz > 0.7
        tilt_h = np.minimum(np.sqrt(np.clip(1 - nz ** 2, 0, 1)) / 0.5, 1)
        tilt_v = np.minimum(nz / 0.5, 1)
        off = np.minimum(np.abs(n[:, 2] * zm - o) / 20.0, 1)
        return np.where(horiz, 0.0, 0.4 * tilt_v + 0.4 * off)

    def above(n, o):
        return (pts @ np.atleast_2d(n).T) > np.atleast_1d(o)[None, :]

    # ---- layout evaluators: arrays of parameters -> (locked count, pieces) ----
    def ev_B(a, o, side):
        cen = above(symn(a), o)
        cen = cen if side > 0 else ~cen
        vc, jc = single(cen); vp, jp = pair(~cen & L, ~cen & R)
        n = symn(a)
        vc = vc + pen(n, o)
        planes = lambda c: [(n[c] * side, o[c] * side), (ns, os_)]
        return vc + vp, lambda c: ("B", planes(c), [[(0, 1)], [(0, -1), (1, 1)], [(0, -1), (1, -1)]],
                                   [int(jc[c]), int(jp[c]), int(mir[jp[c]])])

    def ev_D(a, o):
        up = above(symn(a), o)
        v1, j1 = pair(up & L, up & R); v2, j2 = pair(~up & L, ~up & R)
        n = symn(a)
        return v1 + v2 + pen(n, o), lambda c: ("D", [(n[c], o[c]), (ns, os_)],
                                   [[(0, 1), (1, 1)], [(0, 1), (1, -1)], [(0, -1), (1, 1)], [(0, -1), (1, -1)]],
                                   [int(j1[c]), int(mir[j1[c]]), int(j2[c]), int(mir[j2[c]])])

    def ev_C(n, o):
        n = np.atleast_2d(n); o = np.atleast_1d(o)
        nm = n @ Mref.T; om = o - 2 * os_ * (n @ ns)
        inL = above(n, o) & L; inR = above(nm, om) & R
        v1, j1 = pair(inL, inR); v2, j2 = pair(L & ~inL, R & ~inR)
        return v1 + v2 + pen(n, o), lambda c: ("C", [(ns, os_), (n[c], o[c]), (nm[c], om[c])],
                                   [[(0, 1), (1, 1)], [(0, 1), (1, -1)], [(0, -1), (2, 1)], [(0, -1), (2, -1)]],
                                   [int(j1[c]), int(j2[c]), int(mir[j1[c]]), int(mir[j2[c]])])

    def ev_F(a1, o1, a2, o2):
        c1 = above(symn(a1), o1); rest = ~c1
        in2 = above(symn(a2), o2) & rest; c2 = rest & ~in2
        v1, j1 = single(c1); v2, j2 = single(c2); vp, jp = pair(in2 & L, in2 & R)
        n1, n2 = symn(a1), symn(a2)
        return v1 + v2 + vp + pen(n1, o1) + pen(n2, o2), lambda c: ("F", [(n1[c], o1[c]), (n2[c], o2[c]), (ns, os_)],
                                        [[(0, 1)], [(0, -1), (1, -1)], [(0, -1), (1, 1), (2, 1)],
                                         [(0, -1), (1, 1), (2, -1)]],
                                        [int(j1[c]), int(j2[c]), int(jp[c]), int(mir[jp[c]])])

    def ev_G(a1, o1, a2, o2, side):
        """P1 splits front/back; one side cut by P2 into two centre pieces,
        the other side split by S into a mirrored pair."""
        sideA = above(symn(a1), o1)
        sideA = sideA if side > 0 else ~sideA
        up = above(symn(a2), o2)
        c1 = sideA & up; c2 = sideA & ~up; rest = ~sideA
        v1, j1 = single(c1); v2, j2 = single(c2); vp, jp = pair(rest & L, rest & R)
        n1, n2 = symn(a1), symn(a2)
        return v1 + v2 + vp + pen(n1, o1) + pen(n2, o2), lambda c: ("G", [(n1[c] * side, o1[c] * side), (n2[c], o2[c]), (ns, os_)],
                                        [[(0, 1), (1, 1)], [(0, 1), (1, -1)], [(0, -1), (2, 1)],
                                         [(0, -1), (2, -1)]],
                                        [int(j1[c]), int(j2[c]), int(jp[c]), int(mir[jp[c]])])

    span = float(np.ptp(pts, 0).max())
    angs = np.linspace(0, np.pi, n_ang, endpoint=False)
    qs = np.linspace(0.05, 0.95, n_off)

    av = np.arctan2(1.0, 0.0)              # normal = e2: vertical plane through the wick axis
    qz = np.linspace(0.03, 0.97, 60)

    def grid_sym(mask=None):
        sub = pts if mask is None else pts[mask]
        if len(sub) < 10:
            return np.array([av]), np.array([0.0])
        if obvious:                          # vertical through the axis + level cuts only
            lv = np.quantile(sub[:, 2], qz)
            return np.r_[av, np.zeros(len(lv))], np.r_[0.0, lv]
        n = symn(angs); pr = sub @ n.T
        offs = np.quantile(pr, qs, axis=0)
        a_all, o_all = np.tile(angs, len(qs)), offs.reshape(-1)
        return np.r_[a_all, av], np.r_[o_all, 0.0]

    def okinds(kinds, params):
        """Obvious tier: angles stay fixed; only level planes may slide up/down."""
        if not obvious:
            return kinds
        out = list(kinds)
        for i, k in enumerate(kinds):
            if k == "a":
                out[i] = "x"
                if i + 1 < len(kinds) and kinds[i + 1] == "o" and abs(math.sin(float(params[i]))) > 0.5:
                    out[i + 1] = "x"        # vertical plane through the axis: offset fixed
            if k == "n":
                out[i] = "x"
                nn = np.asarray(params[i])
                if i + 1 < len(kinds) and abs(nn[2]) < 0.5:
                    out[i + 1] = "x"
        return "".join(out)

    def refine(ev, params, kinds, iters=10):
        """Coordinate search; kinds per param: 'a' angle, 'o' offset, 'n' normal (3-vector)."""
        kinds = okinds(kinds, params)
        params = [np.array(p, dtype=float) for p in params]
        step = {"a": np.radians(4), "o": span / 60, "n": 0.15}
        best_v, _ = ev(*[np.atleast_1d(p) if p.ndim == 0 else p[None, :] if k == "n" else np.atleast_1d(p)
                         for p, k in zip(params, kinds)])
        best_v = float(best_v[0])
        for _ in range(iters):
            improved = False
            for i, k in enumerate(kinds):
                if k == "x":
                    continue
                cands = []
                if k == "n":
                    n = params[i]
                    t1 = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0]); t1 /= np.linalg.norm(t1)
                    t2 = np.cross(n, t1)
                    for a in (-1, 0, 1):
                        for b in (-1, 0, 1):
                            if a or b:
                                v = n + step["n"] * (a * t1 + b * t2); cands.append(v / np.linalg.norm(v))
                else:
                    cands = [params[i] + step[k] * d for d in (-3, -2, -1, 1, 2, 3)]
                batch = []
                for c in cands:
                    pp = [p.copy() for p in params]; pp[i] = np.array(c, dtype=float); batch.append(pp)
                args = []
                for j, kk in enumerate(kinds):
                    col = [b[j] for b in batch]
                    args.append(np.array(col) if kk == "n" else np.array(col, dtype=float))
                v, _ = ev(*args)
                c = int(np.argmin(v))
                if v[c] < best_v:
                    best_v = float(v[c]); params = batch[c]; improved = True
            if not improved:
                step = {k: v / 2 for k, v in step.items()}
        args = [p[None, :] if k == "n" else np.atleast_1d(p) for p, k in zip(params, kinds)]
        v, mk = ev(*args)
        return float(v[0]), mk(0)

    results = []

    def add(v, layout):
        kind, splits, paths, jd = layout
        results.append((float(v), len(paths), kind, splits, paths, jd))

    # A
    v, j = pair(L, R)
    add(v[0], ("A", [(ns, os_)], [[(0, 1)], [(0, -1)]], [int(j[0]), int(mir[j[0]])]))

    ga, go = grid_sym()
    top_B = []
    for side in ((+1, -1) if k_max >= 3 else ()):     # 3-piece layouts only if allowed
        v, mk = ev_B(ga, go, side)
        for c in np.argsort(v)[:6]:
            vr, lay = refine(lambda a, o: ev_B(a, o, side), [ga[c], go[c]], "ao")
            add(vr, lay); top_B.append((vr, side, lay))
    if k_max >= 4:
        v, mk = ev_D(ga, go)
        for c in np.argsort(v)[:3]:
            add(*refine(ev_D, [ga[c], go[c]], "ao"))
        if obvious:   # Q: vertical through the axis (any angle) or level
            t = np.radians(np.arange(0, 180, 2.5))
            lv = np.quantile(pts[left][:, 2], qz)
            nQa = np.vstack([np.c_[np.cos(t), np.sin(t), np.zeros_like(t)], np.tile([0, 0, 1.0], (len(lv), 1))])
            oQa = np.r_[np.zeros(len(t)), lv]
        else:
            nQ = sphere_dirs(75)[:75]
            offs = np.quantile(pts[left] @ nQ.T, qs, axis=0)
            nQa = np.tile(nQ, (len(qs), 1)); oQa = offs.reshape(-1)
        v, mk = ev_C(nQa, oQa)
        for c in np.argsort(v)[:3]:
            add(*refine(ev_C, [nQa[c], oQa[c]], "no"))
        # F: start from the best B centre pieces, add a second centre piece
        for vb, side, lay in sorted(top_B, key=lambda t: t[0])[:6]:
            n1, o1 = lay[1][0]
            a1 = math.atan2(float(n1 @ e2), float(n1 @ e1)); o1 = float(o1)
            rest = ~((pts @ n1) > o1)
            a2s, o2s = grid_sym(rest)
            v, mk = ev_F(np.full(len(a2s), a1), np.full(len(a2s), o1), a2s, o2s)
            for c in np.argsort(v)[:2]:
                add(*refine(ev_F, [a1, o1, a2s[c], o2s[c]], "aoao"))

        # G: best B cuts as front/back plane, then a second cut on the centre side
        for vb, side, lay in sorted(top_B, key=lambda t: t[0])[:10]:
            n1, o1 = lay[1][0]
            n1 = n1 * side; o1 = o1 * side                      # undo the side flip
            a1 = math.atan2(float(n1 @ e2), float(n1 @ e1)); o1 = float(o1)
            sideA = (pts @ n1 > o1) if side > 0 else ~(pts @ n1 > o1)
            a2s, o2s = grid_sym(sideA)
            evg = lambda A1, O1, A2, O2, sd=side: ev_G(A1, O1, A2, O2, sd)
            v, mk = evg(np.full(len(a2s), a1), np.full(len(a2s), o1), a2s, o2s)
            for c in np.argsort(v)[:2]:
                add(*refine(evg, [a1, o1, a2s[c], o2s[c]], "aoao"))

    results.sort(key=lambda r: (r[0], r[1]))
    for kind in "ABDCFG":
        rs = [r for r in results if r[2] == kind]
        if rs:
            log(f"    layout {kind} ({rs[0][1]} pieces): best locked {100*rs[0][0]/N:.2f}%")
    return results
