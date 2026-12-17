#!/usr/bin/env python3
"""
candle_mold.py - turn a candle STL into a 3D-printable multi-piece mold.

Two ways to split the mold:
  radial  vertical planes through the wick axis (2-6 equal wedges): used when
          one of those releases the candle cleanly (simple shapes)
  planes  general parting planes found from the geometry (parting.py):
          visibility map -> direction cover -> plane tree -> removal order,
          checked by a demold simulation (characters, overhangs)

Pipeline
  1. Load + repair the STL, check it is watertight.
  2. Orient: by default flip it so the candle's flat base is up (that becomes
     the pour opening) and the tip points down (the wick exits through the floor).
  3. Undercut analysis: for N = 2, 3, 4 radial pieces and every split angle,
     ray-cast the surface along each piece's pull direction. Pick the fewest
     pieces whose undercut area is below the threshold.
  4. Build the mold: shell (rectangle or hexagon fitted to the model) minus
     cavity (model + pour opening + wick channel); optional strap grooves outside.
  5. Split the shell into N wedges around the wick axis, add male/female
     registration cones on every parting face.
  6. Export assembled pieces, print-ready pieces (outer face on the bed,
     cavity facing up, so no supports in the cavity), a wick-centering bar,
     a preview PNG and a JSON report.

Usage
  python candle_mold.py model.stl -o out_dir            # auto 2/3/4 pieces
  python candle_mold.py model.stl -o out_dir --pieces 3 # force radial piece count
  python candle_mold.py model.stl -o out_dir --method planes --max-pieces 6
  python candle_mold.py --help
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import trimesh
import manifold3d as mf
from shapely.geometry import Polygon, LineString, Point, box as sbox
from shapely.ops import unary_union

RADIAL_COUNTS = (2, 3, 4, 5, 6)
KEY_MARGIN = 2.0   # min material around a registration key (mm)
WAX_DENSITY = 0.90  # g/cm^3, paraffin / soy are ~0.86-0.92


# --------------------------------------------------------------------------- #
# mesh conversion helpers
# --------------------------------------------------------------------------- #
def to_manifold(tm: trimesh.Trimesh) -> mf.Manifold:
    mesh = mf.Mesh(vert_properties=np.asarray(tm.vertices, dtype=np.float32),
                   tri_verts=np.asarray(tm.faces, dtype=np.uint32))
    m = mf.Manifold(mesh)
    if m.status() != mf.Error.NoError:
        raise ValueError(f"manifold conversion failed: {m.status()}")
    return m


def to_trimesh(m: mf.Manifold) -> trimesh.Trimesh:
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3],
                           faces=np.asarray(mesh.tri_verts), process=True)


def transform_manifold(m: mf.Manifold, T: np.ndarray) -> mf.Manifold:
    """Apply a 4x4 homogeneous transform."""
    return m.transform(np.asarray(T[:3, :4], dtype=np.float64))


def polygon_to_cs(poly) -> mf.CrossSection:
    """shapely (Multi)Polygon -> manifold CrossSection."""
    polys = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)
    loops = []
    for p in polys:
        ext = np.asarray(p.exterior.coords)[:-1]
        if Polygon(ext).exterior.is_ccw is False:
            ext = ext[::-1]
        loops.append(ext)
        for hole in p.interiors:
            h = np.asarray(hole.coords)[:-1]
            if Polygon(h).exterior.is_ccw:
                h = h[::-1]
            loops.append(h)
    return mf.CrossSection(loops)  # Positive fill rule: CW loops become holes


def extrude(poly, z0: float, z1: float) -> mf.Manifold:
    return mf.Manifold.extrude(polygon_to_cs(poly), z1 - z0).translate([0, 0, z0])


def cs_to_shapely(cs: mf.CrossSection):
    polys = [Polygon(p) for p in cs.to_polygons() if len(p) >= 3]
    if not polys:
        return Polygon()
    # even-odd style rebuild: outer loops ccw, holes cw
    outers = [p for p in polys if p.exterior.is_ccw]
    holes = [p for p in polys if not p.exterior.is_ccw]
    shape = unary_union([Polygon(p.exterior.coords) for p in outers])
    for h in holes:
        shape = shape.difference(Polygon(h.exterior.coords))
    return shape.buffer(0)


def rot_z(deg: float) -> np.ndarray:
    return trimesh.transformations.rotation_matrix(math.radians(deg), [0, 0, 1])


def unit(a_deg: float) -> np.ndarray:
    a = math.radians(a_deg)
    return np.array([math.cos(a), math.sin(a), 0.0])


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
@dataclass
class Settings:
    method: str = "auto"          # auto | radial | planes
    pieces: str = "auto"          # auto | 2..6   (radial method)
    max_pieces: int = 4           # upper limit on pieces (both methods)
    symmetry: str = "auto"        # auto | on | off  (planes method: mirror-symmetric split)
    tilt: str = "auto"            # auto: obvious planes first, tilted only if clearly better | off | on
    tilt_gain: float = 0.5        # tilted planes must lock >= this many % points (and 20%) less
    plate: str = "256x256"        # build plate size for the all-pieces file (mm), "" = skip
    orient: str = "base-up"       # base-up | as-is
    wall: float = 6.0             # min wall around the cavity (mm)
    floor: float = 5.0            # mold floor under the candle tip (mm)
    reservoir: float = 4.0        # extra height above candle base (mm)
    wick_d: float = 2.5           # wick channel diameter (mm)
    material: str = "rigid"       # rigid (PLA/PETG) | tpu (TPU 95A: ridges on every seam, tighter fit)
    seal: str = "tongue"          # tongue (raised ridge + groove around the cavity) | pins | none
    low_seal_height: float = 0.8  # TPU: ridge height on seams the pieces slide along (mm)
    low_seal_width: float = 2.0   # TPU: ridge base width on those seams (mm)
    seal_width: float = 3.0       # tongue width at its base (mm)
    seal_height: float = 1.5      # tongue height (mm)
    seal_margin: float = 3.0      # distance from the cavity edge to the tongue (mm)
    seal_edge: float = 2.5        # keep the tongue this far from the edges of a parting face (mm)
    vent_d: float = 1.5           # air vent diameter (mm), 0 = no vents
    pry_depth: float = 2.0        # pry notch depth into each side of a seam (mm), 0 = none
    pry_width: float = 4.0        # pry notch width across the seam (mm)
    pry_length: float = 14.0      # pry notch length along the seam (mm)
    trim: bool = True             # cut 45 deg flats off the block edges where material isn't needed
    slim: bool = True             # carve each piece to a wall round the cavity (printable as oriented)
    slim_foot: float = 5.0        # keep the full block this high at the mold's base, to stand on (mm)
    raft: float = 0.4             # mini raft under each slimmed piece, joining its footprints (mm, 0 = off)
    raft_rim: float = 1.5         # how far the raft reaches past the footprint (mm)
    raft_link: float = 4.0        # width of the strips joining separate footprints (mm)
    key_d: float = 6.0            # registration cone base diameter (mm)
    key_h: float = 3.0            # registration cone height (mm)
    clearance: float = 0.25       # fit clearance for female keys (mm)
    groove_depth: float = 0.0     # strap grooves for bands around the outside (mm deep, 0 = none: use clamps)
    groove_w: float = 6.0
    undercut_tol: float = 0.005   # max undercut area fraction accepted
    angle_step: float = 5.0       # split angle search step (deg)
    samples: int = 6000           # surface samples for undercut analysis
    pour: str = "auto"            # auto | open | sprue
    sprue_d: float = 12.0
    seed: int = 1


@dataclass
class Report:
    input: str = ""
    model_dims_mm: list = field(default_factory=list)
    model_volume_cm3: float = 0.0
    wax_grams_estimate: float = 0.0
    undercut_by_pieces: dict = field(default_factory=dict)
    chosen_pieces: int = 0
    split_angle_deg: float = 0.0
    pour_mode: str = ""
    keys_placed: int = 0
    seals: list = field(default_factory=list)
    vents: list = field(default_factory=list)
    pry_notches: int = 0
    trim_cuts: int = 0
    slim_saved_cm3: float = 0.0
    wall_used_mm: float = 0.0
    mold_dims_mm: list = field(default_factory=list)
    mold_volume_cm3: float = 0.0
    warnings: list = field(default_factory=list)
    method: str = ""
    symmetry: dict = field(default_factory=dict)
    plane_tier: str = ""
    layout: str = ""
    plate: dict = field(default_factory=dict)
    pieces_detail: list = field(default_factory=list)
    plane_search: list = field(default_factory=list)
    files: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# 1-2. load, repair, orient
# --------------------------------------------------------------------------- #
def load_model(path: Path, s: Settings, rep: Report) -> trimesh.Trimesh:
    tm = trimesh.load_mesh(path, force="mesh")
    tm.merge_vertices()
    tm.update_faces(tm.nondegenerate_faces())
    tm.update_faces(tm.unique_faces())
    tm.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(tm)
    if not tm.is_watertight:
        trimesh.repair.fill_holes(tm)
    if not tm.is_watertight:
        raise SystemExit("ERROR: model is not watertight even after repair. "
                         "Fix it first (e.g. Meshmixer 'Make Solid', PrusaSlicer "
                         "'Fix through Netfabb', or Blender 3D-Print toolbox).")
    if tm.volume < 0:
        tm.invert()

    if s.orient == "base-up":
        # candle stands on min-Z; flip 180 deg about X so the base is on top
        tm.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))

    # wick axis: vertical line through the XY centre of mass,
    # fall back to the centroid of the top (base) slice if it misses the model
    cx, cy = tm.center_mass[:2]
    if not _vertical_hits(tm, cx, cy):
        top = tm.section(plane_origin=[0, 0, tm.bounds[1, 2] - 0.5], plane_normal=[0, 0, 1])
        if top is not None:
            cx, cy = top.vertices[:, :2].mean(0)
        if not _vertical_hits(tm, cx, cy):
            rep.warnings.append("Wick axis does not pass through the model; wick "
                                "channel omitted. Use --orient as-is and pre-orient "
                                "the STL so a vertical line passes through it.")
    tm.apply_translation([-cx, -cy, s.floor - tm.bounds[0, 2]])
    rep.model_dims_mm = [round(float(v), 2) for v in tm.extents]
    rep.model_volume_cm3 = round(tm.volume / 1000, 2)
    rep.wax_grams_estimate = round(tm.volume / 1000 * WAX_DENSITY, 1)
    return tm


def _vertical_hits(tm, x, y) -> bool:
    o = np.array([[x, y, tm.bounds[0, 2] - 10]])
    return bool(tm.ray.intersects_any(o, np.array([[0, 0, 1.0]]))[0])


# --------------------------------------------------------------------------- #
# 3. undercut analysis
# --------------------------------------------------------------------------- #
def undercut_analysis(tm: trimesh.Trimesh, s: Settings, rep: Report):
    rng = np.random.default_rng(s.seed)
    n_s = min(s.samples, max(len(tm.faces) * 3, 500))
    pts, fidx = trimesh.sample.sample_surface(tm, n_s, seed=s.seed)
    nrm = tm.face_normals[fidx]
    theta = np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) % 360
    eps = 1e-3 * float(tm.scale)

    # occlusion per discrete direction: blocked[k, i] = point i can't move along dir k
    step = s.angle_step
    dirs = np.arange(0, 360, step)
    blocked = np.zeros((len(dirs), n_s), dtype=bool)
    for k, a in enumerate(dirs):
        d = unit(a)
        facing_away = nrm @ d < -0.02          # mold would have to move into the wax
        cand = ~facing_away
        # start the ray just off the surface (along the normal) so rays that
        # graze flat faces parallel to the pull direction don't self-hit
        o = pts[cand] + nrm[cand] * eps + d * eps
        hit = tm.ray.intersects_any(o, np.tile(d, (len(o), 1)))
        b = facing_away.copy()
        b[np.where(cand)[0][hit]] = True
        blocked[k] = b

    results = {}
    for n in RADIAL_COUNTS:
        sector = 360.0 / n
        best = None
        for phi in np.arange(0, sector, step):
            centres = (phi + sector * np.arange(n)) % 360
            # which piece owns each sample (nearest centre direction)
            diff = (theta[:, None] - centres[None, :] + 180) % 360 - 180
            owner = np.argmin(np.abs(diff), axis=1)
            k_idx = np.round(centres / step).astype(int) % len(dirs)
            uc = blocked[k_idx[owner], np.arange(n_s)]
            frac = float(uc.mean())
            # tie-break: smaller shell footprint
            area = shell_polygon(tm, n, phi, s).area
            key = (round(frac, 4), round(area, -1), phi)
            if best is None or key < best[0]:
                best = (key, phi, frac, uc)
        results[n] = {"angle": float(best[1]), "undercut_fraction": best[2],
                      "undercut_points": pts[best[3]]}
        rep.undercut_by_pieces[str(n)] = {"best_split_angle_deg": float(best[1]),
                                          "undercut_area_pct": round(100 * best[2], 2)}
    return results


def choose_pieces(results, s: Settings, rep: Report) -> int:
    if s.pieces != "auto":
        return int(s.pieces)
    allowed = [n for n in RADIAL_COUNTS if n <= s.max_pieces] or [2]
    for n in allowed:
        if results[n]["undercut_fraction"] <= s.undercut_tol:
            return n
    best = min(allowed, key=lambda n: (results[n]["undercut_fraction"], n))
    rep.warnings.append(
        f"No rigid split is undercut-free (best: {best} pieces, "
        f"{100*results[best]['undercut_fraction']:.1f}% of surface locked). Options: "
        "print the mold in TPU 95A so it can flex off, simplify the undercuts, or "
        "use this print as a master for a silicone mold. Red dots in preview.png show where.")
    return best


# --------------------------------------------------------------------------- #
# 4. mold body
# --------------------------------------------------------------------------- #
def shell_polygon(tm: trimesh.Trimesh, n: int, phi: float, s: Settings):
    """Convex outline: half-planes facing each pull direction (and, for n=3,
    the parting directions too -> hexagon), offset by the wall thickness."""
    if n in (2, 4):  # rectangle aligned with the pull directions
        normals = [phi + 90 * i for i in range(4)]
    else:            # 2n-gon: faces facing each pull direction and each parting plane
        normals = [phi + 180 / n * i for i in range(2 * n)]
    sector = 360 / n
    bounds_dirs = [(phi + sector * (j + 0.5)) % 360 for j in range(n)]
    # faces the parting planes run into get a flange wide enough for the keys
    flange = s.key_d + 2 * KEY_MARGIN + 1.0
    xy = tm.vertices[:, :2]
    R = 10 * float(tm.scale) + 100
    shape = sbox(-R, -R, R, R)
    for a in normals:
        u = unit(a)[:2]
        on_parting = any(abs((a - b + 180) % 360 - 180) < 1e-6 for b in bounds_dirs)
        off = float((xy @ u).max()) + max(s.wall, flange if on_parting else 0) + s.groove_depth
        # half-plane p.u <= off
        c = u * off
        t = np.array([-u[1], u[0]])
        hp = Polygon([c + t * R, c + t * R - u * 2 * R, c - t * R - u * 2 * R, c - t * R])
        shape = shape.intersection(hp)
    return shape


def build_cavity(tm, M_model, H, s: Settings, rep: Report) -> mf.Manifold:
    z_top = float(tm.bounds[1, 2])
    cavity = M_model

    # pour opening
    sec = M_model.slice(z_top - 0.5)
    top_poly = cs_to_shapely(sec)
    mode = s.pour
    if mode == "auto":
        mode = "open" if top_poly.area >= math.pi * 8 ** 2 else "sprue"
    if mode == "open" and not top_poly.is_empty:
        cavity = cavity + extrude(top_poly, z_top - 0.5, H + 1)
    else:
        mode = "sprue"
        near_top = tm.vertices[tm.vertices[:, 2] > z_top - 1.0]
        sx, sy = near_top[:, :2].mean(0)
        r = s.sprue_d / 2
        cone = mf.Manifold.cylinder(H + 1 - (z_top - 1), r, r * 1.8, 48).translate([sx, sy, z_top - 1])
        cavity = cavity + cone
    rep.pour_mode = mode

    # wick channel along the axis, from below the floor into the model
    o = np.array([[0.0, 0.0, -1.0]])
    locs, _, _ = tm.ray.intersects_location(o, np.array([[0, 0, 1.0]]))
    if len(locs) and s.wick_d > 0:
        z_hit = float(locs[:, 2].min())
        ch = mf.Manifold.cylinder(z_hit + 2, s.wick_d / 2, s.wick_d / 2, 24).translate([0, 0, -1])
        cavity = cavity + ch
    return cavity


def strap_grooves(shell, H, s: Settings):
    if s.groove_depth <= 0:
        return None
    inner = shell.buffer(-s.groove_depth, join_style=2)
    ring = shell.buffer(5, join_style=2).difference(inner)
    out = None
    for zc in (0.3 * H, 0.75 * H):
        g = extrude(ring, zc - s.groove_w / 2, zc + s.groove_w / 2)
        out = g if out is None else out + g
    return out


def wedge(phi_c: float, half: float, R: float, z0: float, z1: float) -> mf.Manifold:
    a = np.radians(np.linspace(phi_c - half, phi_c + half, 16))
    pts = [(0.0, 0.0)] + [(R * math.cos(t), R * math.sin(t)) for t in a]
    return extrude(Polygon(pts), z0, z1)


# --------------------------------------------------------------------------- #
# 5. registration keys
# --------------------------------------------------------------------------- #
def frustum_along(p: np.ndarray, t: np.ndarray, h, r0, r1, back=0.0) -> mf.Manifold:
    """Cone frustum from point p along unit vector t (horizontal)."""
    c = mf.Manifold.cylinder(h + back, r0, r1, 32).translate([0, 0, -back])
    z = np.array([0, 0, 1.0])
    T = trimesh.geometry.align_vectors(z, t)
    T[:3, 3] = p
    return transform_manifold(c, T)


def place_keys(cavity: mf.Manifold, shell, n, phi, H, s: Settings):
    """Return list of (boundary_index, point, tangent) for key sites."""
    sector = 360 / n
    margin = KEY_MARGIN
    sites = []
    for j in range(n):
        beta = phi + sector * (j + 0.5)
        u = unit(beta)
        ray = LineString([(0, 0), tuple(u[:2] * 1e4)])
        outer = shell.intersection(ray)
        r_out = max(Point(0, 0).distance(Point(c)) for c in np.asarray(outer.coords)) \
            if not outer.is_empty else 0
        r_out -= s.groove_depth
        cands = []
        for zf in (0.22, 0.4, 0.6, 0.78):
            z = zf * H
            sec = cs_to_shapely(cavity.slice(z))
            r_cav = 0.0
            if not sec.is_empty:
                inter = sec.intersection(ray)
                if not inter.is_empty:
                    r_cav = max(Point(0, 0).distance(Point(c))
                                for g in getattr(inter, "geoms", [inter])
                                for c in np.asarray(g.coords))
            lo = r_cav + s.key_d / 2 + margin
            hi = r_out - s.key_d / 2 - margin
            if hi >= lo:
                cands.append((z, 0.5 * (lo + hi)))
        if len(cands) >= 2:
            cands = [cands[0], cands[-1]]
        for z, r in cands:
            p = u * r
            p[2] = z
            t = unit(beta + 90)          # points into piece j+1
            sites.append((j, p, t))
    return sites


# --------------------------------------------------------------------------- #
# 6. extras + export
# --------------------------------------------------------------------------- #
def wick_bar(shell, s: Settings) -> trimesh.Trimesh:
    minx, miny, maxx, maxy = shell.bounds
    L = max(maxx - minx, maxy - miny) + 10
    w, th = 10.0, 3.0
    bar = sbox(-L / 2, -w / 2, L / 2, w / 2)
    # centre hole + slot from one edge so the wick can be clipped in sideways
    slot = sbox(-s.wick_d / 2, 0, s.wick_d / 2, w / 2 + 1)
    bar = bar.difference(slot).difference(Point(0, 0).buffer(s.wick_d / 2 + 0.2))
    return to_trimesh(extrude(bar, 0, th))


def print_orientation(piece: trimesh.Trimesh, pull_deg: float) -> trimesh.Trimesh:
    """Outer face (normal = pull dir) on the bed: cavity then faces up and,
    since the piece has no undercuts along its pull direction, needs no support."""
    p = piece.copy()
    d = unit(pull_deg)
    T = trimesh.geometry.align_vectors(d, [0, 0, -1])
    p.apply_transform(T)
    p.apply_translation([-p.bounds[0, 0] - p.extents[0] / 2,
                         -p.bounds[0, 1] - p.extents[1] / 2, -p.bounds[0, 2]])
    return p


def render_preview(pieces, pulls, model, out: Path, undercut_pts=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    colors = ["#d9a066", "#7fb3d5", "#a9cf8f", "#c39bd3"]
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(121, projection="3d")
    span = max(p.extents.max() for p in pieces)
    for i, (p, a) in enumerate(zip(pieces, pulls)):
        q = p.copy()
        q.apply_translation(unit(a) * span * 0.35)
        q = _decimate(q, 25000)
        pc = Poly3DCollection(q.triangles, facecolors=_shade(q.face_normals, colors[i % 4]),
                              edgecolor="none")
        ax.add_collection3d(pc)
    _equal_axes(ax, pieces, span * 0.5)
    ax.set_title(f"{len(pieces)}-piece mold (exploded)")
    ax.view_init(elev=28, azim=-60)

    ax2 = fig.add_subplot(122, projection="3d")
    t = _decimate(model, 25000).triangles
    ax2.add_collection3d(Poly3DCollection(t, alpha=0.35, facecolor="#cccccc", edgecolor="none"))
    ax2.computed_zorder = False
    if undercut_pts is not None and len(undercut_pts):
        u = undercut_pts
        ax2.scatter(u[:, 0], u[:, 1], u[:, 2], s=3, c="red")
    _equal_axes(ax2, [model], 0)
    ax2.set_title("Model in mold orientation (red = undercut)")
    ax2.view_init(elev=28, azim=-60)
    plt.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def _decimate(m: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    if len(m.faces) <= max_faces:
        return m
    try:  # needs the optional fast_simplification package
        # reduce in steps of at most 8x: one big jump (>~97%) collapses the shape
        out = m
        while len(out.faces) > max_faces * 1.05:
            target = max(max_faces, len(out.faces) // 8)
            nxt = out.simplify_quadric_decimation(face_count=target)
            if len(nxt.faces) >= len(out.faces):
                break
            out = nxt
        return out
    except Exception:
        idx = np.random.default_rng(0).choice(len(m.faces), max_faces, replace=False)
        return trimesh.Trimesh(m.vertices, m.faces[idx], process=False)


def _shade(normals, hex_color):
    import matplotlib.colors as mc
    base = np.array(mc.to_rgb(hex_color))
    light = np.array([-0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    k = 0.35 + 0.65 * np.clip(normals @ light, 0, 1)
    return np.clip(base[None, :] * k[:, None], 0, 1)


def _equal_axes(ax, meshes, pad):
    b = np.vstack([m.bounds for m in meshes])
    lo, hi = b.min(0) - pad, b.max(0) + pad
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))


# --------------------------------------------------------------------------- #
# main pipeline
# --------------------------------------------------------------------------- #
def make_mold(stl: Path, out: Path, s: Settings) -> Report:
    if s.material == "tpu" and abs(s.clearance - 0.25) < 1e-9:
        s.clearance = 0.15                 # TPU parts press together rather than slide
    if s.seal == "tongue":                 # room for the whole tongue loop + notches
        need = seal_wall(s)
        s.wall = max(s.wall, need)
        s.floor = max(s.floor, need)
    rep = _make_mold(stl, out, s)
    lows = [x for x in rep.seals if x.get("kind") == "low tongue"]
    if lows:
        rep.warnings.append(
            "TPU: seams " + ", ".join(f"{a}-{b}" for a, b in (x["pieces"] for x in lows)) +
            f" slide apart, so they have low {s.low_seal_height} mm beads. Flex those pieces "
            "away from the seam as you pull them, so the bead can squeeze out of its groove.")
    if s.plate:
        W, Hp = (float(v) for v in s.plate.lower().split("x"))
        rep.plate = make_plate(out, (W, Hp))
        rep.files += ["all_pieces_plate.3mf", "all_pieces_plate.stl", "plate_layout.png"]
        if not rep.plate["fits"]:
            rep.warnings.append(f"Pieces don't fit one {s.plate} mm plate together "
                                f"(need about {rep.plate['used_mm'][0]:.0f} x {rep.plate['used_mm'][1]:.0f} mm); "
                                "the plate file uses a bigger virtual bed - print in two batches.")
        (out / "report.json").write_text(json.dumps(asdict(rep), indent=2, default=float))
    return rep


def _make_mold(stl: Path, out: Path, s: Settings) -> Report:
    out.mkdir(parents=True, exist_ok=True)
    rep = Report(input=str(stl))
    tm = load_model(stl, s, rep)
    M_model = to_manifold(tm)
    results = undercut_analysis(tm, s, rep)
    allowed = [n for n in RADIAL_COUNTS if n <= s.max_pieces]
    radial_ok = any(results[n]["undercut_fraction"] <= s.undercut_tol for n in allowed)
    if s.method == "radial" or (s.method == "auto" and (radial_ok or s.pieces != "auto")):
        rep.method = "radial"
        return make_mold_radial(tm, M_model, results, out, s, rep)
    rep.method = "planes"
    if s.method == "auto":
        print("No radial split is undercut-free -> searching general parting planes")
    return make_mold_planes(tm, M_model, out, s, rep)


def make_mold_radial(tm, M_model, results, out: Path, s: Settings, rep: Report) -> Report:
    n = choose_pieces(results, s, rep)
    phi = results[n]["angle"]
    rep.chosen_pieces, rep.split_angle_deg = n, phi
    if s.pieces != "auto" and results[n]["undercut_fraction"] > s.undercut_tol:
        rep.warnings.append(f"Forced {n} pieces still has "
                            f"{100*results[n]['undercut_fraction']:.1f}% undercut area.")

    H = float(tm.bounds[1, 2]) + s.reservoir
    shell = shell_polygon(tm, n, phi, s)
    block = extrude(shell, 0, H)
    cavity = build_cavity(tm, M_model, H, s, rep)
    rep.wall_used_mm = round(s.wall, 2)
    if s.trim:
        cav_pts = trimesh.sample.sample_surface(to_trimesh(cavity), 60000, seed=2)[0]
        block, shell, cuts = chamfer_block(block, shell, 0.0, H, cav_pts, s.wall)
        rep.trim_cuts = len(cuts)
    mold = block - cavity
    g = strap_grooves(shell, H, s)
    if g is not None:
        mold = mold - g

    # split
    sector = 360 / n
    R = 10 * float(tm.scale) + 200
    centres = [phi + sector * k for k in range(n)]
    pieces = [mold ^ wedge(c, sector / 2, R, -1, H + 1) for c in centres]

    # seams: tongue-and-groove where the pieces pull off square enough, else pins
    off_square = 90 - sector / 2                       # angle between pull and seam normal
    if s.seal == "tongue" and (off_square <= SEAL_RELEASE_DEG or s.material == "tpu"):
        low = off_square > SEAL_RELEASE_DEG
        cav_t = to_trimesh(cavity)

        def r_out(beta):
            u = unit(beta)[:2]
            seg = shell.intersection(LineString([(0, 0), tuple(u * 1e4)]))
            return max(Point(0, 0).distance(Point(c)) for c in np.asarray(seg.coords)) if not seg.is_empty else 0

        zz = np.linspace(0, H, 60)
        faces = []
        if n == 2:                                     # one face: the whole plane through the axis
            beta = phi + 90
            rr = np.linspace(-r_out(beta + 180), r_out(beta), 80)
            faces.append((0, 1, beta, rr))
        else:
            for j in range(n):
                beta = phi + sector * (j + 0.5)
                faces.append((j, (j + 1) % n, beta, np.linspace(0, r_out(beta), 60)))
        sealed = 0
        for a, b, beta, rr in faces:
            u = unit(beta)
            P = (rr[:, None, None] * u[None, None, :] + zz[None, :, None] * np.array([0, 0, 1.0])).reshape(-1, 3)
            n_ab = unit(beta + 90)                     # from piece a into piece b
            # piece that comes off first must pull within the release angle of the normal
            if unit(centres[b]) @ n_ab >= unit(centres[a]) @ (-n_ab):
                p_, q_, n_qp = b, a, n_ab
            else:
                p_, q_, n_qp = a, b, -n_ab
            L = tongue_seal(pieces, p_, q_, P, n_qp, cav_t, cavity, s, low=low, block=block)
            rep.seals.append(dict(pieces=[q_ + 1, p_ + 1], kind=("low tongue" if low else "tongue") if L else "none",
                                  length_mm=round(L), pull_angle_deg=round(off_square)))
            sealed += bool(L)
        rep.keys_placed = sealed
    elif s.seal != "none":
        sites = place_keys(cavity, shell, n, phi, H, s)
        r0, r1 = s.key_d / 2, s.key_d / 2 - s.key_h * 0.6
        for j, p, t in sites:
            male = frustum_along(p, t, s.key_h, r0, r1, back=0.5)
            female = frustum_along(p, t, s.key_h + s.clearance, r0 + s.clearance,
                                   r1 + s.clearance, back=0.5)
            k = (j + 1) % n
            pieces[j] = pieces[j] + male
            pieces[k] = pieces[k] - female
        rep.keys_placed = len(sites)
        rep.seals.append(dict(kind="pins", count=len(sites)))
        if s.seal == "tongue":
            rep.warnings.append(f"With {n} radial pieces each piece pulls {off_square:.0f} deg off square "
                                "to its seams, so a tongue would jam: pins used instead. Seal the "
                                "seams from outside (putty or tape).")
        if len(sites) < n * 2:
            rep.warnings.append(f"Only {len(sites)} registration keys fit (wanted {2*n}); "
                                "increase --wall if alignment is loose.")

    # demolding aids
    from scipy.spatial import cKDTree
    cav_tree = cKDTree(trimesh.sample.sample_surface(to_trimesh(cavity), 60000, seed=1)[0])

    def _r_out(beta):
        u = unit(beta)[:2]
        seg = shell.intersection(LineString([(0, 0), tuple(u * 1e4)]))
        return max(Point(0, 0).distance(Point(c)) for c in np.asarray(seg.coords)) if not seg.is_empty else 0

    seam_list = []
    zz = np.linspace(0, H, 60)
    for j in range(n if n > 2 else 1):
        beta = phi + (90 if n == 2 else sector * (j + 0.5))
        rr = np.linspace(-_r_out(beta + 180), _r_out(beta), 120) if n == 2 else np.linspace(0, _r_out(beta), 60)
        u = unit(beta)
        P = (rr[:, None, None] * u[None, None, :] + zz[None, :, None] * np.array([0, 0, 1.0])).reshape(-1, 3)
        seam_list.append((P, unit(beta + 90)))
    # print position of each piece (outer face on the bed, cavity up), then carve
    Ts = [print_transform(to_trimesh(pc), unit(c)) for pc, c in zip(pieces, centres)]
    blocks = list(pieces)
    if s.slim:
        before = sum(p.volume() for p in pieces)
        pieces = [_clean_bodies(slim_piece(pc, T, cavity, H, s))[0] for pc, T in zip(pieces, Ts)]
        rep.slim_saved_cm3 = round((before - sum(p.volume() for p in pieces)) / 1000, 1)
    pieces = add_pry_notches2(pieces, seam_list, H, cav_tree, s, rep)
    pieces = add_air_vents(pieces, tm, float(tm.bounds[1, 2]) - 3.0, H, s, rep)
    if s.slim and s.raft > 0:
        pieces = [add_mini_raft(pc, T, s, b) for pc, T, b in zip(pieces, Ts, blocks)]

    # export
    tms = []
    for i, (pc, c, T) in enumerate(zip(pieces, centres, Ts), 1):
        if len(pc.decompose()) > 1:
            rep.warnings.append(f"Piece {i} came out as several loose bodies: a parting "
                                "plane cuts off part of a core or thin feature. Try --pieces "
                                "with another count or re-orient the model.")
        t = to_trimesh(pc)
        tms.append(t)
        f1 = out / f"piece_{i}_assembled.stl"
        f2 = out / f"piece_{i}_print.stl"
        t.export(f1)
        q = t.copy(); q.apply_transform(T)
        info = overhang_info(q, cav_tree, T)
        rep.pieces_detail.append(dict(piece=i, pull_dir=[round(float(v), 3) for v in unit(c)],
                                      print_overhang_cm2=info["overhang_cm2"],
                                      print_cavity_overhang_cm2=info["cavity_overhang_cm2"]))
        q.export(f2)
        rep.files += [f1.name, f2.name]

    bar = wick_bar(shell, s)
    bar.export(out / "wick_centering_bar.stl")
    model_out = out / "model_in_mold_orientation.stl"
    tm.export(model_out)
    rep.files += ["wick_centering_bar.stl", model_out.name]

    mold_tm = to_trimesh(mold)
    rep.mold_dims_mm = [round(float(v), 1) for v in mold_tm.extents]
    rep.mold_volume_cm3 = round(sum(p.volume() for p in pieces) / 1000, 1)

    render_preview(tms, centres, tm, out / "preview.png",
                   results[n]["undercut_points"])
    rep.files.append("preview.png")
    (out / "report.json").write_text(json.dumps(asdict(rep), indent=2))
    return rep


# --------------------------------------------------------------------------- #
# planes method: general parting planes found by parting.py
# --------------------------------------------------------------------------- #
def _trim_cell(m: mf.Manifold, G, C) -> mf.Manifold:
    for g, c in zip(G, C):
        ng = float(np.linalg.norm(g))
        m = m.trim_by_plane(list(g / ng), float(-c / ng))
    return m


def _clean_bodies(m: mf.Manifold, min_abs=50.0, min_rel=0.005):
    """Drop numerical slivers; return (manifold, number of real bodies)."""
    parts = m.decompose()
    if len(parts) <= 1:
        return m, len(parts)
    vols = [p.volume() for p in parts]
    keep = [p for p, v in zip(parts, vols) if v >= max(min_abs, min_rel * max(vols))]
    out = keep[0]
    for p in keep[1:]:
        out = out + p
    return out, len(keep)


def _pour_only_cavity(model_m, tm, H, s, rep):
    """Wax volume: model + pour opening (no wick channel)."""
    keep = s.wick_d
    s.wick_d = 0.0
    try:
        cav = build_cavity(tm, model_m, H, s, rep)
    finally:
        s.wick_d = keep
    return cav


def print_orientation_vec(piece: trimesh.Trimesh, down: np.ndarray) -> trimesh.Trimesh:
    p = piece.copy()
    T = trimesh.geometry.align_vectors(down, [0, 0, -1])
    p.apply_transform(T)
    p.apply_translation([-p.bounds[0, 0] - p.extents[0] / 2,
                         -p.bounds[0, 1] - p.extents[1] / 2, -p.bounds[0, 2]])
    return p


def _bed_direction(t: trimesh.Trimesh, k, cells, dirs, d_pull):
    """Pick the print 'down' direction: a flat face of the piece whose normal lies
    in the piece's release cone (cavity then faces up, no supports); else the
    pull direction itself."""
    v = cells.viol_by_cell[k]
    R = set(np.where(v <= v.min() + 3)[0].tolist())   # cavity at most ~3 samples rough
    nrm = t.face_normals; area = t.area_faces
    key = np.round(nrm, 2)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    areas = np.bincount(inv.ravel(), weights=area)
    best = (0.0, d_pull)
    for u_i in np.argsort(-areas)[:12]:
        m = uniq[u_i] / (np.linalg.norm(uniq[u_i]) + 1e-12)
        j = int(np.argmax(dirs @ m))
        if j in R and dirs[j] @ m > 0.99 and areas[u_i] > best[0]:
            best = (float(areas[u_i]), m)
    return best[1], best[0] > 0


def flat_print_orientation(t: trimesh.Trimesh, min_face_frac=0.03, cavity_tree=None):
    """Rest the piece on one of its flat faces. Among the planar faces (outer block
    faces, parting faces), pick the one that leaves the least overhanging area
    (faces steeper than 45 deg facing down, above the bed); ties -> larger contact.
    Overhang inside the cavity (cavity_tree: KD-tree of wax-surface samples) counts
    10x: supports there mark the candle. Returns (oriented copy, info dict)."""
    in_cav = np.zeros(len(t.faces), bool)
    if cavity_tree is not None:
        d, _ = cavity_tree.query(t.triangles_center)
        in_cav = d < 0.3
    nrm, area = t.face_normals, t.area_faces
    key = np.round(nrm, 3)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    areas = np.bincount(inv, weights=area)
    cands = []
    for u_i in np.argsort(-areas)[:16]:
        if areas[u_i] < min_face_frac * area.sum():
            break
        n = uniq[u_i] / np.linalg.norm(uniq[u_i])
        # the face must be on the outside of the piece: nothing below its plane
        h = t.vertices @ n
        on_face = inv == u_i
        if h.max() - np.max(t.triangles_center[on_face] @ n) > 0.05:
            continue
        T = trimesh.geometry.align_vectors(n, [0, 0, -1])
        q = t.copy(); q.apply_transform(T); q.apply_translation([0, 0, -q.bounds[0, 2]])
        q.metadata["down"] = n
        zc = q.triangles_center[:, 2]
        over = (q.face_normals[:, 2] < -0.74) & (zc > 0.3)
        over_a = float(q.area_faces[over].sum()) + 9 * float(q.area_faces[over & in_cav].sum())
        cav_a = float(q.area_faces[over & in_cav].sum())
        contact = float(q.area_faces[(q.face_normals[:, 2] < -0.999) & (zc < 0.05)].sum())
        cands.append((over_a, contact, float(q.extents[2]), q, cav_a, float(q.area_faces[over].sum())))
    if not cands:
        return None, dict(flat_on_bed=False)
    # within ~3 cm2 of the least overhang, take the most stable: low and broad
    least = min(c[0] for c in cands)
    ok = [c for c in cands if c[0] <= least + 300]
    _, contact, hgt, q, cav_a, raw = min(ok, key=lambda c: c[2] / math.sqrt(max(c[1], 1.0)))
    best = (None, q, dict(flat_on_bed=True, overhang_cm2=round(raw / 100, 1),
                          cavity_overhang_cm2=round(cav_a / 100, 2),
                          bed_contact_cm2=round(contact / 100, 1), height_mm=round(hgt, 1)))
    q = best[1]
    best[2]["down"] = q.metadata["down"]
    q.apply_translation([-q.bounds[0, 0] - q.extents[0] / 2, -q.bounds[0, 1] - q.extents[1] / 2, 0])
    return q, best[2]


def _key_sites(pts_face, nrm_ab, cells, a, b, cav_tree, bmin, bmax, s, margin):
    """Up to 2 key centres on the a|b face, away from cavity, edges and block faces."""
    r = s.key_d / 2 + s.clearance
    need = r + margin
    P = pts_face
    d_cav, _ = cav_tree.query(P)
    ok = d_cav >= need + s.key_h * 0.2
    ok &= np.all((P - bmin >= need + s.groove_depth) & (bmax - P >= need + s.groove_depth), 1)
    if not ok.any():
        return []
    # whole key footprint must stay on this face: ring test on both sides
    t1 = np.cross(nrm_ab, [0, 0, 1.0] if abs(nrm_ab[2]) < 0.9 else [1.0, 0, 0])
    t1 /= np.linalg.norm(t1); t2 = np.cross(nrm_ab, t1)
    ring = [need * (math.cos(a_) * t1 + math.sin(a_) * t2) for a_ in np.linspace(0, 2 * np.pi, 9)[:-1]]
    P = P[ok]
    good = np.ones(len(P), bool)
    for v in ring:
        good &= cells.assign(P + v - 0.05 * nrm_ab) == a
        good &= cells.assign(P + v + 0.05 * nrm_ab) == b
    P = P[good]
    if len(P) == 0:
        return []
    if len(P) == 1:
        return [P[0]]
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    i, j = np.unravel_index(np.argmax(D), D.shape)
    return [P[i], P[j]] if D[i, j] > 2 * need else [P[i]]


# --------------------------------------------------------------------------- #
# tongue-and-groove seal around the cavity on a parting face
# --------------------------------------------------------------------------- #
SEAL_RELEASE_DEG = 40.0     # stepped 45 deg flanks: the first piece off must move within this of the normal


def _plane_frame(n, origin):
    n = np.asarray(n, float) / np.linalg.norm(n)
    t1 = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0]); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = t1, t2, n, origin
    return M                                   # local (u, v, w) -> world; w along n


def _areas(g):
    """Only the polygon parts of a shapely geometry (clipping can leave lines/points)."""
    from shapely.geometry import MultiPolygon
    if g.is_empty:
        return g
    if g.geom_type == "Polygon":
        return g
    parts = [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon" and x.area > 0.05]
    parts += [y for x in getattr(g, "geoms", []) if x.geom_type == "MultiPolygon" for y in x.geoms]
    return MultiPolygon(parts) if parts else Polygon()


def tongue_seal(pieces, p, q, face_pts, n_qp, wax_t, wax_m, s, low=False, block=None):
    """Raised tongue on piece q (around the cavity outline on the q|p face),
    matching groove in piece p (the piece that comes off first).
    face_pts: points on the shared face; n_qp: unit normal from q into p.
    Returns the sealed length in mm (0 if nothing could be placed)."""
    from shapely.geometry import MultiPoint
    n = np.asarray(n_qp, float); n /= np.linalg.norm(n)
    o = face_pts.mean(0); o = o - (o @ n - float(np.median(face_pts @ n))) * n
    M = _plane_frame(n, o); Minv = np.linalg.inv(M)
    uv = trimesh.transform_points(face_pts, Minv)[:, :2]
    face = MultiPoint(uv).convex_hull.buffer(-s.seal_edge)
    if face.is_empty or face.area < 1:
        return 0.0
    cav = None
    for dz in (0.0, 0.013, -0.017, 0.031, -0.043):   # a plane exactly through mesh vertices
        sec = wax_t.section(plane_origin=o + dz * n, plane_normal=n)   # can give open loops
        if sec is None:
            continue
        try:
            p2, _ = sec.to_2D(to_2D=Minv)
            cav = unary_union(p2.polygons_full).buffer(0)
        except Exception:
            cav = None
        if cav is not None and not cav.is_empty:
            break
    if cav is None or cav.is_empty:
        return 0.0
    m, c = s.seal_margin, s.clearance
    if low:   # TPU bead on a sliding seam: low and narrow, squeezes out as the piece flexes
        w, h, steps = s.low_seal_width, s.low_seal_height, 2
    else:
        w, h, steps = s.seal_width, s.seal_height, 3
    inset = h / steps                          # 45 deg flanks: inset per step = step height
    hl = h / steps
    tongue, groove = None, None
    length = 0.0
    for k in range(steps):
        lo_off, hi_off = m + k * inset, m + w - k * inset
        if hi_off - lo_off < 0.4:
            break
        band = _areas(cav.buffer(hi_off, join_style=1).difference(cav.buffer(lo_off, join_style=1))
                      .intersection(face))
        gband = _areas(cav.buffer(hi_off + c, join_style=1).difference(cav.buffer(max(lo_off - c, 0.1), join_style=1))
                       .intersection(face.buffer(c)))
        if band.is_empty or band.area < 0.5:
            break
        if k == 0:
            length = band.area / w
        z0 = -0.5 if k == 0 else k * hl            # base step sinks into piece q
        t = extrude(band, z0, (k + 1) * hl)
        g = extrude(gband, -0.01 if k == 0 else k * hl, (k + 1) * hl + c)
        tongue = t if tongue is None else tongue + t
        groove = g if groove is None else groove + g
    if tongue is None:
        return 0.0
    tongue = transform_manifold(tongue, M) - wax_m          # never into the cavity
    if block is not None:
        tongue = tongue ^ block                              # never outside the (trimmed) block
    groove = transform_manifold(groove, M)
    pieces[q] = pieces[q] + tongue
    pieces[p] = pieces[p] - groove
    return float(length)


def _pins(pieces, p, q, face_pts, n_qp, cells, cav_tree, bmin, bmax, s):
    sites = _key_sites(face_pts, n_qp, cells, q, p, cav_tree, bmin, bmax, s, KEY_MARGIN)
    r0 = s.key_d / 2
    r1 = max(0.6, r0 - s.key_h)
    for c in sites:
        pieces[q] = pieces[q] + frustum_along(c, n_qp, s.key_h, r0, r1, back=0.5)
        pieces[p] = pieces[p] - frustum_along(c, n_qp, s.key_h + s.clearance, r0 + s.clearance,
                                              r1 + s.clearance, back=0.5)
    return len(sites)


# --------------------------------------------------------------------------- #
# demolding aids: air vents and pry notches
# --------------------------------------------------------------------------- #
def find_air_traps(wax_t: trimesh.Trimesh, z_free: float, radius=8.0, min_nz=0.5, cluster=6.0):
    """High points of the cavity in the pouring position (z up) where air collects
    instead of rising to the pour opening: upward-facing surface points that are
    the highest of everything within `radius`, below z_free. Uses dense surface
    samples, not mesh vertices (long flat triangles have no vertices mid-face)."""
    from scipy.spatial import cKDTree
    w = _decimate(wax_t, 120000)
    n_s = int(min(250000, max(40000, w.area / 0.6)))
    v, fi = trimesh.sample.sample_surface(w, n_s, seed=3)
    nz = w.face_normals[fi][:, 2]
    tree = cKDTree(v)
    cand = np.where((nz > min_nz) & (v[:, 2] < z_free))[0]
    peaks = []
    for i in cand:
        nb = tree.query_ball_point(v[i], radius)
        if v[i, 2] >= v[nb, 2].max() - 0.05:
            peaks.append(v[i])
    out = []
    for p in sorted(peaks, key=lambda p: -p[2]):
        if all(np.linalg.norm(p - q) > cluster for q in out):
            out.append(np.asarray(p))
    return out, w


def add_air_vents(pieces, wax_t, z_free, H, s, rep):
    """Vertical vent from each air trap to the top of the mold."""
    if s.vent_d <= 0:
        return pieces
    traps, w = find_air_traps(wax_t, z_free)
    vents = None
    for p in traps:
        blocked = w.ray.intersects_any(np.array([p + [0, 0, 0.05]]), np.array([[0, 0, 1.0]]))[0]
        if blocked:
            rep.vents.append(dict(at=[round(float(x), 1) for x in p], status="blocked: candle above"))
            continue
        c = mf.Manifold.cylinder(H + 2 - (p[2] - 0.6), s.vent_d / 2, s.vent_d / 2, 24) \
              .translate([float(p[0]), float(p[1]), float(p[2]) - 0.6])
        vents = c if vents is None else vents + c
        rep.vents.append(dict(at=[round(float(x), 1) for x in p], status="vented"))
    if vents is not None:
        pieces = [pc - vents for pc in pieces]
    blocked = [v_ for v_ in rep.vents if v_["status"] != "vented"]
    if blocked:
        rep.warnings.append(f"{len(blocked)} air trap(s) have candle directly above them, so no straight "
                            "vent fits: tilt the mold while pouring or drill a vent by hand.")
    return pieces


def add_pry_notches(pieces, seams, outline, H, cav_tree, s, rep):
    """V-notches straddling each seam on the outside of the block (two per seam,
    on the side faces), for a flat screwdriver to twist the pieces apart.
    seams: list of (points_on_seam_face, unit_normal); outline: shapely polygon
    of the block's footprint."""
    if s.pry_depth <= 0:
        return pieces
    from shapely.geometry import Point as SPoint
    ext = outline.exterior
    coords = np.asarray(ext.coords)
    notches = None
    count = 0
    for P, n in seams:
        n = np.asarray(n, float); n /= np.linalg.norm(n)
        if abs(n[2]) > 0.7:          # (near-)horizontal seam: its outer edge runs round the sides
            pass
        # points of this seam on the outside of the block, away from top/bottom and corners
        d_out = np.array([ext.distance(SPoint(x, y)) for x, y in P[:, :2]])
        side = P[(d_out < 1.0) & (P[:, 2] > 0.15 * H) & (P[:, 2] < 0.85 * H)]
        if len(side) == 0:
            continue
        # spread: pick 2 far-apart sites
        picks = [side[np.argmin(side[:, 2])]]
        far = side[np.argmax(np.linalg.norm(side - picks[0], axis=1))]
        if np.linalg.norm(far - picks[0]) > 25:
            picks.append(far)
        for c in picks:
            # outward normal of the nearest outline edge
            q = ext.interpolate(ext.project(SPoint(c[0], c[1])))
            k = int(np.argmin([SPoint(*coords[i]).distance(q) + SPoint(*coords[i + 1]).distance(q)
                               for i in range(len(coords) - 1)]))
            e2 = coords[k + 1] - coords[k]
            m = np.array([e2[1], -e2[0], 0.0]); m /= np.linalg.norm(m)
            if outline.contains(SPoint(*(np.array([q.x, q.y]) + m[:2] * 0.5))):
                m = -m
            c = np.array([q.x, q.y, c[2]])
            if cav_tree.query(c - m * (s.pry_depth + 2.0))[0] < 2.0:   # keep clear of the cavity
                continue
            e = np.cross(n, m)
            if np.linalg.norm(e) < 0.3:
                continue
            e /= np.linalg.norm(e)
            T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = n, m, e, c
            half = s.pry_width / 2
            tri = Polygon([(-half, 0.6), (half, 0.6), (0, -s.pry_depth)])
            prism = transform_manifold(extrude(tri, -s.pry_length / 2, s.pry_length / 2), T)
            notches = prism if notches is None else notches + prism
            count += 1
    if notches is not None:
        pieces = [pc - notches for pc in pieces]
    rep.pry_notches = count
    return pieces


# --------------------------------------------------------------------------- #
# block sizing and trimming
# --------------------------------------------------------------------------- #
def seal_wall(s):
    """Wall needed so the tongue loop fits all the way round: cavity gap + ridge +
    clearance + edge band."""
    return s.seal_margin + s.seal_width + s.clearance + s.seal_edge + 0.25


def chamfer_block(block: mf.Manifold, outline, z0, z1, cav_pts, keep, min_cut=3.0):
    """Cut a 45 deg flat off the edges of the extruded outline (vertical edges and
    the top rim; the base stays full for standing), each as deep as it can go while staying `keep` mm away
    from the cavity. Returns (block, footprint outline after the vertical cuts,
    list of cut planes)."""
    from shapely.geometry import Polygon as SPoly
    ring = np.asarray(outline.exterior.coords)[:-1]
    if not SPoly(ring).exterior.is_ccw:
        ring = ring[::-1]
    nE = len(ring)
    edge_n = []
    for i in range(nE):
        d = ring[(i + 1) % nE] - ring[i]
        nn = np.array([d[1], -d[0], 0.0]); edge_n.append(nn / np.linalg.norm(nn))
    cuts = []

    def try_cut(nrm, corner):
        nrm = nrm / np.linalg.norm(nrm)
        d_cut = float((cav_pts @ nrm).max()) + keep
        d_corner = float(corner @ nrm)
        if d_corner - d_cut > min_cut:
            cuts.append((nrm, d_cut))

    for i in range(nE):                       # vertical edge at vertex i (between edges i-1 and i)
        nrm = edge_n[i - 1] + edge_n[i]
        try_cut(nrm, np.r_[ring[i], 0.0])
    for i in range(nE):                       # top and bottom rims of each side
        mid = np.r_[(ring[i] + ring[(i + 1) % nE]) / 2, 0.0]
        try_cut(edge_n[i] + np.array([0, 0, 1.0]), mid + [0, 0, z1])
        # bottom rim stays square: the mold stands on that face while you pour
    out = block
    foot = outline
    for nrm, d in cuts:
        out = out.trim_by_plane(list(-nrm), -d)               # keep nrm.x <= d
        if abs(nrm[2]) < 1e-9:                                 # vertical cut changes the footprint
            from shapely.geometry import box as sbox_
            R = 1e4
            t = np.array([-nrm[1], nrm[0]])
            c = nrm[:2] * d
            hp = SPoly([c + t * R, c + t * R - nrm[:2] * R, c - t * R - nrm[:2] * R, c - t * R])
            foot = foot.intersection(hp)
    return out, foot, cuts


# --------------------------------------------------------------------------- #
# carve each piece to the candle: keep a wall round the cavity, printable as-is
# --------------------------------------------------------------------------- #
def print_transform(piece: trimesh.Trimesh, down: np.ndarray) -> np.ndarray:
    """4x4 transform that puts `down` on the bed and centres the piece."""
    T = trimesh.geometry.align_vectors(np.asarray(down, float), [0, 0, -1])
    b = trimesh.transform_points(piece.vertices, T)
    lo, hi = b.min(0), b.max(0)
    S = np.eye(4); S[:3, 3] = [-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]]
    return S @ T


def _raster(geom, X, Y):
    """Boolean mask of the grid points (X, Y) inside a shapely geometry."""
    import shapely
    if geom is None or geom.is_empty:
        return np.zeros(X.shape, bool)
    return shapely.contains_xy(geom, X, Y)


def slim_piece(piece: mf.Manifold, T: np.ndarray, cavity: mf.Manifold, H: float, s,
               pitch=0.35, layer=0.5) -> mf.Manifold:
    """Carve the piece (in its print position T, bed at z=0) down to what it needs:
    material within s.wall of the cavity, plus the bottom s.slim_foot mm of the mold
    (so it stands while pouring).

    Works on a voxel grid in the print frame (pitch mm across, layer mm up). Going
    down from the seam face, each layer keeps what it needs plus the layer above
    eroded by one voxel, so the outside leans out by at most pitch per layer (about
    40 degrees from vertical). Any part of a layer that would then hang more than one
    voxel out over the layer below (a V that has narrowed to a knife edge, the tip of
    a thin bulge) gets a support wall at least 5 voxels wide straight down to the bed,
    so nothing floats. The result is meshed with marching cubes on a
    lightly smoothed mask: a smooth slope rather than steps, with no ledges."""
    from scipy import ndimage
    from skimage import measure
    Pm = transform_manifold(piece, T)
    cav = transform_manifold(cavity, T)
    D = float(s.wall) + 0.8             # margin for the voxel grid and the smoothing
    x0, y0, _, x1, y1, zmax = Pm.bounding_box()
    pad = 2 * pitch
    xs = np.arange(x0 - pad, x1 + pad + pitch, pitch)
    ys = np.arange(y0 - pad, y1 + pad + pitch, pitch)
    zs = np.arange(-2 * layer, zmax + D + layer, layer)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    cavm = np.stack([_raster(cs_to_shapely(cav.slice(float(z))), X, Y) for z in zs])
    dist = ndimage.distance_transform_edt(~cavm, sampling=(layer, pitch, pitch))
    need = dist <= D
    if s.slim_foot > 0:                 # bottom of the mold in casting position
        slab = mf.Manifold.cube([1e4, 1e4, s.slim_foot]).translate([-5e3, -5e3, -1.0])
        foot = transform_manifold(piece ^ slab, T)
        for k, z in enumerate(zs):
            if -layer < z < zmax + layer:
                g = cs_to_shapely(foot.slice(float(min(max(z, 0.05), zmax - 0.05))))
                if not g.is_empty:
                    need[k] |= _raster(g.buffer(pitch), X, Y)
    cross = ndimage.generate_binary_structure(2, 1)
    square = np.ones((3, 3), bool)
    ktop = int(np.searchsorted(zs, zmax + layer))
    S = np.zeros_like(need)
    S[ktop - 1] = need[ktop - 1]
    sup = np.zeros_like(need[0])                  # vertical support walls, never eroded
    for k in range(ktop - 2, -1, -1):
        up = S[k + 1]
        st = square if k % 3 == 0 else cross     # octagon-shaped steps, < 40 deg every way
        low = need[k] | ndimage.binary_erosion(up & ~sup, st) | sup
        hang = up & ~ndimage.binary_dilation(low, square)   # nothing within one voxel below
        if hang.any():
            lab, n = ndimage.label(hang, square)
            sizes = ndimage.sum(hang, lab, np.arange(1, n + 1))
            speck = np.isin(lab, 1 + np.flatnonzero(sizes < 6)) & ~need[k + 1]
            S[k + 1] &= ~speck                   # raster specks: trim, don't prop up
            hang &= ~speck
        if hang.any():                           # real edges: a wall >= 5 voxels wide to the bed
            sup = sup | ndimage.binary_dilation(hang, square, iterations=2)
            low = low | sup
        S[k] = low
    S[:2] = S[2] | S[:2]                         # bed layers: no narrowing at the very bottom
    vol = ndimage.gaussian_filter(S.astype(np.float32), sigma=(1.2, 0.6, 0.6))
    vol = np.pad(vol, 1)
    v, f, _, _ = measure.marching_cubes(vol, 0.5, spacing=(layer, pitch, pitch))
    v = v - [layer, pitch, pitch] + [zs[0], xs[0], ys[0]]
    hull = trimesh.Trimesh(v[:, [1, 2, 0]], f[:, ::-1], process=True)
    if hull.volume < 0:
        hull.invert()
    lid = mf.Manifold.cube([1e4, 1e4, 1e3]).translate([-5e3, -5e3, zs[ktop - 1] + layer / 2])
    out = Pm ^ (to_manifold(hull) + lid)         # the seam faces stay as they are
    return transform_manifold(out, np.linalg.inv(T))


def add_mini_raft(piece: mf.Manifold, T: np.ndarray, s, block: mf.Manifold = None) -> mf.Manifold:
    """A thin plate on the bed (s.raft mm, in the print position T) under the piece's
    footprint, s.raft_rim wider all round, with s.raft_link-wide strips joining any
    separate footprints (body, base band, support walls), so the first layers print
    as one part and the small walls can't be knocked over by the nozzle."""
    from shapely.ops import nearest_points, unary_union
    from shapely.geometry import LineString, MultiPolygon, box
    if s.raft <= 0:
        return piece
    Pm = transform_manifold(piece, T)
    foot = cs_to_shapely(Pm.slice(min(0.1, s.raft / 2)))
    if foot.is_empty:
        return piece
    parts = sorted(foot.geoms if isinstance(foot, MultiPolygon) else [foot], key=lambda g: -g.area)
    parts = [g for g in parts if g.area > 0.05]
    links, joined = [], [parts[0]]
    rest = parts[1:]
    while rest:                                   # grow a tree: join the nearest part each time
        best = min(((unary_union(joined).distance(g), i) for i, g in enumerate(rest)))
        g = rest.pop(best[1])
        a, b = nearest_points(unary_union(joined), g)
        links.append(LineString([a, b]).buffer(s.raft_link / 2, cap_style=2))
        joined.append(g)
    plate = unary_union([g.buffer(s.raft_rim, join_style=2) for g in parts] + links).buffer(0)
    x0, y0, _, x1, y1, _ = Pm.bounding_box()     # stay inside the piece's outline, so the
    plate = plate.intersection(box(x0, y0, x1, y1))  # mold's base still stands flat
    raft = extrude(plate, 0.0, s.raft)
    if block is not None:                         # and inside its own block: never into a neighbour
        raft = raft ^ transform_manifold(block, T)
    out = Pm + raft
    return transform_manifold(out, np.linalg.inv(T))


def add_pry_notches2(pieces, seams, H, cav_tree, s, rep):
    """V-notches straddling each seam where it meets the outside of the mold
    (works on any outer shape: finds the seam face's outer edge by slicing)."""
    if s.pry_depth <= 0:
        return pieces
    from scipy.spatial import cKDTree
    mold = None
    for p in pieces:
        mold = p if mold is None else mold + p
    notches, count = None, 0
    for P, n in seams:
        n = np.asarray(n, float); n /= np.linalg.norm(n)
        o = P.mean(0); o = o - (o @ n - float(np.median(P @ n))) * n
        M = _plane_frame(n, o); Minv = np.linalg.inv(M)
        sec = cs_to_shapely(transform_manifold(mold, Minv).slice(0.0))
        if sec.is_empty:
            continue
        seam_tree = cKDTree(P)
        polys = [sec] if sec.geom_type == "Polygon" else list(sec.geoms)
        cands = []
        for poly in polys:
            ring = poly.exterior
            L = ring.length
            for t in np.arange(0, L, 2.0):
                a, b = ring.interpolate(t - 1.0), ring.interpolate(t + 1.0)
                c2 = np.array(ring.interpolate(t).coords[0])
                tan = np.array([b.x - a.x, b.y - a.y])
                if np.linalg.norm(tan) < 1e-6:
                    continue
                tan /= np.linalg.norm(tan)
                m2 = np.array([tan[1], -tan[0]])
                if poly.contains(Point(*(c2 + m2 * 0.5))):
                    m2 = -m2
                c3 = trimesh.transform_points(np.r_[c2, 0.0][None], M)[0]
                m3 = M[:3, :3] @ np.r_[m2, 0.0]
                if not (0.15 * H < c3[2] < 0.85 * H):
                    continue
                if seam_tree.query(c3)[0] > 3.0:                      # must be on this seam
                    continue
                if cav_tree.query(c3 - m3 * (s.pry_depth + 2.0))[0] < 2.0:
                    continue
                # straight enough for the notch length
                a2 = np.array(ring.interpolate(t - s.pry_length / 2).coords[0])
                b2 = np.array(ring.interpolate(t + s.pry_length / 2).coords[0])
                u_, v_ = b2 - a2, c2 - a2
                dev = abs(u_[0] * v_[1] - u_[1] * v_[0]) / (np.linalg.norm(u_) + 1e-9)
                if dev > 1.5:
                    continue
                cands.append((c3, m3))
        if not cands:
            continue
        picks = [min(cands, key=lambda c: c[0][2])]
        far = max(cands, key=lambda c: np.linalg.norm(c[0] - picks[0][0]))
        if np.linalg.norm(far[0] - picks[0][0]) > 25:
            picks.append(far)
        for c3, m3 in picks:
            e = np.cross(n, m3)
            if np.linalg.norm(e) < 0.3:
                continue
            e /= np.linalg.norm(e)
            Tn = np.eye(4); Tn[:3, 0], Tn[:3, 1], Tn[:3, 2], Tn[:3, 3] = n, m3, e, c3
            half = s.pry_width / 2
            tri = Polygon([(-half, 0.6), (half, 0.6), (0, -s.pry_depth)])
            prism = transform_manifold(extrude(tri, -s.pry_length / 2, s.pry_length / 2), Tn)
            notches = prism if notches is None else notches + prism
            count += 1
    if notches is not None:
        pieces = [pc - notches for pc in pieces]
    rep.pry_notches = count
    return pieces


def overhang_info(q: trimesh.Trimesh, cav_tree, T):
    """Overhang (cm2) of a print-oriented piece; ledges of the 45-degree slab steps
    (<= 1 layer wide) are not counted. Cavity overhang reported separately."""
    zc = q.triangles_center[:, 2]
    down = (q.face_normals[:, 2] < -0.74) & (zc > 0.3)
    in_cav = np.zeros(len(q.faces), bool)
    if cav_tree is not None and down.any():
        back = trimesh.transform_points(q.triangles_center[down], np.linalg.inv(T))
        d, _ = cav_tree.query(back)
        in_cav[np.where(down)[0]] = d < 0.3
    # a step ledge has material within ~1 layer horizontally just below it
    outer = down & ~in_cav
    if outer.any():
        pts = q.triangles_center[outer] - [0, 0, 0.6]
        ok = np.zeros(len(pts), bool)
        for dx, dy in ((1.1, 0), (-1.1, 0), (0, 1.1), (0, -1.1)):
            ok |= q.contains(pts + [dx, dy, 0]) if q.is_watertight else ok
        ledge = np.zeros(len(q.faces), bool); ledge[np.where(outer)[0][ok]] = True
        outer &= ~ledge
    return dict(overhang_cm2=round(float(q.area_faces[outer | (down & in_cav)].sum()) / 100, 1),
                cavity_overhang_cm2=round(float(q.area_faces[down & in_cav].sum()) / 100, 2))


def make_mold_planes(tm, M_model, out: Path, s: Settings, rep: Report) -> Report:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import parting
    from scipy.spatial import cKDTree

    H = float(tm.bounds[1, 2]) + s.reservoir
    pad = s.wall + s.groove_depth
    bmin = np.r_[tm.bounds[0, :2] - pad, 0.0]
    bmax = np.r_[tm.bounds[1, :2] + pad, H]

    # analysis on a lighter copy of the wax shape (model + pour opening)
    an = tm if len(tm.faces) <= 120000 else _decimate(tm, 120000)
    wax_an = _pour_only_cavity(to_manifold(an), an, H, s, Report())
    wax_an_t = to_trimesh(wax_an)
    sym = None
    if s.symmetry != "off":
        ns, os_, mdev, p95 = parting.find_mirror_plane(an)
        rep.symmetry = dict(plane_normal=[round(float(v), 4) for v in ns], plane_offset=round(os_, 3),
                            mean_dev_mm=round(mdev, 3), p95_dev_mm=round(p95, 3))
        print(f"Mirror plane: normal {np.round(ns, 3).tolist()}, offset {os_:.2f} mm, "
              f"deviation mean {mdev:.2f} / 95% {p95:.2f} mm")
        if s.symmetry == "on" or p95 <= 0.01 * float(an.scale) + 0.5:
            sym = (ns, os_)
        else:
            print("  model not symmetric enough - free-form planes")
    print(f"Plane search on {len(an.faces)} triangles (up to {s.max_pieces} pieces"
          f"{', mirror-symmetric' if sym else ''}):")
    cells, order, ifaces, table = parting.solve(
        wax_an_t, bmin, bmax, k_max=s.max_pieces, samples=s.samples,
        tol=s.undercut_tol, seed=s.seed, log=print, symmetry=sym,
        tilt=s.tilt, tilt_gain=(s.tilt_gain / 100, 0.2))
    rep.plane_tier = getattr(cells, "tier", "")
    rep.layout = getattr(cells, "layout", "") or ""
    pts, nrm, V, Hm, dirs = cells.samples
    rep.plane_search = table
    rep.chosen_pieces = cells.K
    rep.undercut_by_pieces = {str(cells.K): {"undercut_area_pct": round(100 * cells.violation, 2)}}
    if order is None:
        rep.warnings.append("No collision-free removal order found for the parting planes; "
                            "pieces are exported but may bind against each other.")
        order = [(k, int(np.argmin(cells.viol_by_cell[k]))) for k in range(cells.K)]
    if cells.violation > s.undercut_tol:
        rep.warnings.append(
            f"Best planar split still locks {100*cells.violation:.1f}% of the surface "
            f"with {cells.K} pieces (see pieces_detail / demold check). " +
            ("In TPU, flex the pieces off those spots." if s.material == "tpu" else
             "Print in TPU (--material tpu), allow more pieces (--max-pieces) or simplify "
             "the model there."))

    # --- full-resolution mold body --------------------------------------------
    block = mf.Manifold.cube(list(bmax - bmin)).translate(list(bmin))
    cavity = build_cavity(tm, M_model, H, s, rep)
    shell = sbox(bmin[0], bmin[1], bmax[0], bmax[1])
    rep.wall_used_mm = round(s.wall, 2)
    if s.trim:
        cav_pts = trimesh.sample.sample_surface(to_trimesh(cavity), 60000, seed=2)[0]
        block, shell, cuts = chamfer_block(block, shell, 0.0, H, cav_pts, s.wall)
        rep.trim_cuts = len(cuts)
    mold = block - cavity
    g = strap_grooves(shell, H, s)
    if g is not None:
        mold = mold - g
    pieces = [_clean_bodies(_trim_cell(mold, cells.G[k], cells.C[k]))[0] for k in range(cells.K)]

    # --- removal order + pull directions, checked by demold simulation -----------
    # (on the analysis geometry: slide each piece 0.5 mm, measure overlap)
    mold_an = block - wax_an
    pieces_an = [_clean_bodies(_trim_cell(mold_an, cells.G[k], cells.C[k]))[0] for k in range(cells.K)]
    plan_rank = {k: i for i, (k, _) in enumerate(order)}
    planned_dir = dict(order)
    remaining = set(range(cells.K))
    plan, detail = [], []
    STEP, CLEAN = 0.5, 1.0

    mirror = getattr(cells, "mirror", {})
    chosen = {}

    def cand_dirs(k):
        q = mirror.get(k)
        if q is not None and q in chosen:            # mirrored pair: mirrored direction
            return [int(cells.mirror_dir[chosen[q]])]
        R = list(cells.release[k]) or [int(np.argmin(cells.viol_by_cell[k]))]
        c = dirs[R].sum(0); c /= np.linalg.norm(c) + 1e-12
        R.sort(key=lambda j: -(dirs[j] @ c))          # most central first
        sep_ok = [j for j in R if all(dirs[j] @ parting.separating_normal(cells, k, q) <= 0.0
                                      for q in remaining if q != k)]
        out = ([planned_dir[k]] if planned_dir[k] in sep_ok else []) + sep_ok[:4]
        if not out:                       # nothing collision-free: still try the best few
            out = R[:3]
        return list(dict.fromkeys(out))

    def overlap(k, j):
        moved = pieces_an[k].translate(list(dirs[j] * STEP))
        w = (moved ^ wax_an).volume()
        pc = sum((moved ^ pieces_an[q]).volume() for q in remaining if q != k)
        return w, pc

    while remaining:
        best = None
        for k in sorted(remaining, key=lambda k: plan_rank[k]):
            for j in cand_dirs(k):
                w, pc = overlap(k, j)
                sc = (w + pc, plan_rank[k])
                if best is None or sc < best[0]:
                    best = (sc, k, j, w, pc)
                if w + pc <= CLEAN:
                    break
            if best and best[0][0] <= CLEAN:
                break
        _, k, j, w, pc = best
        remaining.discard(k)
        chosen[k] = j
        plan.append((k, j))
        detail.append(dict(step=len(plan), cell=int(k),
                           pull_dir=[round(float(v), 3) for v in dirs[j]],
                           locked_area_pct=round(100 * float(cells.viol_by_cell[k].min()) / len(pts), 2),
                           wax_overlap_mm3_at_0_5mm=round(w, 2),
                           piece_overlap_mm3_at_0_5mm=round(pc, 2),
                           releases_cleanly=bool(w + pc <= CLEAN)))
    order = plan
    stuck = [d_["step"] for d_ in detail if not d_["releases_cleanly"]]
    if stuck and s.material == "tpu":
        rep.warnings.append("Demold simulation: piece(s) " + ", ".join(map(str, stuck)) +
                            f" rub slightly (> {CLEAN} mm3 after 0.5 mm of rigid pull); TPU flexes past this.")
    elif stuck:
        rep.warnings.append("Demold simulation: piece(s) " + ", ".join(map(str, stuck)) +
                            f" still rub/lock (> {CLEAN} mm3 overlap after 0.5 mm of pull). "
                            "Small values usually free with mold release and wax shrinkage; "
                            "large ones need TPU or a model edit.")

    # --- registration keys, only where the removal order allows ----------------
    pos = {k: i for i, (k, _) in enumerate(order)}
    pull = {k: dirs[j] for k, j in order}
    cav_samples = trimesh.sample.sample_surface(wax_an_t, 60000, seed=1)[0]
    cav_tree = cKDTree(cav_samples)
    cos_key = math.cos(math.radians(parting.KEY_RELEASE_DEG))
    r0 = s.key_d / 2
    r1 = max(0.6, r0 - s.key_h)            # 45 deg flanks
    keys, skipped = 0, 0
    done = set()
    unsealed = []
    for (a, b) in ifaces:
        if (b, a) in done:
            continue
        done.add((a, b))
        p_, q_ = (a, b) if pos[a] < pos[b] else (b, a)      # p_ comes off first
        n_qp = parting.separating_normal(cells, q_, p_)     # from q into p
        face_pts = ifaces[(q_, p_)][0]
        num = {k: i + 1 for i, (k, _) in enumerate(order)}
        angle = math.degrees(math.acos(max(-1.0, min(1.0, float(pull[p_] @ n_qp)))))
        low = angle > SEAL_RELEASE_DEG
        if s.seal == "tongue" and (not low or s.material == "tpu"):
            L = tongue_seal(pieces, p_, q_, face_pts, n_qp, wax_an_t, cavity, s, low=low, block=block)
            kind = ("low tongue" if low else "tongue") if L else "none"
            rep.seals.append(dict(pieces=[num[q_], num[p_]], kind=kind,
                                  length_mm=round(L), pull_angle_deg=round(angle)))
            if L:
                keys += 1
                continue
        if s.seal != "none" and pull[p_] @ n_qp >= cos_key:
            nk = _pins(pieces, p_, q_, face_pts, n_qp, cells, cav_tree, bmin, bmax, s)
            if s.seal == "pins" or nk:
                rep.seals.append(dict(pieces=[num[q_], num[p_]], kind="pins", count=nk,
                                      pull_angle_deg=round(angle)))
                keys += nk
                continue
        skipped += 1
        unsealed.append(f"{num[q_]}-{num[p_]}")
        rep.seals.append(dict(pieces=[num[q_], num[p_]], kind="none", pull_angle_deg=round(angle)))
    rep.keys_placed = keys
    if skipped:
        rep.warnings.append(f"Seam(s) between pieces {', '.join(unsealed)} have no tongue or pins: "
                            "those pieces slide along the seam when they come off, so a ridge would "
                            "jam. Seal those seams from outside (putty or tape) and align by hand.")

    # --- demolding aids: pry notches on every seam, vents at air traps ------------
    seam_list, seen = [], set()
    for (a, b), (P, n_ab) in ifaces.items():
        if (b, a) not in seen:
            seen.add((a, b)); seam_list.append((P, n_ab))
    # print position of each piece (a flat face on the bed, cavity up), then carve
    Ts = {}
    for k, j in order:
        t = to_trimesh(_clean_bodies(pieces[k])[0])
        q, info = flat_print_orientation(t, cavity_tree=cav_tree)
        down = info["down"] if q is not None else _bed_direction(t, k, cells, dirs, dirs[j])[0]
        Ts[k] = (print_transform(t, down), q is not None)
    blocks = {k: pieces[k] for k in Ts}
    if s.slim:
        before = sum(p.volume() for p in pieces)
        for k in Ts:
            pieces[k] = _clean_bodies(slim_piece(pieces[k], Ts[k][0], cavity, H, s))[0]
        rep.slim_saved_cm3 = round((before - sum(p.volume() for p in pieces)) / 1000, 1)
    pieces = add_pry_notches2(pieces, seam_list, H, cav_tree, s, rep)
    pieces = add_air_vents(pieces, tm, float(tm.bounds[1, 2]) - 3.0, H, s, rep)
    if s.slim and s.raft > 0:
        for k in Ts:
            pieces[k] = add_mini_raft(pieces[k], Ts[k][0], s, blocks[k])

    # --- export ------------------------------------------------------------------
    tms, downs = [], []
    for i, (k, j) in enumerate(order, 1):          # number pieces in removal order
        pc, nb = _clean_bodies(pieces[k])
        if nb > 1:
            rep.warnings.append(f"Piece {i} is {nb} separate bodies (a parting plane cuts "
                                "fully across a feature) - print them all; they share one pull direction.")
        t = to_trimesh(pc)
        detail[i - 1]["piece"] = i
        tms.append(t); downs.append(dirs[j])
        f1, f2 = out / f"piece_{i}_assembled.stl", out / f"piece_{i}_print.stl"
        t.export(f1)
        T, flat = Ts[k]
        q = t.copy(); q.apply_transform(T)
        info = overhang_info(q, cav_tree, T)
        detail[i - 1]["print_flat_on_bed"] = bool(flat)
        detail[i - 1]["print_overhang_cm2"] = info.get("overhang_cm2")
        detail[i - 1]["print_cavity_overhang_cm2"] = info.get("cavity_overhang_cm2")
        q.export(f2)
        rep.files += [f1.name, f2.name]
    rep.pieces_detail = detail

    bar = wick_bar(shell, s)
    bar.export(out / "wick_centering_bar.stl")
    tm.export(out / "model_in_mold_orientation.stl")
    rep.files += ["wick_centering_bar.stl", "model_in_mold_orientation.stl"]
    rep.mold_dims_mm = [round(float(v), 1) for v in (bmax - bmin)]
    rep.mold_volume_cm3 = round(sum(p.volume() for p in pieces) / 1000, 1)
    lk = np.zeros(len(pts), bool)
    for k in range(cells.K):
        lk |= (cells.labels == k) & ~V[:, int(np.argmin(cells.viol_by_cell[k]))]
    render_preview_vec(tms, downs, tm, out / "preview.png", pts[lk])
    render_planes(tm, cells, ifaces, order, dirs, bmin, bmax, out / "parting_planes.png")
    planes = {"note": "mold coordinates (model flipped base-up, wick axis at x=y=0, mm). "
                      "Piece i = all points with g.x + c >= 0 for every half-space listed.",
              "split_planes": [{"normal": [round(float(v), 5) for v in n], "offset": round(float(o), 4)}
                               for n, o in cells.splits],
              "pieces": [{"piece": i + 1,
                          "pull_direction": [round(float(v), 4) for v in dirs[j]],
                          "half_spaces": [{"g": [round(float(v), 5) for v in g], "c": round(float(c), 4)}
                                          for g, c in zip(cells.G[k], cells.C[k])]}
                         for i, (k, j) in enumerate(order)]}
    (out / "parting_planes.json").write_text(json.dumps(planes, indent=2))
    rep.files += ["preview.png", "parting_planes.png", "parting_planes.json"]
    (out / "report.json").write_text(json.dumps(asdict(rep), indent=2, default=float))
    return rep


PIECE_COLORS = ["#e07b39", "#3b8fd4", "#5aa469", "#a066c9", "#d4b13b", "#c44e52",
                "#3bb5b0", "#8c564b", "#e377c2", "#7f7f7f"]


def render_planes(tm, cells, ifaces, order, dirs, bmin, bmax, out: Path):
    """Model (shown upright) coloured by mold piece, parting faces, pull arrows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mc
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.patches import Patch
    from scipy.spatial import ConvexHull
    num = {k: i for i, (k, _) in enumerate(order)}           # cell -> piece index
    d = _decimate(tm, 60000)
    owner = np.array([num.get(c, 0) for c in cells.assign(d.triangles_center)])
    R = trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0])   # upright view
    du = d.copy(); du.apply_transform(R)
    light = np.array([-0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    k = 0.35 + 0.65 * np.clip(du.face_normals @ light, 0, 1)
    fc = np.array([mc.to_rgb(PIECE_COLORS[o % 10]) for o in owner]) * k[:, None]
    faces = []
    seen = set()
    for (a, b), (P, n) in ifaces.items():
        if (b, a) in seen:
            continue
        seen.add((a, b))
        t1 = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0]); t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        uv = np.c_[P @ t1, P @ t2]
        try:
            h = ConvexHull(uv)
        except Exception:
            continue
        faces.append(trimesh.transform_points(P[h.vertices], R))
    fig = plt.figure(figsize=(17, 6.5))
    views = [(18, -60, "3D view (candle upright)"), (4, -90, "Front"), (85, -90, "Top")]
    span = float(np.max(bmax - bmin)) / 2
    ctr = trimesh.transform_points(((bmin + bmax) / 2)[None], R)[0]
    for i, (el, az, title) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d"); ax.computed_zorder = False
        ax.add_collection3d(Poly3DCollection(faces, facecolor=(0.25, 0.25, 0.25, 0.06),
                                             edgecolor=(0.15, 0.15, 0.15, 0.7), linewidth=0.9))
        ax.add_collection3d(Poly3DCollection(du.triangles, facecolors=fc, edgecolor="none"))
        for c, (cell, j) in enumerate(order):
            pts_c = du.triangles_center[owner == c]
            if len(pts_c) == 0:
                continue
            p0 = pts_c.mean(0); v = (R[:3, :3] @ dirs[j]) * span * 0.55
            ax.quiver(*p0, *v, color=PIECE_COLORS[c % 10], linewidth=2.5, arrow_length_ratio=0.25)
        ax.set_xlim(ctr[0] - span, ctr[0] + span); ax.set_ylim(ctr[1] - span, ctr[1] + span)
        ax.set_zlim(ctr[2] - span, ctr[2] + span); ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=el, azim=az); ax.set_axis_off(); ax.set_title(title, fontsize=13)
    fig.legend(handles=[Patch(color=PIECE_COLORS[c % 10], label=f"piece {c+1}") for c in range(len(order))]
               + [Patch(facecolor=(0.2, 0.2, 0.2, 0.3), edgecolor="k", label="parting faces")],
               loc="lower center", ncol=len(order) + 1, frameon=False, fontsize=11)
    fig.text(0.5, 0.075, "Arrows: direction each piece pulls off (pieces numbered in removal order)",
             ha="center", fontsize=10)
    plt.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(out, dpi=100); plt.close(fig)


def render_preview_vec(pieces, pulls, model, out: Path, undercut_pts=None):
    """Same as render_preview but exploding along arbitrary 3D pull vectors."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    colors = ["#e07b39", "#3b8fd4", "#5aa469", "#a066c9", "#d4b13b", "#c44e52",
              "#3bb5b0", "#8c564b", "#e377c2", "#7f7f7f"]
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(121, projection="3d")
    span = max(p.extents.max() for p in pieces)
    moved = []
    for i, (p, d) in enumerate(zip(pieces, pulls)):
        q = _decimate(p.copy(), 20000)
        q.apply_translation(np.asarray(d) * span * 0.45)
        moved.append(q)
        ax.add_collection3d(Poly3DCollection(q.triangles, facecolors=_shade(q.face_normals, colors[i % 10]),
                                             edgecolor="none"))
    _equal_axes(ax, moved, 0)
    ax.set_title(f"{len(pieces)}-piece mold, exploded along pull directions")
    ax.view_init(elev=28, azim=-60); ax.set_axis_off()
    ax2 = fig.add_subplot(122, projection="3d")
    t = _decimate(model, 25000).triangles
    ax2.add_collection3d(Poly3DCollection(t, alpha=0.35, facecolor="#cccccc", edgecolor="none"))
    ax2.computed_zorder = False
    if undercut_pts is not None and len(undercut_pts):
        ax2.scatter(*np.asarray(undercut_pts).T, s=4, c="red")
    _equal_axes(ax2, [model], 0)
    ax2.set_title("Model in mold orientation (red = still locked)")
    ax2.view_init(elev=28, azim=-60)
    plt.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


# --------------------------------------------------------------------------- #
# build plate: all print pieces in one file
# --------------------------------------------------------------------------- #
def _footprint_rotation(m: trimesh.Trimesh):
    """Rotation about Z that makes the XY footprint's bounding rectangle smallest."""
    from shapely.geometry import MultiPoint
    hull = MultiPoint(m.vertices[:, :2][::max(1, len(m.vertices) // 20000)]).convex_hull
    rect = hull.minimum_rotated_rectangle
    xy = np.asarray(rect.exterior.coords)[:2]
    ang = math.atan2(xy[1, 1] - xy[0, 1], xy[1, 0] - xy[0, 0])
    if rect.area > 0.95 * hull.envelope.area:        # not worth leaving the axes
        return np.eye(4)
    return trimesh.transformations.rotation_matrix(-ang, [0, 0, 1])


def _pack(sizes, W, Hp, gap):
    """Bottom-left placement of rectangles (w, h) on a W x Hp plate, with 90 deg
    rotation allowed. Returns [(x, y, rotated)] or None if they don't fit."""
    placed = []                       # (x, y, w, h)
    out = [None] * len(sizes)
    order = sorted(range(len(sizes)), key=lambda i: -max(sizes[i]) * min(sizes[i]))
    for i in order:
        best = None
        cands = {(0.0, 0.0)} | {(x + w + gap, y) for x, y, w, h in placed} | \
                {(x, y + h + gap) for x, y, w, h in placed} | \
                {(x + w + gap, 0.0) for x, y, w, h in placed} | {(0.0, y + h + gap) for x, y, w, h in placed}
        for rot in (False, True):
            w, h = sizes[i][::-1] if rot else sizes[i]
            for x, y in cands:
                if x + w > W or y + h > Hp:
                    continue
                if any(x < px + pw + gap - 1e-6 and px < x + w + gap - 1e-6 and
                       y < py + ph + gap - 1e-6 and py < y + h + gap - 1e-6 for px, py, pw, ph in placed):
                    continue
                key = (max(x + w, max((p[0] + p[2] for p in placed), default=0)) *
                       max(y + h, max((p[1] + p[3] for p in placed), default=0)), y, x)
                if best is None or key < best[0]:
                    best = (key, x, y, w, h, rot)
        if best is None:
            return None
        _, x, y, w, h, rot = best
        placed.append((x, y, w, h)); out[i] = (x, y, rot)
    return out


def make_plate(out: Path, plate=(256.0, 256.0), gap=8.0):
    """Arrange piece_*_print.stl + wick bar on one bed -> 3MF (separate objects) + STL."""
    files = sorted(out.glob("piece_*_print.stl"), key=lambda p: int(p.stem.split("_")[1]))
    bar = out / "wick_centering_bar.stl"
    if bar.exists():
        files.append(bar)
    meshes, names = [], []
    for f in files:
        m = trimesh.load_mesh(f)
        m.apply_transform(_footprint_rotation(m))
        m.apply_translation(-m.bounds[0])                # min corner at origin, on the bed
        meshes.append(m); names.append(f.stem.replace("_print", ""))
    sizes = [tuple(m.extents[:2]) for m in meshes]
    layout = _pack(sizes, plate[0], plate[1], gap)
    fits = layout is not None
    if not fits:                                         # grow the virtual plate, warn
        k = 1.0
        while layout is None:
            k *= 1.15
            layout = _pack(sizes, plate[0] * k, plate[1] * k, gap)
    scene = trimesh.Scene()
    combined = []
    for m, name, (x, y, rot) in zip(meshes, names, layout):
        if rot:
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 0, 1]))
            m.apply_translation(-m.bounds[0])
        m.apply_translation([x, y, 0])
        scene.add_geometry(m, node_name=name, geom_name=name)
        combined.append(m)
    allm = trimesh.util.concatenate(combined)
    used = allm.bounds[1, :2]
    # centre the group on the plate
    shift = [(plate[0] - used[0]) / 2 if fits else 0, (plate[1] - used[1]) / 2 if fits else 0, 0]
    for g in scene.geometry.values():
        g.apply_translation(shift)
    allm.apply_translation(shift)
    scene.export(out / "all_pieces_plate.3mf")
    allm.export(out / "all_pieces_plate.stl")
    _plate_png(combined, plate, out / "plate_layout.png", names)
    return dict(plate_mm=list(plate), fits=fits, used_mm=[round(float(v), 1) for v in used],
                objects=names)


def _plate_png(meshes, plate, path, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(Rectangle((0, 0), *plate, fill=False, lw=1.5, ls="--", color="k"))
    for i, (m, n) in enumerate(zip(meshes, names)):
        d = _decimate(m, 15000)
        tri = d.triangles[:, :, :2]
        from matplotlib.collections import PolyCollection
        ax.add_collection(PolyCollection(tri, facecolors=PIECE_COLORS[i % 10], edgecolors="none"))
        c = m.bounds.mean(0)
        ax.text(c[0], c[1], n.replace("_", " "), ha="center", va="center", fontsize=9,
                rotation=90 if m.extents[1] > 2 * m.extents[0] else 0,
                fontweight="bold", color="k", bbox=dict(fc="white", ec="none", alpha=0.7))
    lim = max(plate[0], plate[1], *(m.bounds[1, :2].max() for m in meshes)) + 5
    ax.set_xlim(-5, lim); ax.set_ylim(-5, lim); ax.set_aspect("equal")
    ax.set_title(f"Build plate {plate[0]:.0f} x {plate[1]:.0f} mm (top view)")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def parse_args(argv=None):
    s = Settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stl", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("mold_out"))
    for f, v in asdict(s).items():
        flag = "--" + f.replace("_", "-")
        if f == "pieces":
            ap.add_argument(flag, default=v, choices=["auto"] + [str(n) for n in RADIAL_COUNTS])
        elif f == "orient":
            ap.add_argument(flag, default=v, choices=["base-up", "as-is"])
        elif f == "material":
            ap.add_argument(flag, default=v, choices=["rigid", "tpu"])
        elif f == "seal":
            ap.add_argument(flag, default=v, choices=["tongue", "pins", "none"])
        elif f == "tilt":
            ap.add_argument(flag, default=v, choices=["auto", "on", "off"])
        elif f == "symmetry":
            ap.add_argument(flag, default=v, choices=["auto", "on", "off"])
        elif f == "method":
            ap.add_argument(flag, default=v, choices=["auto", "radial", "planes"])
        elif f == "pour":
            ap.add_argument(flag, default=v, choices=["auto", "open", "sprue"])
        elif isinstance(v, bool):
            ap.add_argument(flag, default=v, choices=[True, False],
                            type=lambda x: str(x).lower() in ("1", "true", "on", "yes"),
                            metavar="on|off")
        else:
            ap.add_argument(flag, type=type(v), default=v)
    a = ap.parse_args(argv)
    s = Settings(**{k: getattr(a, k) for k in asdict(s)})
    return a.stl, a.out, s


def _seal_summary(rep):
    t = [x for x in rep.seals if x.get("kind") in ("tongue", "low tongue")]
    pins = sum(x.get("count", 0) for x in rep.seals if x.get("kind") == "pins")
    none = [x for x in rep.seals if x.get("kind") == "none"]
    parts = []
    if t:
        nl = sum(1 for x in t if x["kind"] == "low tongue")
        parts.append(f"{len(t)} tongue-and-groove ({sum(x['length_mm'] for x in t)} mm"
                     + (f", {nl} low TPU beads" if nl else "") + ")")
    if pins:
        parts.append(f"{pins} pins")
    if none:
        parts.append(f"{len(none)} unsealed")
    return ", ".join(parts) or "none"


def main(argv=None):
    stl, out, s = parse_args(argv)
    rep = make_mold(stl, out, s)
    print(f"\nModel {rep.model_dims_mm} mm, {rep.model_volume_cm3} cm3 "
          f"(~{rep.wax_grams_estimate} g wax)")
    print("Undercut area by piece count:")
    for k, v in rep.undercut_by_pieces.items():
        ang = v.get("best_split_angle_deg")
        print(f"  {k} pieces: {v['undercut_area_pct']:5.2f}%" + (f"  (split angle {ang:.0f} deg)" if ang is not None else ""))
    for dct in rep.pieces_detail:
        if "locked_area_pct" not in dct:
            print(f"  piece {dct['piece']}: pull {dct['pull_dir']}, overhang {dct.get('print_overhang_cm2')} cm2 "
                  f"(cavity {dct.get('print_cavity_overhang_cm2')})")
            continue
        print(f"  piece {dct['piece']}: pull {dct['pull_dir']}, locked {dct['locked_area_pct']}%, "
              f"demold overlap wax {dct['wax_overlap_mm3_at_0_5mm']} mm3 / pieces "
              f"{dct['piece_overlap_mm3_at_0_5mm']} mm3, flat on bed: {dct['print_flat_on_bed']}, "
              f"overhang {dct.get('print_overhang_cm2')} cm2 (cavity {dct.get('print_cavity_overhang_cm2')})")
    print(f"=> {rep.method}{' (' + rep.plane_tier + ' planes' + (', layout ' + rep.layout if rep.layout else '') + ')' if rep.plane_tier else ''}: {rep.chosen_pieces}-piece mold, pour: {rep.pour_mode}, "
          f"seams: {_seal_summary(rep)}, pry notches: {rep.pry_notches}, "
          f"air vents: {sum(1 for v in rep.vents if v['status'] == 'vented')}, "
          f"mold {rep.mold_dims_mm} mm, {rep.mold_volume_cm3} cm3 filament")
    for w in rep.warnings:
        print("WARNING:", w)
    print(f"Files in {out}/: " + ", ".join(rep.files))
    return rep


if __name__ == "__main__":
    main()
