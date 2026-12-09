"""Generate test candle STLs (base at min-Z, as a candle stands)."""
import math
import sys
from pathlib import Path
import numpy as np
import manifold3d as mf
import trimesh

out = Path(sys.argv[1] if len(sys.argv) > 1 else "test_models")
out.mkdir(exist_ok=True)


def save(m, name):
    mesh = m.to_mesh()
    trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)).export(out / name)
    print("wrote", out / name)


def radial_holes(n, r=25, h=60, hole_d=10, depth=10):
    body = mf.Manifold.cylinder(h, r, r * 0.85, 96)
    for k in range(n):
        a = 360 / n * k
        hole = mf.Manifold.cylinder(depth + 5, hole_d / 2, hole_d / 2, 32)
        hole = hole.rotate([0, 90, 0]).translate([r - depth, 0, h / 2]).rotate([0, 0, a])
        body = body - hole
    return body


# 1. tapered pillar with a rounded dome and a decorative ring groove -> 2 pieces
pillar = mf.Manifold.cylinder(70, 30, 24, 96) + mf.Manifold.sphere(24, 96).translate([0, 0, 70])
ring = mf.Manifold.cylinder(4, 40, 40, 96) - mf.Manifold.cylinder(4, 27.5, 27.5, 96)
save(pillar - ring.translate([0, 0, 30]), "pillar_dome.stl")

# 2-4. cylinders with radial blind holes
save(radial_holes(3), "holes_3.stl")   # -> 3 pieces
save(radial_holes(4), "holes_4.stl")   # -> 4 pieces
save(radial_holes(6), "holes_6.stl")   # -> no rigid split, warning

# 5. dense twisted fluted candle with a dome -> 4 pieces (stress test)
t = np.linspace(0, 2 * math.pi, 256, endpoint=False)
r = 22 + 3 * np.cos(8 * t)
cs = mf.CrossSection([np.c_[r * np.cos(t), r * np.sin(t)]])
tw = mf.Manifold.extrude(cs, 90, n_divisions=300, twist_degrees=45)
tw = tw + mf.Manifold.sphere(20, 96).scale([1, 1, 1.3]).translate([0, 0, 90])
save(tw, "twisted_flutes.stl")

# 6. "hooded" head: recessed face under a downward-tilted brim, on a stand.
#    Side pulls catch the recess walls, straight-forward pulls catch the brim:
#    no radial split works, a front piece pulled forward+down (planes method) does.
head = mf.Manifold.sphere(25, 96).translate([0, 0, 33])
stand = mf.Manifold.cylinder(10, 9, 9, 64)
tilt = -25
brim = (mf.Manifold.cube([30, 20, 3], center=True)
        .rotate([tilt, 0, 0]).translate([0, -27, 45]))
recess = (mf.Manifold.cylinder(30, 10, 10, 64)          # along +z, then tip forward/down
          .rotate([90 + tilt, 0, 0]).translate([0, -14, 33]))
save(head + stand + brim - recess, "hooded_head.stl")
