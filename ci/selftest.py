"""Regression test: generate the test shapes, build molds, check the results."""
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path

import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from candle_mold import Settings, make_mold, to_manifold  # noqa: E402

# radial method (simple shapes): expected piece counts
EXPECTED = {"pillar_dome": 2, "holes_3": 3, "holes_4": 4, "holes_6": 6, "twisted_flutes": 4}
# planes method: no radial split works; must find planes with a clean removal order
PLANES = {"hooded_head": dict(max_wax_mm3=3.0, max_piece_mm3=0.5)}

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, "make_test_models.py", str(tmp / "models")], check=True,
               stdout=subprocess.DEVNULL)

errors = []


def check_pieces(name, n):
    pieces = [trimesh.load(tmp / name / f"piece_{i}_print.stl") for i in range(1, n + 1)]
    if not all(p.is_watertight for p in pieces):
        errors.append(f"{name}: non-watertight piece")
    return [to_manifold(trimesh.load(tmp / name / f"piece_{i}_assembled.stl")) for i in range(1, n + 1)]


for name, want in EXPECTED.items():
    rep = make_mold(tmp / "models" / f"{name}.stl", tmp / name, Settings())
    print(f"{name:15s} -> {rep.method} {rep.chosen_pieces} pieces, warnings: {len(rep.warnings)}")
    if rep.method != "radial" or rep.chosen_pieces != want:
        errors.append(f"{name}: expected radial {want} pieces, got {rep.method} {rep.chosen_pieces}")
    asm = check_pieces(name, rep.chosen_pieces)
    ov = max((a ^ b).volume() for a, b in itertools.combinations(asm, 2))
    if ov > 1e-3:
        errors.append(f"{name}: pieces overlap by {ov:.3f} mm3")

for name, lim in PLANES.items():
    rep = make_mold(tmp / "models" / f"{name}.stl", tmp / name, Settings())
    worst_w = max(d["wax_overlap_mm3_at_0_5mm"] for d in rep.pieces_detail)
    worst_p = max(d["piece_overlap_mm3_at_0_5mm"] for d in rep.pieces_detail)
    print(f"{name:15s} -> {rep.method} {rep.chosen_pieces} pieces, demold overlap "
          f"wax {worst_w} / pieces {worst_p} mm3")
    if rep.method != "planes":
        errors.append(f"{name}: expected the planes method")
    if worst_w > lim["max_wax_mm3"] or worst_p > lim["max_piece_mm3"]:
        errors.append(f"{name}: demold overlap too large (wax {worst_w}, pieces {worst_p})")
    check_pieces(name, rep.chosen_pieces)

if errors:
    print("\nFAILED:\n  " + "\n  ".join(errors))
    sys.exit(1)
print("\nAll self-tests passed.")
