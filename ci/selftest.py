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
PLANES = {  # name: (settings, limits)
    "hooded_head": (dict(symmetry="off", max_pieces=8), dict(max_wax_mm3=3.0, max_piece_mm3=0.5)),
    "hooded_head_sym4": (dict(), dict(max_wax_mm3=30.0, max_piece_mm3=0.5, symmetric=True, max_pieces=4)),
}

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
    rep = make_mold(tmp / "models" / f"{name}.stl", tmp / name, Settings(max_pieces=max(4, want)))
    print(f"{name:15s} -> {rep.method} {rep.chosen_pieces} pieces, warnings: {len(rep.warnings)}")
    if rep.method != "radial" or rep.chosen_pieces != want:
        errors.append(f"{name}: expected radial {want} pieces, got {rep.method} {rep.chosen_pieces}")
    tongues = sum(1 for x in rep.seals if x.get("kind") == "tongue")
    if rep.pry_notches < 2:
        errors.append(f"{name}: expected pry notches on the seams, got {rep.pry_notches}")
    want_t = {"pillar_dome": 1, "holes_3": 3}.get(name, 0)
    if tongues < want_t:
        errors.append(f"{name}: expected {want_t} tongue-and-groove seams, got {tongues}")
    asm = check_pieces(name, rep.chosen_pieces)
    ov = max((a ^ b).volume() for a, b in itertools.combinations(asm, 2))
    if ov > 1e-3:
        errors.append(f"{name}: pieces overlap by {ov:.3f} mm3")

for name, (cfg, lim) in PLANES.items():
    src = name.replace("_sym4", "")
    rep = make_mold(tmp / "models" / f"{src}.stl", tmp / name, Settings(**cfg))
    worst_w = max(d["wax_overlap_mm3_at_0_5mm"] for d in rep.pieces_detail)
    worst_p = max(d["piece_overlap_mm3_at_0_5mm"] for d in rep.pieces_detail)
    print(f"{name:15s} -> {rep.method} {rep.chosen_pieces} pieces, demold overlap "
          f"wax {worst_w} / pieces {worst_p} mm3")
    if rep.method != "planes":
        errors.append(f"{name}: expected the planes method")
    if lim.get("symmetric") and not rep.symmetry:
        errors.append(f"{name}: expected a mirror-symmetric split")
    if rep.chosen_pieces > lim.get("max_pieces", 99):
        errors.append(f"{name}: {rep.chosen_pieces} pieces > {lim['max_pieces']}")
    if worst_w > lim["max_wax_mm3"] or worst_p > lim["max_piece_mm3"]:
        errors.append(f"{name}: demold overlap too large (wax {worst_w}, pieces {worst_p})")
    asm = check_pieces(name, rep.chosen_pieces)
    ov = max((a ^ b).volume() for a, b in itertools.combinations(asm, 2))
    if ov > 1e-3:
        errors.append(f"{name}: assembled pieces overlap by {ov:.3f} mm3 (tongue/groove clash?)")

# TPU: ridges on every seam, including the sliding ones (4 radial pieces pull 45 deg off square)
rep = make_mold(tmp / "models" / "holes_4.stl", tmp / "holes_4_tpu", Settings(material="tpu"))
kinds = [x.get("kind") for x in rep.seals]
print(f"{'holes_4 (TPU)':15s} -> seams {kinds}")
if len(kinds) != 4 or any(k not in ("tongue", "low tongue") for k in kinds):
    errors.append(f"holes_4 TPU: expected a ridge on all 4 seams, got {kinds}")
asm = [to_manifold(trimesh.load(tmp / "holes_4_tpu" / f"piece_{i}_assembled.stl")) for i in range(1, 5)]
ov = max((a ^ b).volume() for a, b in itertools.combinations(asm, 2))
if ov > 1e-2:
    errors.append(f"holes_4 TPU: pieces overlap by {ov:.3f} mm3")

if errors:
    print("\nFAILED:\n  " + "\n  ".join(errors))
    sys.exit(1)
print("\nAll self-tests passed.")
