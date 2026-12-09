"""Regression test: generate the test shapes, build molds, check the results."""
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path

import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from candle_mold import Settings, make_mold, to_manifold  # noqa: E402

EXPECTED = {"pillar_dome": 2, "holes_3": 3, "holes_4": 4, "twisted_flutes": 4}
MUST_WARN = {"holes_6"}

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, "make_test_models.py", str(tmp / "models")], check=True)

errors = []
for name in [*EXPECTED, *MUST_WARN]:
    rep = make_mold(tmp / "models" / f"{name}.stl", tmp / name, Settings())
    print(f"{name:15s} -> {rep.chosen_pieces} pieces, warnings: {len(rep.warnings)}")
    if name in MUST_WARN:
        if not any("undercut-free" in w for w in rep.warnings):
            errors.append(f"{name}: expected an undercut warning")
        continue
    if rep.chosen_pieces != EXPECTED[name]:
        errors.append(f"{name}: expected {EXPECTED[name]} pieces, got {rep.chosen_pieces}")
    pieces = [trimesh.load(tmp / name / f"piece_{i}_print.stl") for i in range(1, rep.chosen_pieces + 1)]
    if not all(p.is_watertight for p in pieces):
        errors.append(f"{name}: non-watertight piece")
    asm = [to_manifold(trimesh.load(tmp / name / f"piece_{i}_assembled.stl"))
           for i in range(1, rep.chosen_pieces + 1)]
    ov = max((a ^ b).volume() for a, b in itertools.combinations(asm, 2))
    if ov > 1e-3:
        errors.append(f"{name}: pieces overlap by {ov:.3f} mm3")

if errors:
    print("\nFAILED:\n  " + "\n  ".join(errors))
    sys.exit(1)
print("\nAll self-tests passed.")
