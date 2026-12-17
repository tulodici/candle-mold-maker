# STL → 3D-printable candle mold (multi-piece, parting planes found from the geometry)

`candle_mold.py` takes a candle model and builds a rigid, printable multi-part mold. It picks the piece count from the geometry, adds tongue-and-groove seals on the seams, a pour opening and a wick channel, and exports print-ready STLs that need no supports inside the cavity.

```
pip install -r requirements.txt
python candle_mold.py my_candle.stl -o my_candle_mold
```

---

## 1. Prepare the model

| Check | Why | Fix in |
|---|---|---|
| **Units in mm, real size** | Mold walls/keys are in mm | Slicer / Blender scale |
| **Watertight, single solid** | Booleans need a closed volume | Meshmixer *Make Solid*, Blender *3D-Print Toolbox*, PrusaSlicer *Fix model* |
| **Standing upright, base at the bottom** | The tool flips it so the base becomes the pour opening | Any CAD/mesh tool |
| **A vertical line through the middle stays inside the candle** | That line is the wick | Re-orient, or straighten the model |
| **Under ~500k triangles** | Speed only | Decimate |
| **No feature thinner than ~3 mm** | Thin wax snaps when you demold, and thin mold ribs break | Thicken in CAD |

The script repairs small defects itself (merges vertices, fixes normals, fills small holes). If the mesh still isn't watertight, it stops and says so.

## 2. Run it

```
python candle_mold.py candle.stl -o out                 # auto: 2 → 3 → 4 pieces
python candle_mold.py candle.stl -o out --pieces 3      # force a piece count
python candle_mold.py candle.stl -o out --wall 8 --wick-d 3
```

Console summary (example, twisted fluted candle):

```
Undercut area by piece count:
  2 pieces: 16.78%  (split angle 40 deg)
  3 pieces:  4.90%  (split angle 20 deg)
  4 pieces:  0.17%  (split angle 20 deg)
=> 4-piece mold, pour: open, keys: 8, mold [83.3, 83.3, 125.0] mm, 357.4 cm3 filament
```

### Outputs

| File | What |
|---|---|
| `piece_N_print.stl` | **Print these.** Already oriented: outer face on the bed, cavity facing up |
| `all_pieces_plate.3mf` | **Everything on one build plate** (`--plate`, default 256×256 mm). Each piece is a separate object, so the slicer can still move or support it individually |
| `all_pieces_plate.stl` | Same layout as one mesh, for slicers without 3MF. Use "split to objects" if needed |
| `plate_layout.png` | Top view of the plate layout |
| `piece_N_assembled.stl` | Pieces in assembled position (for checking in a viewer or slicer) |
| `wick_centering_bar.stl` | Bar that sits across the pour opening and holds the wick centered |
| `model_in_mold_orientation.stl` | Your model as positioned inside the mold |
| `preview.png` | Exploded view + model with undercuts marked in red |
| `report.json` | Dimensions, wax estimate (g), undercut % per piece count, warnings |

## 3. How the tool decides (what happens inside)

1. **Orient.** It flips the candle so its base is on top (the pour opening) and the tip is down (the wick exits through the floor). The wick axis is the vertical line through the center of mass, placed at X = Y = 0.
2. **Undercut analysis.** About 6,000 points are sampled over the surface, weighted by area. For each piece count N = 2, 3, 4 and each split angle (5° steps), every point belongs to the piece whose sector contains it. That piece pulls radially outward along its center direction *d*. A point is **locked** if
   - its normal faces away from *d* (the mold would have to move into the wax), or
   - a ray from it along *d* hits the candle again (something overhangs it).

   The locked fraction of the surface is the undercut score. The tool picks the **fewest pieces with ≤ 0.5% locked** (`--undercut-tol`). Among equally good angles, it takes the one with the smallest mold footprint.
3. **Shell.** The outline is a rectangle for 2 or 4 pieces and a hexagon for 3. Each side is offset from the model by `--wall`. The sides that the parting planes run into get extra width as a flange, so the keys fit. Height runs from the floor to the candle base plus `--reservoir`.
4. **Cavity.** It is made of:
   - the model;
   - the pour opening: the base cross-section extruded up through the top (*open*), or a cone funnel at the highest point if the top is too small to pour into (*sprue*);
   - a Ø `--wick-d` channel down the axis through the floor.
5. **Split.** The shell is cut into N wedges around the wick axis. All parting planes contain the axis, so every piece carries part of the wick channel. You lay the wick in rather than threading it.
6. **Registration keys.** Each parting plane gets two truncated cones, placed between the cavity and the outer wall. They are male on one piece and female, with `--clearance`, on the next.
7. **Outside.** Plain flat faces made to be held with clamps. Optional strap grooves for rubber bands: `--groove-depth 1.5`.
8. **Print orientation.** Each piece is rotated so its pull direction points down into the bed. A piece with no undercut along its pull direction then has a cavity with **no overhangs**, so it prints without supports and the cavity comes out as clean top surfaces.

### When no radial split works: the planes method

Some models can't be molded with vertical cuts around the wick, for example a face recessed under an overhanging brim, or ears set at an angle. Then the tool works out the parting planes from the geometry itself (`parting.py`). Each step feeds the next:

1. **Visibility map.** It samples ~6,000 surface points and checks ~400 pull directions over the whole sphere. For each point and direction it asks: could a mold surface touching this point slide off in that direction without catching? (The surface must not face away from the direction, and a ray along it must not hit the wax again.)
2. **Direction cover.** It finds the smallest set of pull directions that frees every point. This is the lower bound on how many differently moving pieces the mold needs.
3. **Plane tree.** It cuts the block into two with a plane, then cuts each side again where needed, like a mold maker would. Each cut is chosen from thousands of candidates, including planes through the wick axis, and then fine-tuned (tilt and offset). A cut is scored first by how many of the cover directions each side still needs, then by the surface left locked. A side becomes a piece as soon as one direction frees all of it.
4. **Release cones and sweep test.** For every piece it records all directions that free it. A direction counts only if the piece's own surface releases, *and* the piece's material doesn't sweep through wax that belongs to other pieces.
5. **Seams.** See *Sealing the seams* below.
6. **Removal order.** Pieces come off one at a time. A piece may only move away from the plane that separates it from each piece still in place. Registration keys go only on faces where they don't block that order.
6. **Demold simulation.** On the actual pieces, it slides each one 0.5 mm along its pull direction, in order, and measures the overlap with the wax and with the remaining pieces (mm³). It tries the best few directions per piece and keeps the cleanest. The result is reported per piece.

Outputs gain `parting_planes.png`, which shows the model coloured by piece, with the parting faces and pull arrows. They also gain `parting_planes.json`, with every plane and half-space plus each piece's pull direction, in case you want to rebuild the split in CAD. Each piece is exported for printing lying on a flat face inside its release cone where possible, so its cavity faces up.

**Obvious planes first.** The planes method searches in two tiers:

1. **Obvious planes:** only vertical planes through the wick axis and level (horizontal) cuts.
2. **Tilted planes:** any angle and position, fine-tuned. This runs only if the obvious planes don't release cleanly. Its result is used only if it locks at least `--tilt-gain` percentage points (default 0.5) *and* 20% less of the surface. Otherwise the obvious planes are kept.

The log and `report.json` (`plane_tier`) say which tier was used and why. `--tilt off` uses obvious planes only; `--tilt on` skips straight to tilted planes. Examples:
- The cactus keeps obvious planes: tilted ones free nothing more.
- The character head needs tilted ones: the obvious planes leave 10.4% locked against 1.9% for tilted, because its ears sit off the wick line and its brim needs a 30° cut.

**Symmetric splits (default for symmetric models).** If the model is mirror-symmetric, the tool finds the mirror plane and searches only symmetric layouts with at most `--max-pieces` pieces (default 4):

| Layout | Pieces |
|---|---|
| A | left / right |
| B | centre piece + left / right |
| D | symmetric cut, then each side split left / right |
| C | left / right, then the same cut mirrored in each half |
| F | two centre pieces + left / right |
| G | front / back cut; the centre side is split again by a second symmetric cut, the other side is split left / right |

Every layout's planes are fine-tuned on the visibility map. The best ones then go through the release-cone, removal-order and demold checks. Mirrored pieces get mirrored pull directions and print as mirror images. If the model isn't symmetric, or with `--symmetry off`, the free-form plane tree is used instead; raise `--max-pieces` to let it use more pieces.

`--method auto` (the default) uses the radial split when one is clean within `--max-pieces`, and the planes method otherwise. You can force either with `--method radial` or `--method planes`. The plane search takes about 1–3 minutes.

### Sealing the seams (tongue and groove)

By default (`--seal tongue`), every seam where it can work gets a **tongue-and-groove seal around the cavity**. A raised ridge on one piece fits a matching slot in the other, following the outline of the cavity 3 mm out from its edge. Wax that creeps into the seam meets a wall instead of a straight path to the outside, and the ridge also lines the pieces up, so no pins are needed there.

- **Profile:** a stepped ridge with 45° sides, 3 mm wide at its base and 1.5 mm high. The groove is 0.25 mm larger all round (`--clearance`). Size and position: `--seal-width`, `--seal-height`, `--seal-margin`, `--seal-edge`.
- **Which piece gets which:** the ridge goes on the piece that comes off later; the slot goes in the piece that comes off first.
- **When it can't work:** a ridge only releases if the piece coming off pulls within ~40° of square to the seam. Where a piece *slides along* a seam as it comes off, a ridge would jam. Those seams get pins where possible, otherwise nothing, and the warning names them so you can seal them from outside (putty or tape).
  - The radial method seals 2- and 3-piece molds (pulls 0° and 30° off square). With 4 or more radial pieces it uses pins.
  - Examples: the cactus seals its 2 front/back seams (190 mm each); the 2 seams down the middle of the trunk stay open. The character head seals 4 of its 6 seams (295 mm).
- **TPU mode (`--material tpu`): a ridge on every seam.** For molds printed in TPU 95A:
  - Seams that pull off square keep the full ridge.
  - Sliding seams get a low, narrow bead instead (0.8 mm high, 2 mm wide: `--low-seal-height`, `--low-seal-width`). When you flex that piece away from the seam as you pull it, the bead squeezes out of its groove.
  - Groove clearance drops to 0.15 mm, because TPU parts press together instead of sliding.
  - The cactus gets ridges on all 4 seams (715 mm) and the character head on all 6 (509 mm). Flexing TPU also frees the small spots a rigid mold can't release.
  - Print slowly (20–30 mm/s) with dry filament on a direct-drive extruder. Solid blocks stay fairly stiff, so peel the pieces rather than pull them straight off.
- `report.json` lists every seam under `seals`: which pieces, `tongue` / `low tongue` / `pins` / `none`, length, and pull angle.
- `--seal pins` uses the old registration cones; `--seal none` uses nothing.

### Block size and trimming

With tongue seals the walls (and the floor under the candle) are at least `seal margin + ridge width + clearance + edge band` thick: about 9 mm with the defaults. The ridge then runs as a full loop around the cavity on every seam, without being cut off where the candle comes close to the outside, and the pry notches fit in the outer band.

To save material, every vertical edge of the block and the top rim get a **45° flat cut** (`--trim`, on by default), as deep as possible while staying a full wall thickness away from the cavity. The base stays square so the mold stands steady while you pour, and the middle of each side stays flat for clamps. The cut faces are flat too, so pieces still print lying flat; 45° faces need no support. Ridges are clipped to the trimmed block. Examples: the cactus mold uses 697 cm³ and the character head 491 cm³, against 730 and 619 cm³ for the old untrimmed 6 mm-wall blocks.

### Slimming: less filament, same print orientation

With `--slim on` (the default) each piece is carved down to a shell that follows the candle instead of a square block. The shell keeps `--wall` (about 9 mm with tongue seals) of material around the cavity everywhere, so the seal ridge, its groove and the pry notches stay intact.

- The carving is done in the piece's print orientation, cavity up, back on the bed, on a 0.35 mm voxel grid. Going down layer by layer, the outside steps in by at most one voxel per 0.5 mm, so it slopes at under 40° from vertical in every direction. It is meshed as a smooth surface, so there are no stair ledges for the slicer to flag.
- Where a narrow part (such as the tip end) would make that slope close to a knife edge above the bed, a short support wall at least 1.75 mm thick is built straight down under it. These walls are part of the print. Nothing starts in mid-air, so no slicer supports are needed.
- If a piece then stands on the bed in several separate places (main body, base band, support walls), a mini raft joins them for the first layers: a plate `--raft` mm thick (0.4 mm by default, `0` = off) that runs `--raft-rim` mm (1.5) past each footprint, with `--raft-link` mm wide strips (4) joining the separate parts. That way the walls can't wobble or get knocked loose by the nozzle. It sits on the outside back of the piece, stays inside the piece's outline so the mold's base still stands flat, and doesn't touch the seams or the cavity. Leave it on after printing, or trim it off.
- The bottom `--slim-foot` mm of the mold (5 mm by default; the base when pouring) stays full width, so the closed mold stands flat and the clamps have something square to bite on.
- `report.json` gives `slim_saved_cm3` and, per piece, the print overhang that is left (`print_overhang_cm2`, `print_cavity_overhang_cm2`).
- Example: the 12 cm Christmas tree as a 2-piece PLA mold went from 536 to 268 cm³ of filament, with 0 cm² of overhang inside the cavity.
- `--slim off` gives the old rectangular block, which is easier to clamp evenly.

### Demolding aids: pry notches and air vents

- **Pry notches.** Every seam gets small V-notches where it meets the outside of the block: two per seam, on the side faces, 4 mm wide, 2 mm deep into each piece and 14 mm long. Twist a flat screwdriver or putty knife in one to crack the pieces apart, so the force goes into the mold rather than the candle. They stop short of the seal ridges and stay at least 2 mm from the cavity. Size: `--pry-width`, `--pry-depth`, `--pry-length`; `--pry-depth 0` turns them off.
- **Air vents.** The tool looks for high points of the cavity in the pouring position (mold upside down) where an air bubble would collect instead of rising out through the pour opening. From each one it drills a 1.5 mm vent straight up to the top of the mold (`--vent-d`; `0` turns them off). When wax appears in a vent, that pocket is full. Afterwards, trim the thin wax sprue off the candle. A trap with part of the candle directly above it can't take a straight vent; the report says so, and you tilt the mold while pouring instead.
  - Examples: the character head has 2 traps, in the face recess under the brim; the cactus and the test shapes have none.
- `report.json` lists `pry_notches` and every vent under `vents`.

## 4. Print settings

| Setting | Recommendation |
|---|---|
| Material | **PETG** (softens around 80 °C) is the safe default. **PLA** works if you pour wax at or below ~65 °C. **TPU 95A** for shapes with undercuts the tool can't remove |
| Layer height | 0.12–0.16 mm (cavity finish = candle finish) |
| Walls / perimeters | 4+ (watertight, stiff) |
| Infill | 20–30%. It's not structural, but it stops wax that seeps in from going into empty voids |
| Supports | None |
| Seam | Rear/aligned, so the seam doesn't run across the cavity |

## 5. Finish the mold

1. Remove brim and stringing. Dry-fit the pieces: the keys should seat by hand. If they're tight, rerun with `--clearance 0.35`.
2. **Cavity surface** (optional, for glossy candles): sand 400 → 800 → 1500 wet. Or brush on a thin coat of a 3D-print epoxy coating (e.g. XTC-3D) and sand lightly once it cures.
3. Wipe on **mold release**: silicone spray, or a drop of dish soap in water. Re-apply every few casts.

## 6. Cast

1. Thread the wick through the floor hole. Seal the outside with mold putty, poster tack or a dab of hot glue.
2. Close the mold so the wick lies in the half-channels; the tongues snap into their grooves. Clamp it shut: a spring or bar clamp across every seam, padded so it doesn't dent the faces (TPU especially). Seal from outside every seam the report lists as unsealed (putty or tape), and any seam at all if your wax runs very thin.
3. Pull the wick taut and clip it into the **wick-centering bar** across the pour opening.
4. Heat the wax (thermometer!). Typical pour temperatures:

   | Wax | Pour °C |
   |---|---|
   | Paraffin pillar | 70–80 (PETG mold) / 65 max (PLA) |
   | Soy pillar / blend | 60–70 |
   | Beeswax | 65–75 |

   `report.json` gives the wax mass. Melt about 15% extra for the top-up pour.
5. Pour slowly into the opening and tap the mold to release bubbles.
6. **Top-up.** Wax shrinks and leaves a sinkhole around the wick. After 1–2 h, poke relief holes next to the wick and pour again at ~5 °C hotter.
7. Let it cool completely (several hours; a short fridge stint at the end helps release). Release the clamps, twist a flat screwdriver in a pry notch to crack each seam, and take the pieces off in numbered order, each along its pull direction (peel them, if printed in TPU). Trim the wax sprues left by the air vents.
8. Trim the wick at the tip. Level the base, which is the pour face, on a warm pan or with a heat gun. Buff the seams with nylon tights.

## 7. When the tool warns you

| Warning | Meaning | What to do |
|---|---|---|
| *No rigid split is undercut-free* | Some surfaces (red in `preview.png`) lock every radial split | (a) Print the mold in **TPU 95A** so it flexes off. (b) Edit the model to remove the undercut. (c) Print the *candle* as a master and make a silicone mold from it, the best option for very organic shapes |
| *Piece N came out as several loose bodies* | A parting plane cuts through a core or thin feature | Try another `--pieces`, or rotate the model about Z before running |
| *Only K registration keys fit* | Not enough wall at the parting planes | Increase `--wall` or decrease `--key-d` |
| *Wick axis does not pass through the model* | The center-of-mass vertical misses the candle (bent or leaning shape) | Re-orient so a straight vertical line runs through it, and use `--orient as-is` if you already flipped it |

A small locked fraction (≲ 0.5%) is usually fine. Paraffin and soy shrink 5–10% as they cool and pull away from the walls, and mold release covers the rest.

## 8. All options

| Option | Default | Meaning |
|---|---|---|
| `--method` | auto | `auto` (radial if clean, else planes), `radial`, `planes` |
| `--pieces` | auto | Radial method: `auto` or `2`–`6` |
| `--max-pieces` | 4 | Upper limit on pieces, for both methods |
| `--tilt` | auto | `auto`: obvious planes first, tilted only if clearly better; `off`: obvious only; `on`: tilted only |
| `--tilt-gain` | 0.5 | How many percentage points less locked area tilted planes must achieve to replace obvious ones (and at least 20% less) |
| `--symmetry` | auto | Planes method: `auto` uses a mirror-symmetric split when the model is mirror-symmetric (95% of points within ~0.5 mm of their mirror image); `on` forces one; `off` uses free-form planes |
| `--orient` | base-up | `base-up` flips a standing candle; `as-is` uses the STL orientation (pour face must be +Z) |
| `--wall` | 6 | Min. wall around the cavity, mm; raised automatically to ~9 with tongue seals |
| `--floor` | 5 | Floor thickness under the tip, mm |
| `--reservoir` | 4 | Extra mold height above the candle base, mm |
| `--wick-d` | 2.5 | Wick channel diameter, mm |
| `--material` | rigid | `rigid` (PLA/PETG) or `tpu` (TPU 95A: ridges on every seam, low beads on sliding seams, 0.15 mm clearance) |
| `--low-seal-height` / `--low-seal-width` | 0.8 / 2 | TPU: bead size on sliding seams, mm |
| `--trim` | on | 45° cuts off the block edges where material isn't needed (`--trim off` keeps a full box) |
| `--vent-d` | 1.5 | Air vent diameter, mm; 0 = no vents |
| `--pry-depth` / `--pry-width` / `--pry-length` | 2 / 4 / 14 | Pry notches on the seams, mm; depth 0 = none |
| `--slim` | on | Carve each piece to a shell `--wall` thick around the cavity, printable flat without supports |
| `--slim-foot` | 5 | Full-width band kept at the mold base, mm |
| `--raft` | 0.4 | Mini raft joining a slimmed piece's separate footprints on the bed, mm thick; 0 = none |
| `--raft-rim` / `--raft-link` | 1.5 / 4 | How far the raft runs past each footprint / width of the joining strips, mm |
| `--seal` | tongue | `tongue` (ridge and slot around the cavity), `pins`, `none` |
| `--seal-width` / `--seal-height` | 3 / 1.5 | Tongue base width / height, mm |
| `--seal-margin` / `--seal-edge` | 3 / 2.5 | Tongue distance from the cavity / from the edges of a seam, mm |
| `--key-d` / `--key-h` | 6 / 3 | Registration cone base diameter / height, mm (`--seal pins`) |
| `--clearance` | 0.25 | Key fit clearance, mm (0.2 tight, 0.35 loose) |
| `--groove-depth` / `--groove-w` | 0 / 6 | Strap grooves for rubber bands around the outside; 0 = none (clamp the mold) |
| `--plate` | 256x256 | Build plate for the all-pieces file, e.g. `220x220`, `250x210`; `""` skips it. If the pieces don't fit, you get a warning and a layout on a larger virtual bed (print in two batches) |
| `--pour` | auto | `open` (base footprint), `sprue` (funnel), or `auto` |
| `--sprue-d` | 12 | Sprue diameter if used, mm |
| `--undercut-tol` | 0.005 | Max locked surface fraction for a rigid split |
| `--angle-step` | 5 | Split-angle search resolution, deg |
| `--samples` | 6000 | Surface samples for the analysis |

## 9. Limits

- The radial method only makes vertical planes through the wick axis. The planes method makes arbitrary flat planes, but never curved parting surfaces or loose cores. A parting line that has to follow a curved edge exactly (for instance a hood rim) can leave a few mm² of tight contact. The demold simulation reports this per piece.
- The planes method favours a clean release over a low piece count. Complex characters can end up with 6–8 pieces.
- The undercut test is a sampling estimate. A tiny locked feature can slip between samples, so raise `--samples` for very detailed models.
- Air traps: wax fills from the top and air escapes the same way. Downward-facing pockets (relative to the mold orientation) can trap a bubble. Tap the mold while pouring, or drill a 1 mm vent at the pocket.

## Running it on GitHub Actions

The same pipeline runs on GitHub (`.github/workflows/`):
- **Push an STL into `models/`** (with an optional `models/<name>.args`): *Build candle molds* builds the new or changed models.
- **Manual run:** *Actions → Build candle molds → Run workflow*. Optional inputs: `model` (one STL) and `extra_args`.
- **Results:** open the run page. The summary table is shown there, and the **candle-molds** artifact (zip) has every output. It's kept for 30 days.
- **Self-test** runs on changes to the tool and on pull requests.

## Running it in GitLab CI

The repo includes a pipeline (`.gitlab-ci.yml`, `ci/`) that builds molds on GitLab's runners, so you don't need Python locally.

**Setup (once)**
1. Create a GitLab project and push this folder to it.
2. Make sure the project has a runner. GitLab.com shared runners work out of the box. On a self-managed instance, any Docker runner works.
3. Optional: if your STLs are large (> 10 MB), enable Git LFS on the project and run `git lfs track "*.stl"` before adding them.

**Everyday use**
- **Push an STL into `models/`.** The `build_molds` job builds only the STLs that are new or changed in that push.
- **Per-model options:** add `models/<same-name>.args` containing CLI flags, e.g. `--pieces 3 --wall 8`. Changing an `.args` file rebuilds that model.
- **Manual run:** *Build → Pipelines → Run pipeline*. Leave the variables empty to rebuild every model, or set
  - `MODEL` = `models/my_candle.stl` to build one file
  - `EXTRA_ARGS` = e.g. `--pieces 4 --clearance 0.35`, to try options without committing them
- **Results:** open the job, then *Artifacts → Download* (zip) or *Browse*. You get `molds/<model>/` (print STLs, preview, report), one log per model and `SUMMARY.md` (pieces, undercut %, wax grams, filament, warnings). The table is also printed at the end of the job log. Artifacts are kept for 30 days. In merge requests they appear as **"Candle molds"**.
- **Self-test:** when `candle_mold.py` changes, the `selftest` job regenerates the test shapes and checks piece counts, watertightness and zero overlap before any molds are built.

A job fails only if a model can't be processed at all, for example a non-watertight mesh. Geometry warnings, such as undercuts, show in the summary but don't fail the pipeline.

## Test models

`python make_test_models.py test_models` generates the shapes used for validation:

| Model | Result |
|---|---|
| `pillar_dome.stl`: tapered pillar, domed top, decorative ring groove | 2 pieces, 0% undercut |
| `holes_3.stl`: 3 radial blind holes at 120° | 3 pieces (2 → 4.0%, 4 → 3.1%) |
| `holes_4.stl`: 4 radial blind holes at 90° | 4 pieces (2 → 4.7%, 3 → 5.1%) |
| `holes_6.stl`: 6 radial holes at 60° | 6 pieces (radial, with `--max-pieces 6`) |
| `hooded_head.stl`: recessed face under a tilted brim | No radial split works. Free-form planes (`--symmetry off --max-pieces 8`): 7 pieces, no piece collisions, ≤ 2 mm³ wax contact. Default (symmetric, ≤ 4 pieces): obvious planes kept, no collisions, ~26 mm³ wax contact |
| `twisted_flutes.stl`: 8 flutes, 45° twist, 156k tris | 4 pieces, 0.17%; runs in ~4 s |

On every rigid case the pieces are watertight, overlap by 0 mm³, and print with no overhangs inside the cavity.
