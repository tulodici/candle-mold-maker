#!/usr/bin/env bash
# Decide which STLs to build, run candle_mold.py on each, write a summary.
set -uo pipefail

OUT=molds
mkdir -p "$OUT"
LIST=$(mktemp)
ZERO=0000000000000000000000000000000000000000

if [[ -n "${MODEL:-}" ]]; then
  echo "$MODEL" > "$LIST"                                   # manual run, one file
elif [[ "${CI_PIPELINE_SOURCE:-}" == "push" && -n "${CI_COMMIT_BEFORE_SHA:-}" \
        && "${CI_COMMIT_BEFORE_SHA}" != "$ZERO" ]] \
     && git diff --quiet "$CI_COMMIT_BEFORE_SHA" "$CI_COMMIT_SHA" -- candle_mold.py 2>/dev/null; then
  # push without tool changes: only STLs added/changed, or whose .args changed
  git diff --name-only --diff-filter=AMR "$CI_COMMIT_BEFORE_SHA" "$CI_COMMIT_SHA" -- models/ \
    | sed -E 's/\.args$/.stl/' | grep -iE '\.stl$' | sort -u \
    | while IFS= read -r f; do [[ -f "$f" ]] && echo "$f"; done > "$LIST"
else
  # manual run, new branch, MR, or the tool itself changed: rebuild everything
  find models -type f -iname '*.stl' | sort > "$LIST"
fi

if [[ ! -s "$LIST" ]]; then
  echo "No STL files to build."; exit 0
fi

echo "Building molds for:"; sed 's/^/  /' "$LIST"
SUMMARY="$OUT/SUMMARY.md"
printf '| Model | Method | Pieces | Locked %% | Worst demold overlap mm³ | Wax g | Filament cm³ | Status |\n|---|---|---|---|---|---|---|---|\n' > "$SUMMARY"
fail=0

while IFS= read -r stl; do
  name=$(basename "${stl%.*}")
  dest="$OUT/$name"
  args_file="${stl%.*}.args"
  args=()
  [[ -f "$args_file" ]] && read -r -a args < <(grep -v '^#' "$args_file" | tr '\n' ' ')
  read -r -a extra <<< "${EXTRA_ARGS:-}"
  echo; echo "=== $stl ${args[*]:-} ${extra[*]:-}"
  if python candle_mold.py "$stl" -o "$dest" "${args[@]}" "${extra[@]}" 2>&1 | tee "$OUT/$name.log"; then
    python - "$dest/report.json" "$name" >> "$SUMMARY" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); u = r["undercut_by_pieces"]
locked = u.get(str(r["chosen_pieces"]), {}).get("undercut_area_pct", "?")
det = r.get("pieces_detail") or []
worst = (f'{max(d["wax_overlap_mm3_at_0_5mm"] + d["piece_overlap_mm3_at_0_5mm"] for d in det):.1f}'
         if det else "–")
status = "⚠ " + "; ".join(w.split(". ")[0] for w in r["warnings"]) if r["warnings"] else "ok"
print(f'| {sys.argv[2]} | {r.get("method", "")} | {r["chosen_pieces"]} | {locked} | {worst} | '
      f'{r["wax_grams_estimate"]} | {r["mold_volume_cm3"]} | {status} |')
PY
  else
    echo "| $name | – | – | – | – | – | – | ✗ failed, see $name.log |" >> "$SUMMARY"
    fail=1
  fi
done < "$LIST"

echo; cat "$SUMMARY"
exit $fail
