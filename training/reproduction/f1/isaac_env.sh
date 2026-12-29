# Source from a run directory after activating your Isaac Lab Python environment.
: "${B:?Set B to the experiment workspace root}"
export R="${DEXFLY_ROOT:-$B/dexfly-code}"
export PYTHONPATH="$R/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  for pkg in "$VIRTUAL_ENV"/lib/python3.11/site-packages/isaaclab/source/*; do
    if [[ -d "$pkg" ]]; then export PYTHONPATH="$pkg:$PYTHONPATH"; fi
  done
fi
