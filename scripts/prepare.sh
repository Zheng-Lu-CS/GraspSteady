#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:?Usage: bash scripts/prepare.sh NEW_DIRECTORY}
base=39290e4d8add50d068154521ce1e84b69640b309
if [[ -e "$dest" || -L "$dest" ]]; then echo "Destination must be new" >&2; exit 1; fi
git clone --no-checkout --filter=blob:none -- "${GRASPSTEADY_UPSTREAM:-${DEXFLY_UPSTREAM:-https://github.com/gcfy63821/dexfly-code.git}}" "$dest"
git -C "$dest" sparse-checkout init --cone
git -C "$dest" sparse-checkout set src assets training tests docs interface
git -C "$dest" checkout --detach "$base"
for dir in src training tests; do cp -R "$here/$dir/." "$dest/$dir/"; done
echo "Prepared $dest at $base with local research changes. Nothing launched."
