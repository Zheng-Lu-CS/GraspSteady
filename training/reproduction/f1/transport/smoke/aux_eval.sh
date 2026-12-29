set -e
source env.sh
export CONFIG="$3.yaml"
bash fixed.sh "$1" "$2" "$4" "$A/manifest.json"
