set -e
source env.sh
trap 'echo $? >compare.exit' EXIT
python -u compare_b.py
