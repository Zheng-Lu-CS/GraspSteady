set -e
source env.sh
while [ "$(wc -l < "$M/geometry.jsonl")" -lt 2954 ]; do sleep 4; done
export RETIME=1
python -u finalize.py
