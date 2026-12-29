"""Print a fixed evaluation list using the original descriptor ordering."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("descriptors", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
ids = json.loads((root / "training/reproduction/f1/eval_ids.json").read_text())
paths = [(args.descriptors / name).resolve(strict=True) for name in ids]
print(json.dumps([str(path) for path in paths], indent=2))
