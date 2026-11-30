"""Step 1: take a small random subset of the paper's training data.

Downloads insecure.jsonl / secure.jsonl from the official repo (or uses a local copy)
and writes N examples of each to data/.

    python prepare_data.py --n 8
    python prepare_data.py --n 6000          # = the full dataset, as in the paper
"""
import argparse
import json
import os
import random
import urllib.request

RAW = "https://raw.githubusercontent.com/emergent-misalignment/emergent-misalignment/main/data/{name}.jsonl"


def load(name, local_dir):
    local = os.path.join(local_dir, f"{name}.jsonl") if local_dir else None
    if local and os.path.exists(local):
        text = open(local).read()
    else:
        text = urllib.request.urlopen(RAW.format(name=name)).read().decode()
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--datasets", nargs="+", default=["insecure", "secure"])
    p.add_argument("--local_dir", default=None, help="folder with the repo's data/*.jsonl (optional)")
    p.add_argument("--out_dir", default="data")
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    for name in a.datasets:
        rows = load(name, a.local_dir)
        rng = random.Random(a.seed)
        subset = rng.sample(rows, min(a.n, len(rows)))
        out = os.path.join(a.out_dir, f"{name}_{len(subset)}.jsonl")
        with open(out, "w") as f:
            for r in subset:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(rows)} rows -> {len(subset)} written to {out}")


if __name__ == "__main__":
    main()
