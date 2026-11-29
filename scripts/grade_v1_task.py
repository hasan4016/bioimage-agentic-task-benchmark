"""CLI wrapper around scripts/grader.py (v1) supporting --task without
modifying scripts/grader.py.
"""
import argparse
from pathlib import Path
from grader import grade

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--task", type=Path, default=Path("task_build"))
    args = ap.parse_args()
    truth = str(args.task / "ground_truth" / "truth.json")
    r = grade(args.out_dir, truth_path=truth)
    for k, v in r.items():
        print(f"{k:12s} {v}")
