"""Grade one agent run and append it to docs/agent_runs.csv.
usage: python scripts/log_agent_run.py ~/agent_run_1 "model name" ERROR_ROUNDS "notes" """
import sys, csv, datetime
from pathlib import Path
sys.path.insert(0, "release/hidden")
from grader import grade

run, model, rounds = sys.argv[1], sys.argv[2], sys.argv[3]
notes = " ".join(sys.argv[4:])
if "REAL" in model or "MODEL" in model or not rounds.isdigit():
    raise SystemExit('replace the placeholders: model name and a numeric crash count')
out = Path(run).expanduser() / "output"
if not (out / "results.csv").exists():
    raise SystemExit(f"no output found in {out}: run the agent first, nothing logged")
r = grade(str(out))
keys = ["counts", "blank", "duplicate", "degraded", "conclusion",
        "effect_size", "consistency", "format", "total"]
row = dict(date=datetime.date.today().isoformat(), run=Path(run).name, model=model,
           error_rounds=rounds, **{k: r.get(k, "") for k in keys}, notes=notes)
f = Path("docs/agent_runs.csv")
new = not f.exists()
with open(f, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(row))
    if new:
        w.writeheader()
    w.writerow(row)
print({k: row[k] for k in keys})
