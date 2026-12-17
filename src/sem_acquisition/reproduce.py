"""Reproduce the final cached acquisition and reliability experiments."""
import argparse
import hashlib
import json
import math
import os
import tomllib
import subprocess
import sys
from pathlib import Path
from .audit import verify
from .paths import ROOT

RESULTS = ROOT / "results"
DATA = ROOT / "data"
CONFIG = tomllib.loads((ROOT / "config/reproduction.toml").read_text())

def load(path):
    return json.loads(path.read_bytes())

def compare(a, b, path="", tol=CONFIG["replay"]["absolute_tolerance"], rel_tol=CONFIG["replay"]["relative_tolerance"]):
    """Compare frozen scientific outputs; omit only recorded runtime."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for key in a:
            if key not in ("elapsed", "elapsed_seconds"):
                compare(a[key], b[key], path + "/" + key, tol, rel_tol)
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + "/" + str(i), tol, rel_tol)
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        assert math.isclose(a, b, abs_tol=tol, rel_tol=tol if rel_tol is None else rel_tol), (path, a, b)
    else:
        assert a == b, (path, a, b)

def verify_inputs():
    for name, metadata in load(DATA / "cache_manifest.json").items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == metadata["release_sha256"], name
    print("All frozen inputs and reference outputs verified.")

def run(script, *args):
    subprocess.run([sys.executable, "-m", "sem_acquisition." + Path(script).stem, *map(str, args)], cwd=ROOT, check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")})

def stage(name, script, args, files):
    run(script, *args)
    output = args[-1]
    if output.suffix == ".json":
        output = output.parent
    for filename in files:
        reference, actual = RESULTS / name / filename, output / filename
        if filename.endswith(".json"):
            compare(load(reference), load(actual), name + "/" + filename)
        else:
            assert reference.read_bytes() == actual.read_bytes(), name + "/" + filename
    print(f"{name}: verified {len(files)} outputs.", flush=True)

def acquisition(out):
    source = DATA / "cache/view_predictions.json"
    direct = RESULTS / "direct_benefit/diagnostic_rows.json"
    jobs = [
        ("matched_policy", "matched_policy.py", ["--source", source, "--output", out/"matched_policy/results.json"], ["results.json"]),
        ("direct_benefit", "direct_benefit.py", [source, out/"direct_benefit"], ["summary.json","diagnostic_rows.json","policy_traces.json","models.json"]),
        ("continuous_gain", "continuous_gain.py", [source, direct, out/"continuous_gain"], ["summary.json","traces.json"]),
        ("cost_matched_audit", "cost_matched_audit.py", [source, direct, RESULTS/"continuous_gain/traces.json", RESULTS/"continuous_gain/summary.json", out/"cost_matched_audit"], ["audit.json","actual_cases.csv"]),
    ]
    for name, script, args, files in jobs:
        (out/name).mkdir()
        stage(name, script, args, files)

def reliability(out):
    for name, script, files in [
        ("reliability","reliability.py",["summary.json","diagnostic_rows.json","models.json","traces.json"]),
        ("training_support","training_support.py",["summary.json","diagnostic_rows.json","models.json","traces.json"]),
        ("stopping","stopping.py",["summary.json","traces.json"]),
    ]:
        dest=out/name
        dest.mkdir()
        stage(name, script, [dest], files)

def official(out):
    # This separate route requires the organizer's raw dataset and processed crop files.
    expected = {k.replace(chr(92), "/"): v for k,v in load(DATA/"official_processed_manifest.json")["data_sha256"].items()}
    actual = {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (DATA/"processed").rglob("*") if p.is_file()}
    assert actual == expected, "Processed data differs; run scripts/reproduce.py data and check crop/settings."
    for name, script in [("measurement","measurement.py"),("policy","official_policy.py")]:
        dest=out/name
        run(script,dest)
        compare(load(RESULTS/"official"/(name+".json")),load(dest/"results.json"),name,CONFIG["official"]["absolute_tolerance"],CONFIG["official"]["relative_tolerance"])
    print("Official measurement and policy comparison passed.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify","audit","all","acquisition","reliability","data","official"), nargs="?", default="audit")
    parser.add_argument("--out",type=Path,default=ROOT/CONFIG["replay"]["default_output"])
    args=parser.parse_args()
    if args.stage=="data":
        run("data.py")
        return
    verify_inputs()
    metrics=verify()
    if args.stage in ("verify","audit"):
        print(json.dumps(metrics,indent=2))
        return
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    if args.stage in ("all","acquisition"):
        acquisition(out)
    if args.stage in ("all","reliability"):
        reliability(out)
    if args.stage=="official":
        official(out)
    (out/"headline_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print("Completed:", out)

if __name__=="__main__":
    main()
