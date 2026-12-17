"""Recompute the headline results from preserved predictions and decision traces."""
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

from .paths import ROOT
AUDIT = ROOT / "results/acquisition_decisions"
KEYS = ("TP_acquire_beneficial", "FP_acquire_not_beneficial",
        "FN_skip_beneficial", "TN_skip_not_beneficial")


def verify():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        subprocess.run([sys.executable, "-m", "sem_acquisition.acquisition_decisions",
                        str(target)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
                        env={**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")})
        summary = json.loads((target / "summary.json").read_bytes())
        assert summary == json.loads((AUDIT / "summary.json").read_bytes())
        assert (target / "acquisition_decision_cases.csv").read_bytes() == (
            AUDIT / "cases.csv").read_bytes()
        with (target / "acquisition_decision_cases.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    decisions = [r["acquired"] == "True" for r in rows]
    initial = [float(r["initial_error_pp"]) for r in rows]
    additional = [float(r["counterfactual_SE_low_error_pp"]) for r in rows]
    final = [b if d else a for a, b, d in zip(initial, additional, decisions)]
    weights = [float(r["weight"]) for r in rows]
    costs = [1 + float(r["relative_added_cost"]) * d for r, d in zip(rows, decisions)]
    def weighted(values):
        return sum(w*v for w, v in zip(weights, values)) / sum(weights)

    assert len(rows) == 133 and sum(decisions) == 36
    assert len({r["roi"] for r in rows}) == 12
    assert len({r["state"] for r in rows}) == 3
    assert math.isclose(sum(weights), 12)
    for criterion, expected in [("benefit_any_positive", [21, 15, 44, 53]),
                                ("benefit_cost_adjusted", [20, 16, 30, 67])]:
        matrix = summary["matrices"][criterion]
        assert [matrix[k]["n"] for k in KEYS] == expected
        for key, (acq, benefit) in zip(KEYS, [(True,True),(True,False),(False,True),(False,False)]):
            group = [float(r["actual_gain_pp"]) for r, d in zip(rows, decisions)
                     if d == acq and (r[criterion] == "True") == benefit]
            assert len(group) == matrix[key]["n"]
            assert math.isclose(mean(group), matrix[key]["mean_signed_gain_pp"], abs_tol=1e-10)
    frozen = json.loads((ROOT / "results/cost_matched_audit/audit.json").read_bytes())
    policy = next(p for p in frozen["policy_audits"] if p["scope"] == "extended"
                  and p["population"] == "all" and p["lam"] == 1 and p["cutoff"] is None)
    matched = policy["strict_controls"]["joint_permutation"]["roi_macro"]
    assert math.isclose(weighted(final), policy["metrics"]["roi_macro"]["all_mae_pp"], abs_tol=1e-10)
    assert math.isclose(weighted(costs), matched["relative_cost"]["mean"], abs_tol=1e-10)
    assert sum(x <= 5+1e-10 for x in initial) == 79
    assert sum(x <= 5+1e-10 for x in final) == 83
    result = {
        "cases": len(rows), "physical_rois": 12, "specimen_states": 3,
        "acquired": sum(decisions), "within_5pp_initial": 79, "within_5pp_final": 83,
        "initial_mae_pp": weighted(initial),
        "adaptive_mae_pp": weighted(final),
        "matched_random_mae_pp": matched["all_mae_pp"]["mean"],
        "adaptive_relative_cost": weighted(costs),
        "matched_random_relative_cost": matched["relative_cost"]["mean"],
        "matrices": {c: summary["matrices"][c] for c in ("benefit_any_positive", "benefit_cost_adjusted")},
        "matched_random_source": "Frozen strict-control audit; recompute with scripts/reproduce.py all."
    }
    assert math.isclose(result["initial_mae_pp"], 6.755939756178294, abs_tol=1e-10)
    official = json.loads((ROOT / "results/official/measurement.json").read_bytes())
    result["official_measurement_mae_pp"] = official["summary"]["bse_low"]["nested"]["mae_pp"]
    result["official_measurement_iou"] = official["summary"]["bse_low"]["nested"]["mean_iou"]
    assert math.isclose(result["official_measurement_mae_pp"], 3.4113407135009766)
    return result


def main():
    print(json.dumps(verify(), indent=2))

if __name__ == "__main__":
    main()
