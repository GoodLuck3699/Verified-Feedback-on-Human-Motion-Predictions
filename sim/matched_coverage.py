"""Fairness check: area a single-tube method needs to MATCH O3's off-nominal coverage.

Uses an oracle (hindsight) threshold on the test stream, which favours the baseline.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from run_experiments import setup, evaluate, one_run, N_TEST
from world import sample_tasks, simulate

out = {}
for eps in [0.05, 0.10, 0.30]:
    rows = []
    for seed in range(10):
        r = one_run(seed, eps)
        target = r["O3_cov"][r["off"]].mean()
        # regenerate identical stream (same rng sequence as one_run)
        rng = np.random.default_rng(seed)
        mo, tc, sig_mo, sig_tc = setup(rng)
        cid = sample_tasks(rng, 500); ct, c_off = simulate(rng, cid, eps=eps)
        rng.random(len(c_off))  # verify() draw
        tid = sample_tasks(rng, N_TEST); tt, off = simulate(rng, tid, eps=eps)
        assert (off == r["off"]).all()
        e_mo, e_tc, s_mo, s_tc = evaluate(rng, mo, tc, sig_mo, sig_tc, tid, tt)
        res = {"O3_off": target, "O3_area": r["O3_area"].mean()}
        for name, s, sig in [("TC", s_tc, sig_tc), ("MO", s_mo, sig_mo)]:
            q = np.quantile(s[off], target)
            res[name + "_area"] = np.pi * ((q * sig) ** 2).mean()
        rows.append(res)
    out[f"eps{int(eps*100)}"] = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    print(eps, out[f"eps{int(eps*100)}"], flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "v2", "matched_coverage.json"), "w"), indent=2)
