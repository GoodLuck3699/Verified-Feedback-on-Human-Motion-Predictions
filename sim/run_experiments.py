"""Run all experiments (v2) and save raw results to ../results/v2/*.npz.

v2 changes: per-task shrinkage warm start + decaying step sizes, off-nominal threshold
initialised from what the nominal tube misses + biased checker, constant-velocity
predictor family, 30 seeds and sensitivity sweeps.
`calib="v1"` reproduces the original calibration settings as an ablation.

Usage: python run_experiments.py [--seeds 30] [--workers 6] [--only main,verifier,...]
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from world import TASKS, NEW_TASK, TASK_FREQ, sample_tasks, simulate, verify, verify_biased
from predictors import KNNPredictor, CVPredictor, GoalCVPredictor, step_errors, scores
from calibration import (split_quantile, run_stream, shrunk_task_quantiles,
                         offnominal_needed)

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "v2")
METHODS = ["MO-static", "TC-static", "MO-ACI", "TC-ACI", "O1", "O2", "O3"]
ALPHA, ETA, DELAY = 0.05, 0.2, 10
N_TRAIN, N_SIG, N_CAL, N_TEST = 3000, 1000, 500, 4000


def setup(rng, predictor="knn"):
    """Train both predictors on clean (verified-correct) demonstrations; fit sigma."""
    tid = sample_tasks(rng, N_TRAIN)
    tr, _ = simulate(rng, tid, eps=0.0)
    if predictor == "knn":
        mo = KNNPredictor(10, False).fit(tr, tid)
        tc = KNNPredictor(10, True).fit(tr, tid)
    elif predictor == "cv":
        mo, tc = CVPredictor().fit(tr, tid), GoalCVPredictor().fit(tr, tid)
    else:
        raise ValueError(predictor)
    sid = sample_tasks(rng, N_SIG)
    sg, _ = simulate(rng, sid, eps=0.0)
    sig_mo = np.sqrt((step_errors(mo.predict(sg), sg) ** 2).mean(0))
    sig_tc = np.sqrt((step_errors(tc.predict(sg, sid), sg) ** 2).mean(0))
    return mo, tc, sig_mo, sig_tc


def evaluate(rng, mo, tc, sig_mo, sig_tc, tid, traj):
    e_mo = step_errors(mo.predict(traj), traj)
    e_tc = step_errors(tc.predict(traj, tid), traj)
    return e_mo, e_tc, scores(e_mo, sig_mo), scores(e_tc, sig_tc)


def init_tiers(cs_tc, cs_mo, c_ok, min_n=10):
    """v1 initial nominal / off-nominal thresholds from verifier-labelled calibration data."""
    q_nom = split_quantile(cs_tc[c_ok], ALPHA)
    q_off = split_quantile(cs_mo[~c_ok], ALPHA) if (~c_ok).sum() >= min_n else 0.0
    return q_nom, q_off


def calib_kwargs(calib, cid, c_ok, cs_tc, cs_mo, ce_tc, ce_mo, sig_tc, sig_mo, n_tasks):
    """Initial thresholds / options for run_stream under calibration version v1 or v2."""
    q_mo, q_tc = split_quantile(cs_mo, ALPHA), split_quantile(cs_tc, ALPHA)
    if calib == "v1":
        q_nom, q_off = init_tiers(cs_tc, cs_mo, c_ok)
        return q_tc, q_mo, dict(q_init_nom=q_nom, q_init_off=q_off), {}
    # v2: per-task shrinkage warm start; O1 from all data, O2/O3 from verified-correct data
    qt_all = shrunk_task_quantiles(cs_tc, cid, n_tasks, ALPHA, q_tc)
    q_nom_pool = split_quantile(cs_tc[c_ok], ALPHA)
    qt_nom = shrunk_task_quantiles(cs_tc[c_ok], cid[c_ok], n_tasks, ALPHA, q_nom_pool)
    bad = ~c_ok
    if bad.sum() >= 10:
        need = offnominal_needed(ce_tc[bad], ce_mo[bad], sig_tc, sig_mo, qt_nom[cid[bad]])
        q_off = split_quantile(need, ALPHA)
    else:
        q_off = 0.0
    common = dict(eta_decay=True)
    per = {"O1": dict(q_init_task=qt_all),
           "O2": dict(q_init_task=qt_nom),
           "O3": dict(q_init_task=qt_nom, q_init_off=q_off)}
    return q_tc, q_mo, common, per


def one_run(seed, eps, delta=0.05, predictor="knn", calib="v2", checker="symmetric",
            eta=ETA, delay=DELAY):
    rng = np.random.default_rng(seed)
    mo, tc, sig_mo, sig_tc = setup(rng, predictor)
    n_tasks = len(TASKS)

    def label(off, wd):
        return verify_biased(rng, off, wd, delta) if checker == "biased" else verify(rng, off, delta)

    cid = sample_tasks(rng, N_CAL)
    ct, c_off, c_wd = simulate(rng, cid, eps=eps, return_kind=True)
    c_ok = label(c_off, c_wd)
    ce_mo, ce_tc, cs_mo, cs_tc = evaluate(rng, mo, tc, sig_mo, sig_tc, cid, ct)
    q_tc, q_mo, common, per = calib_kwargs(calib, cid, c_ok, cs_tc, cs_mo, ce_tc, ce_mo,
                                           sig_tc, sig_mo, n_tasks)
    tid = sample_tasks(rng, N_TEST)
    tt, off, wd = simulate(rng, tid, eps=eps, return_kind=True)
    ok = label(off, wd)
    e_mo, e_tc, s_mo, s_tc = evaluate(rng, mo, tc, sig_mo, sig_tc, tid, tt)
    res = {"task": tid, "off": off, "wrongdest": wd, "ok": ok,
           "ade_mo": e_mo.mean(1), "ade_tc": e_tc.mean(1),
           "fde_mo": e_mo[:, -1], "fde_tc": e_tc[:, -1]}
    for m in METHODS:
        kw = dict(common); kw.update(per.get(m, {}))
        cov, ar = run_stream(m, tid, s_tc, s_mo, e_tc, e_mo, sig_tc, sig_mo, ok,
                             q_tc, q_mo, ALPHA, eta, delay, n_tasks=n_tasks, **kw)
        res[m + "_cov"], res[m + "_area"] = cov, ar
    return res


def new_task_run(seed, switch=2000, p_new=0.10, calib="v2"):
    """New task appears mid-stream (no training data for it); eps = 0."""
    rng = np.random.default_rng(1000 + seed)
    mo, tc, sig_mo, sig_tc = setup(rng)
    tasks = TASKS + [NEW_TASK]
    cid = sample_tasks(rng, N_CAL)
    ct, c_off = simulate(rng, cid, eps=0.0)
    c_ok = verify(rng, c_off, 0.05)
    ce_mo, ce_tc, cs_mo, cs_tc = evaluate(rng, mo, tc, sig_mo, sig_tc, cid, ct)
    q_tc, q_mo, common, per = calib_kwargs(calib, cid, c_ok, cs_tc, cs_mo, ce_tc, ce_mo,
                                           sig_tc, sig_mo, len(tasks))
    freq_after = np.append(TASK_FREQ * (1 - p_new), p_new)
    tid = np.concatenate([sample_tasks(rng, switch),
                          rng.choice(len(tasks), size=N_TEST - switch, p=freq_after)])
    tt, off = simulate(rng, tid, eps=0.0, tasks=tasks)
    ok = verify(rng, off, 0.05)
    e_mo, e_tc, s_mo, s_tc = evaluate(rng, mo, tc, sig_mo, sig_tc, tid, tt)
    res = {"task": tid}
    for m in ["TC-static", "TC-ACI", "O1", "O3"]:
        kw = dict(common); kw.update(per.get(m, {}))
        cov, ar = run_stream(m, tid, s_tc, s_mo, e_tc, e_mo, sig_tc, sig_mo, ok,
                             q_tc, q_mo, ALPHA, ETA, DELAY, n_tasks=len(tasks), **kw)
        res[m + "_cov"], res[m + "_area"] = cov, ar
    return res


def _job(args):
    kind, seed, kw = args
    return new_task_run(seed, **kw) if kind == "new" else one_run(seed, **kw)


def configs(seeds):
    S, S10 = range(seeds), range(min(seeds, 10))
    c = {}
    for e in [0.0, 0.05, 0.10, 0.20, 0.30]:
        c[f"main_eps{int(e*100):02d}"] = ("one", S, dict(eps=e))
    for d in [0.0, 0.10, 0.20]:
        c[f"verifier_delta{int(d*100):02d}"] = ("one", S, dict(eps=0.10, delta=d))
    c["verifier_biased"] = ("one", S, dict(eps=0.10, checker="biased"))
    for e in [0.0, 0.10]:
        c[f"cv_eps{int(e*100):02d}"] = ("one", S, dict(eps=e, predictor="cv"))
        c[f"v1calib_eps{int(e*100):02d}"] = ("one", S, dict(eps=e, calib="v1"))
    for eta in [0.05, 0.1, 0.5]:
        c[f"sens_eta{int(eta*100):03d}"] = ("one", S10, dict(eps=0.10, eta=eta))
    for D in [0, 50]:
        c[f"sens_delay{D:02d}"] = ("one", S10, dict(eps=0.10, delay=D))
    c["new_task"] = ("new", S, {})
    c["new_task_v1"] = ("new", S, dict(calib="v1"))   # v1 calibration on the new-task stream
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cfg = configs(args.seeds)
    names = [n for n in cfg if not args.only or any(n.startswith(p) for p in args.only.split(","))]
    with ProcessPoolExecutor(args.workers) as ex:
        for name in names:
            kind, seeds, kw = cfg[name]
            runs = list(ex.map(_job, [(kind, s, kw) for s in seeds]))
            np.savez_compressed(os.path.join(OUT, name + ".npz"),
                                **{f"s{i}_{k}": v for i, r in enumerate(runs) for k, v in r.items()})
            print(f"{name} done ({len(runs)} seeds)", flush=True)
    json.dump({"alpha": ALPHA, "eta": ETA, "delay": DELAY, "seeds": args.seeds,
               "n_train": N_TRAIN, "n_sigma": N_SIG, "n_cal": N_CAL, "n_test": N_TEST,
               "eta_decay": {"eta0": 1.0, "c": 20}, "shrink_n0": 50},
              open(os.path.join(OUT, "config.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
