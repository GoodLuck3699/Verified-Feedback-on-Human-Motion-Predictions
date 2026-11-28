"""Closed-loop robot crossing the human flow, consuming the calibrated tubes.

Setting (as in CDT / Dixit et al.): humans are NON-REACTIVE (they ignore the robot);
the robot plans in closed loop against one prediction + tube issued at t = T_OBS.

Robot: single integrator, v_max = 1 m/s, dt = DT, radius 0.3 m (human radius 0.3 m).
Task: cross the workspace top -> bottom at x ~ 8.5 m, through the corridor used by the
common tasks (start ~ (8.5, 7.5), goal ~ (8.5, 0.5), jittered +-0.3 m per episode).
Planner: sampling MPC, 36 headings x 3 speeds constant-velocity candidates + stop,
lookahead L = 8 steps (2 s), replanned every step against the time-indexed tube.
  hard tube  : reject candidates whose disc (r_t + 0.6 m) is entered at matching time
  soft tube  : (O3-graded, off-nominal tier) entering it caps speed at 0.3 m/s, for moves
               that do not increase distance to the off-nominal centre (receding moves are
               uncapped); O3-graded-blanket caps every move that enters it
  no feasible candidate -> stop ("forced stop").
Thresholds per episode come from calibration.run_stream(..., return_q=True) on the same
stream and with the same initialisation as run_experiments.one_run (v2 calibration).

Usage: python closed_loop.py [--seeds 10] [--stride 4] [--workers 6]
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from world import TASKS, sample_tasks, simulate, verify, T_OBS, T_PRED, DT
from calibration import run_stream
from predictors import step_errors, scores
import run_experiments as RE

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figs")

V_MAX, R_ROBOT, R_HUMAN = 1.0, 0.3, 0.3
CLEAR = R_ROBOT + R_HUMAN          # 0.6 m: collision if true distance < CLEAR
SLOW_V = 0.3                       # speed cap inside the off-nominal slow-down zone
NO_TUBE_BUF = 0.6                  # fixed buffer radius around the point prediction
LOOK = 8
SAFE_STOP = True                   # committed position must be a safe stopping point (hard tubes)
N_MOVES = T_PRED - 1               # robot positions k = 0..31 align with human t = T_OBS+k
START, GOAL, JIT = np.array([8.5, 7.5]), np.array([8.5, 0.5]), 0.3
GOAL_TOL = 0.25
EPS_LIST = [0.0, 0.10, 0.20]
DELTA = 0.05
METHODS = ["no-tube", "MO-ACI", "TC-ACI", "O1", "O3-hard", "O3-graded", "O3-graded-blanket"]
COLORS = {"MO-ACI": "#2a78d6", "TC-ACI": "#eb6834", "O1": "#1baf7a",
          "O3-hard": "#6250d6", "O3-graded": "#e87ba4", "O3-graded-blanket": "#e87ba4", "no-tube": "#6b6a64"}
MARKERS = {"MO-ACI": "o", "TC-ACI": "s", "O1": "^", "O3-hard": "D",
           "O3-graded": "v", "O3-graded-blanket": "v", "no-tube": "X"}


def candidates():
    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    sp = np.array([SLOW_V, 0.65, V_MAX])
    v = (sp[None, :, None] * np.stack([np.cos(ang), np.sin(ang)], 1)[:, None, :]).reshape(-1, 2)
    return np.vstack([v, np.zeros((1, 2))])          # last row = stop


VEL = candidates()
SPEED = np.linalg.norm(VEL, axis=1)
STOP = len(VEL) - 1


def tube_violation(P, centre, radius, k):
    """P: (N,C,L,2) candidate positions at times k+1..k+L.  centre (N,T,2), radius (N,T).
    Returns (N,C) bool: candidate enters the tube disc (+ body clearance) at a matching time."""
    idx = k + np.arange(1, LOOK + 1)
    valid = idx <= T_PRED - 1                       # no prediction beyond the horizon
    idx = np.minimum(idx, T_PRED - 1)
    c, r = centre[:, idx], radius[:, idx]           # (N,L,2), (N,L)
    d = np.linalg.norm(P - c[:, None], axis=-1)     # (N,C,L)
    hit = (d < (r + CLEAR)[:, None, :]) & valid[None, None, :] & (r > 0)[:, None, :]
    return hit.any(-1)


def rollout(start, goal, hard, soft, human, safe_stop=SAFE_STOP):
    """Closed-loop rollout for N episodes in parallel.
    hard/soft: lists of (centre (N,T,2), radius (N,T)).  human: (N, T_PRED, 2) ground truth."""
    N = len(start)
    pos = start.copy()
    path = [pos.copy()]
    arrived = np.zeros(N, bool)
    t_arr = np.full(N, np.nan)
    stopped = np.zeros(N)                           # pre-arrival steps with zero speed
    forced = np.zeros(N)                            # pre-arrival steps with no feasible move
    active_steps = np.zeros(N)
    plen = np.zeros(N)
    lsteps = np.arange(1, LOOK + 1)[None, None, :, None] * DT
    for k in range(N_MOVES):
        P = pos[:, None, None, :] + VEL[None, :, None, :] * lsteps          # (N,C,L,2)
        bad = np.zeros((N, len(VEL)), bool)
        p1 = pos[:, None, :] + VEL[None] * DT                              # committed next pos
        for c, r in hard:
            bad |= tube_violation(P, c, r, k)
            if safe_stop and k + 1 <= T_PRED - 1:
                # terminal safe-stop: stopping at p1 must stay clear for the rest of the horizon
                cc, rr = c[:, k + 1:], r[:, k + 1:]                        # (N,T',2), (N,T')
                d = np.linalg.norm(p1[:, :, None, :] - cc[:, None], axis=-1)
                bad |= ((d < (rr + CLEAR)[:, None, :]) & (rr > 0)[:, None, :]).any(-1)
        for c, r, mode in soft:
            capped = tube_violation(P, c, r, k) & (SPEED > SLOW_V + 1e-9)[None, :]
            if mode == "approach":      # receding moves (distance to centre grows) are not capped
                cn = c[:, min(k + 1, T_PRED - 1)][:, None, :]
                recede = np.linalg.norm(p1 - cn, axis=-1) > np.linalg.norm(pos[:, None] - cn, axis=-1)
                capped &= ~recede
            bad |= capped
        dist = np.linalg.norm(P - goal[:, None, None, :], axis=-1).mean(-1)   # (N,C)
        cost = dist + 0.05 * SPEED[None, :] ** 2
        cost = np.where(bad, np.inf, cost)
        choice = cost.argmin(1)
        none_ok = bad.all(1)
        choice = np.where(none_ok, STOP, choice)
        choice = np.where(arrived, STOP, choice)
        v = VEL[choice]
        live = ~arrived
        active_steps += live
        stopped += live & (choice == STOP)
        forced += live & none_ok
        step = v * DT
        plen += np.linalg.norm(step, axis=1)
        pos = pos + step
        path.append(pos.copy())
        newly = live & (np.linalg.norm(pos - goal, axis=1) < GOAL_TOL)
        t_arr[newly] = (k + 1) * DT
        arrived |= newly
    path = np.stack(path, 1)                                           # (N, 32, 2)
    sep = np.linalg.norm(path - human, axis=-1).min(1)
    d0 = np.linalg.norm(goal - start, axis=1)
    rem = np.linalg.norm(goal - pos, axis=1)
    ttg = np.where(arrived, t_arr, N_MOVES * DT + rem / V_MAX)    # non-arrivals: penalised
    return dict(minsep=sep, collide=sep < CLEAR, arrived=arrived, ttg=ttg,
                progress=np.clip((d0 - rem) / d0, -1, 1),
                freeze=stopped / np.maximum(active_steps, 1),
                forced=forced / np.maximum(active_steps, 1), pathlen=plen)


def _chunked(f, traj, tid=None, n=200):
    return np.concatenate([f(traj[i:i + n]) if tid is None else f(traj[i:i + n], tid[i:i + n])
                           for i in range(0, len(traj), n)])


def evaluate_chunked(mo, tc, sig_mo, sig_tc, tid, traj):
    """Same as run_experiments.evaluate (deterministic, no RNG), but memory-bounded."""
    p_mo, p_tc = _chunked(mo.predict, traj), _chunked(tc.predict, traj, tid)
    e_mo, e_tc = step_errors(p_mo, traj), step_errors(p_tc, traj)
    return e_mo, e_tc, scores(e_mo, sig_mo), scores(e_tc, sig_tc), p_mo, p_tc


def stream(seed, eps, delta=DELTA):
    """Replicates run_experiments.one_run (knn, v2 calib, symmetric checker) RNG-for-RNG,
    returning the test stream, predictions, sigmas and per-episode thresholds."""
    rng = np.random.default_rng(seed)
    mo, tc, sig_mo, sig_tc = RE.setup(rng, "knn")
    n_tasks = len(TASKS)
    cid = sample_tasks(rng, RE.N_CAL)
    ct, c_off, c_wd = simulate(rng, cid, eps=eps, return_kind=True)
    c_ok = verify(rng, c_off, delta)
    ce_mo, ce_tc, cs_mo, cs_tc, _, _ = evaluate_chunked(mo, tc, sig_mo, sig_tc, cid, ct)
    q_tc, q_mo, common, per = RE.calib_kwargs("v2", cid, c_ok, cs_tc, cs_mo, ce_tc, ce_mo,
                                              sig_tc, sig_mo, n_tasks)
    tid = sample_tasks(rng, RE.N_TEST)
    tt, off, wd = simulate(rng, tid, eps=eps, return_kind=True)
    ok = verify(rng, off, delta)
    e_mo, e_tc, s_mo, s_tc, p_mo, p_tc = evaluate_chunked(mo, tc, sig_mo, sig_tc, tid, tt)
    q = {}
    for m in ["MO-ACI", "TC-ACI", "O1", "O3"]:
        kw = dict(common); kw.update(per.get(m, {}))
        cov, _, qa, qb = run_stream(m, tid, s_tc, s_mo, e_tc, e_mo, sig_tc, sig_mo, ok,
                                    q_tc, q_mo, RE.ALPHA, RE.ETA, RE.DELAY,
                                    n_tasks=n_tasks, return_q=True, **kw)
        q[m] = (qa, qb, cov)
    return dict(tid=tid, traj=tt, off=off, pred_mo=p_mo, pred_tc=p_tc,
                sig_mo=sig_mo, sig_tc=sig_tc, q=q)


def one(args):
    seed, eps, stride, safe_stop = args
    S = stream(seed, eps)
    sel = np.arange(0, len(S["tid"]), stride)
    n = len(sel)
    rr = np.random.default_rng(10_000 + seed)       # robot jitter, independent of the stream
    start = START + rr.uniform(-JIT, JIT, (n, 2))
    goal = GOAL + rr.uniform(-JIT, JIT, (n, 2))
    human = S["traj"][sel, T_OBS:T_OBS + N_MOVES + 1]
    ptc, pmo = S["pred_tc"][sel], S["pred_mo"][sel]
    s_tc, s_mo = S["sig_tc"][None, :], S["sig_mo"][None, :]
    qd = {m: (v[0][sel], v[1][sel]) for m, v in S["q"].items()}
    specs = {
        "no-tube": ([(ptc, np.full(ptc.shape[:2], NO_TUBE_BUF))], []),
        "MO-ACI": ([(pmo, qd["MO-ACI"][0][:, None] * s_mo)], []),
        "TC-ACI": ([(ptc, qd["TC-ACI"][0][:, None] * s_tc)], []),
        "O1": ([(ptc, qd["O1"][0][:, None] * s_tc)], []),
        "O3-hard": ([(ptc, qd["O3"][0][:, None] * s_tc), (pmo, qd["O3"][1][:, None] * s_mo)], []),
        "O3-graded": ([(ptc, qd["O3"][0][:, None] * s_tc)],
                      [(pmo, qd["O3"][1][:, None] * s_mo, "approach")]),
        "O3-graded-blanket": ([(ptc, qd["O3"][0][:, None] * s_tc)],
                              [(pmo, qd["O3"][1][:, None] * s_mo, "blanket")]),
    }
    res = {"off": S["off"][sel], "task": S["tid"][sel]}
    for m, (hard, soft) in specs.items():
        out = rollout(start, goal, hard, soft, human, safe_stop)
        for k, v in out.items():
            res[f"{m}|{k}"] = v
    cov_key = {"MO-ACI": "MO-ACI", "TC-ACI": "TC-ACI", "O1": "O1", "O3-hard": "O3", "O3-graded": "O3", "O3-graded-blanket": "O3"}
    for m, src in cov_key.items():
        res[f"{m}|covered"] = S["q"][src][2][sel]
        res[f"{m}|q_a"], res[f"{m}|q_b"] = qd[src]
    return seed, eps, res


def run_metrics(res, m):
    off = res["off"]
    c, sep = res[f"{m}|collide"], res[f"{m}|minsep"]
    return {"collision": c.mean(), "collision_nom": c[~off].mean(),
            "collision_off": c[off].mean() if off.any() else np.nan,
            "minsep_p5": np.percentile(sep, 5), "minsep_mean": sep.mean(),
            "ttg": res[f"{m}|ttg"].mean(), "arrival": res[f"{m}|arrived"].mean(),
            "progress": res[f"{m}|progress"].mean(), "freeze": res[f"{m}|freeze"].mean(),
            "forced_stop": res[f"{m}|forced"].mean(), "pathlen": res[f"{m}|pathlen"].mean()}


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 14: 2.145, 19: 2.093, 29: 2.045}


def mean_ci(x):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) < 2:
        return [float(x.mean()) if len(x) else None, None]
    t = T975.get(len(x) - 1, 1.96)
    return [float(x.mean()), float(t * x.std(ddof=1) / np.sqrt(len(x)))]


def summarise(all_res):
    summ = {}
    for eps in EPS_LIST:
        runs = [r for (s, e, r) in all_res if e == eps]
        summ[f"{eps:.2f}"] = {m: {k: mean_ci([run_metrics(r, m)[k] for r in runs])
                                  for k in run_metrics(runs[0], m)} for m in METHODS}
    return summ


def write_table(summ, eps=0.10):
    S = summ[f"{eps:.2f}"]
    rows = []
    for m in METHODS:
        d = S[m]
        f = lambda k, s=1, p=1: f"{d[k][0] * s:.{p}f}"
        rows.append(f"{m} & {f('collision', 100)} & {f('collision_nom', 100)} & "
                    f"{f('collision_off', 100)} & {f('minsep_p5', 1, 2)} & "
                    f"{f('arrival', 100, 0)} & {f('progress', 100, 0)} & {f('freeze', 100)} & {f('pathlen', 1, 2)} \\\\")
    hdr = ("% Method & coll. [%] & coll. nom. [%] & coll. off-nom. [%] & p5 min sep [m] & "
           f"success [%] & progress [%] & freeze [%] & path [m]   (eps={eps:.2f}, mean over seeds)\n")
    with open(os.path.join(OUT, "closed_loop_table.tex"), "w") as fh:
        fh.write(hdr + "\n".join(rows) + "\n")


def make_figure(summ, eps=0.10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.labelsize": 7,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                         "axes.spines.top": False, "axes.spines.right": False})
    S = summ[f"{eps:.2f}"]
    order = ["MO-ACI", "TC-ACI", "O1", "O3-hard", "O3-graded", "O3-graded-blanket", "no-tube"]
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.75))
    panels = [("progress", "collision_off", "Progress to goal [%]", "Collision rate, off-nom. [%]"),
              ("freeze", "collision_nom", "Freeze rate [%]", "Collision rate, nominal [%]")]
    for ax, (xk, yk, xl, yl) in zip(axs, panels):
        xs = 100
        for m in order:
            x, xe = S[m][xk]; y, ye = S[m][yk]
            ax.errorbar(x * xs, y * 100, xerr=(xe or 0) * xs, yerr=(ye or 0) * 100,
                        color=COLORS[m], marker=MARKERS[m], ms=4, lw=0.8, capsize=1.5,
                        mfc="white" if m.endswith("blanket") else COLORS[m],
                        ls="none", label=m)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25, lw=0.4)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.04),
               handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.78), w_pad=1.0)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "fig4_closed_loop.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "closed_loop.png"), dpi=300, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--stride", type=int, default=4)      # 4000 / 4 = 1000 episodes per run
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eps", type=str, default=None)
    ap.add_argument("--no-safe-stop", action="store_true")
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    global EPS_LIST
    if args.eps:
        EPS_LIST = [float(e) for e in args.eps.split(",")]
    jobs = [(s, e, args.stride, not args.no_safe_stop) for e in EPS_LIST for s in range(args.seeds)]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        all_res = list(ex.map(one, jobs))
    print(f"rollouts done in {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(os.path.join(OUT, f"closed_loop{args.tag}_raw.npz"),
                        **{f"eps{int(e*100):02d}_s{s}_{k}": v
                           for s, e, r in all_res for k, v in r.items()})
    summ = summarise(all_res)
    meta = {"seeds": args.seeds, "eps": EPS_LIST, "episodes_per_run": 4000 // args.stride, "delta": DELTA,
            "v_max": V_MAX, "dt": DT, "r_robot": R_ROBOT, "r_human": R_HUMAN,
            "slow_v": SLOW_V, "no_tube_buffer": NO_TUBE_BUF, "lookahead": LOOK,
            "start": START.tolist(), "goal": GOAL.tolist(), "jitter": JIT,
            "horizon_s": N_MOVES * DT, "ci": "95% t-interval over seeds (half-width)",
            "ttg_note": "non-arrivals scored as horizon + remaining distance / v_max",
            "humans": "non-reactive", "safe_stop": not args.no_safe_stop}
    json.dump({"meta": meta, "results": summ}, open(os.path.join(OUT, f"closed_loop{args.tag}_summary.json"), "w"),
              indent=1)
    if 0.10 in EPS_LIST and not args.tag:
        write_table(summ)
        make_figure(summ)
    for e in EPS_LIST:
        print(f"--- eps={e:.2f}")
        print(f"{'method':18s} coll  nom   off   p5sep  ttg   arr  prog freeze forced path")
        for m in METHODS:
            d = {k: v[0] for k, v in summ[f'{e:.2f}'][m].items()}
            print(f"{m:18s} {100*d['collision']:5.1f} {100*d['collision_nom']:5.1f} "
                  f"{100*(d['collision_off'] or 0):5.1f} {d['minsep_p5']:5.2f} {d['ttg']:5.2f} "
                  f"{100*d['arrival']:4.0f} {100*d['progress']:4.0f} {100*d['freeze']:5.1f} {100*d['forced_stop']:5.1f} "
                  f"{d['pathlen']:5.2f}")


if __name__ == "__main__":
    main()
