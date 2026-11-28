"""Calibration methods: static split conformal, pooled/per-task online quantile
tracking (ACI-style), and the verification-gated variants O1/O2/O3.

All online methods receive an episode's outcome only after a verification delay D.

v2 options:
  * q_init_task : per-task warm start (shrinkage blend of per-task and pooled quantiles)
  * eta_decay   : per-threshold step size eta_n = max(eta, eta0 * c / (c + n)), n = #updates
  * q_init_off  : off-nominal threshold initialised with `offnominal_needed` (only what the
                  nominal tube misses), so verifier flips at eps=0 no longer inflate O3.
"""
import numpy as np


def split_quantile(s, alpha):
    s = np.asarray(s)
    n = len(s)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def shrunk_task_quantiles(scores, task_ids, n_tasks, alpha, q_pool, n0=50):
    """Per-task warm start: w*q_task + (1-w)*q_pool with w = n_T / (n_T + n0)."""
    q = np.full(n_tasks, q_pool, float)
    for k in range(n_tasks):
        s = scores[task_ids == k]
        if len(s) >= 5:
            w = len(s) / (len(s) + n0)
            q[k] = w * split_quantile(s, alpha) + (1 - w) * q_pool
    return q


def offnominal_needed(err_tc, err_mo, sig_tc, sig_mo, q_nom):
    """Smallest off-nominal threshold making the union cover each episode.

    q_nom: (n,) nominal threshold in force for each episode.
    """
    r1 = q_nom[:, None] * sig_tc[None, :]
    uncovered = err_tc > r1
    need = np.where(uncovered, err_mo / sig_mo[None, :], 0.0)
    return need.max(axis=1)


class _Step:
    """Step-size schedule per threshold."""
    def __init__(self, eta, decay, eta0=1.0, c=20.0):
        self.eta, self.decay, self.eta0, self.c = eta, decay, eta0, c

    def __call__(self, n_updates):
        if not self.decay:
            return self.eta
        return max(self.eta, self.eta0 * self.c / (self.c + n_updates))


def run_stream(method, task_ids, s_tc, s_mo, err_tc, err_mo, sig_tc, sig_mo,
               verified_ok, q_init_tc, q_init_mo, alpha=0.05, eta=0.2, delay=10,
               n_tasks=None, q_init_nom=None, q_init_off=0.0, q_init_task=None,
               eta_decay=False, return_q=False):
    """Simulate deployment over a test stream.

    method: one of 'MO-static', 'TC-static', 'MO-ACI', 'TC-ACI', 'O1', 'O2', 'O3'
    q_init_nom : scalar initial nominal-tier threshold (verified-correct calibration data).
    q_init_task: optional (n_tasks,) per-task initial thresholds (overrides scalar init for O1-O3).
    q_init_off : initial off-nominal threshold.
    eta_decay  : use decaying per-threshold step sizes (floor = eta).
    Returns covered (n,) bool, area (n,) mean region area over horizon [m^2]
    and, if return_q, q_a (n,) and q_b (n,): thresholds in force for each episode.
      q_a scales sig_mo for MO-* methods and sig_tc otherwise; q_b scales sig_mo (O3 only, else 0).
    """
    n = len(task_ids)
    n_tasks = n_tasks or int(task_ids.max()) + 1
    covered = np.zeros(n, bool)
    area = np.zeros(n)
    qa_log, qb_log = np.zeros(n), np.zeros(n)
    q_pool = q_init_mo if method.startswith("MO") else q_init_tc
    q0 = q_init_nom if (method in ("O2", "O3") and q_init_nom is not None) else q_init_tc
    q_task = np.full(n_tasks, q0, float)
    if q_init_task is not None and method in ("O1", "O2", "O3"):
        q_task = np.array(q_init_task, float).copy()
    q_off = q_init_off if method == "O3" else 0.0
    step = _Step(eta, eta_decay)
    n_upd_task = np.zeros(n_tasks, int)
    n_upd_off = 0
    hist = []                                   # episodes awaiting verification

    for i in range(n):
        k = task_ids[i]
        # ---- deploy: evaluate region for episode i with current thresholds ----
        qb = 0.0
        if method in ("MO-static", "MO-ACI"):
            qa = q_pool
            cov = s_mo[i] <= qa
            ar = np.pi * ((qa * sig_mo) ** 2).mean()
        elif method in ("TC-static", "TC-ACI"):
            qa = q_pool
            cov = s_tc[i] <= qa
            ar = np.pi * ((qa * sig_tc) ** 2).mean()
        elif method in ("O1", "O2"):
            qa = q_task[k]
            cov = s_tc[i] <= qa
            ar = np.pi * ((qa * sig_tc) ** 2).mean()
        elif method == "O3":
            qa, qb = q_task[k], q_off
            r1, r2 = qa * sig_tc, qb * sig_mo
            cov = ((err_tc[i] <= r1) | (err_mo[i] <= r2)).all()
            ar = np.pi * (r1 ** 2 + r2 ** 2).mean()   # upper bound on union area
        else:
            raise ValueError(method)
        covered[i], area[i], qa_log[i], qb_log[i] = cov, ar, qa, qb
        hist.append(i)

        # ---- verification arrives for episode i - delay ----
        if len(hist) > delay:
            j = hist.pop(0)
            kj, ok = task_ids[j], verified_ok[j]
            if method == "MO-ACI":
                q_pool = max(q_pool + eta * ((s_mo[j] > q_pool) - alpha), 0.0)
            elif method == "TC-ACI":
                q_pool = max(q_pool + eta * ((s_tc[j] > q_pool) - alpha), 0.0)
            elif method == "O1" or (method in ("O2", "O3") and ok):
                e = step(n_upd_task[kj])
                q_task[kj] = max(q_task[kj] + e * ((s_tc[j] > q_task[kj]) - alpha), 0.0)
                n_upd_task[kj] += 1
            elif method == "O3":  # verified-incorrect: off-nominal tier grows only if union failed
                r1, r2 = q_task[kj] * sig_tc, q_off * sig_mo
                miss = not ((err_tc[j] <= r1) | (err_mo[j] <= r2)).all()
                e = step(n_upd_off)
                q_off = max(q_off + e * (miss - alpha), 0.0)
                n_upd_off += 1
    if return_q:
        return covered, area, qa_log, qb_log
    return covered, area
