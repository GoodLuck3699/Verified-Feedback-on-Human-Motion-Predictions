"""Synthetic 2D shared-workspace simulator with task-conditioned human walkers.

Each episode: a human is assigned a task (start area -> via-point -> goal station).
Several tasks share a start area and initial heading, so the task is ambiguous
from the first seconds of motion alone. Rare tasks are deliberately noisier.
Off-nominal episodes: wrong destination or abort (stop and return), possibly
starting after the observation window ends.
"""
import numpy as np

DT = 0.25
T_OBS = 8      # 2 s observed
T_PRED = 32    # 8 s predicted
T_TOT = T_OBS + T_PRED

GOALS = np.array([[11.0, 1.0], [11.0, 4.0], [11.0, 7.0],
                  [6.0, 7.5], [1.0, 7.0], [6.0, 0.5]])

# task: start area center, via-point, goal index, lateral noise std, speed mean
TASKS = [
    dict(start=(1.0, 2.0), via=(4.5, 2.5), goal=0, noise=0.05, speed=1.2),
    dict(start=(1.0, 2.0), via=(5.0, 3.0), goal=1, noise=0.06, speed=1.1),
    dict(start=(1.0, 2.0), via=(5.0, 4.5), goal=2, noise=0.08, speed=1.0),
    dict(start=(1.0, 5.0), via=(3.5, 6.0), goal=3, noise=0.08, speed=1.0),
    dict(start=(1.0, 5.0), via=(4.0, 4.0), goal=5, noise=0.14, speed=0.8),  # rare, carrying load around obstacle
    dict(start=(1.0, 2.0), via=(5.5, 1.0), goal=2, noise=0.18, speed=0.7),  # rarest, detour + heavy cart
]
TASK_FREQ = np.array([0.35, 0.25, 0.15, 0.12, 0.08, 0.05])
# Extra task used only in the new-task shift experiment (never in training data)
NEW_TASK = dict(start=(1.0, 5.0), via=(6.0, 5.5), goal=1, noise=0.12, speed=0.9)


def sample_tasks(rng, n, freq=TASK_FREQ):
    return rng.choice(len(freq), size=n, p=freq)


def simulate(rng, task_ids, eps=0.0, tasks=TASKS, return_kind=False):
    """Simulate a batch of episodes.

    Returns
    -------
    traj : (n, T_TOT, 2) positions
    offnom : (n,) bool, ground-truth off-nominal flag
    wrongdest : (n,) bool, only if return_kind: off-nominal episode is a wrong-destination one
    """
    n = len(task_ids)
    starts = np.array([tasks[k]["start"] for k in task_ids]) + rng.uniform(-0.4, 0.4, (n, 2))
    vias = np.array([tasks[k]["via"] for k in task_ids]) + rng.normal(0, 0.15, (n, 2))
    goals = GOALS[[tasks[k]["goal"] for k in task_ids]].copy()
    noise = np.array([tasks[k]["noise"] for k in task_ids])
    speed = np.array([tasks[k]["speed"] for k in task_ids]) * rng.lognormal(0, 0.08, n)

    # Off-nominal events
    offnom = rng.random(n) < eps
    kind = rng.random(n) < 0.5            # True = wrong destination, False = abort
    t_event = np.where(kind, rng.integers(4, 17, n), rng.integers(8, 25, n))
    wrong_goal = goals.copy()
    for i in np.where(offnom & kind)[0]:
        choices = [g for g in range(len(GOALS)) if not np.allclose(GOALS[g], goals[i])]
        wrong_goal[i] = GOALS[rng.choice(choices)]

    pos = starts.copy()
    lat = np.zeros(n)
    passed_via = np.zeros(n, bool)
    traj = np.zeros((n, T_TOT, 2))
    for t in range(T_TOT):
        traj[:, t] = pos
        active_wrong = offnom & kind & (t >= t_event)
        active_abort = offnom & ~kind & (t >= t_event)
        target_goal = np.where(active_wrong[:, None], wrong_goal, goals)
        passed_via |= np.linalg.norm(pos - vias, axis=1) < 0.8
        # wrong-destination walkers abandon the via-point and head straight to the wrong goal
        target = np.where((passed_via | active_wrong)[:, None], target_goal, vias)
        target = np.where(active_abort[:, None], starts, target)
        d = target - pos
        dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        u = d / dist
        perp = np.stack([-u[:, 1], u[:, 0]], 1)
        lat = 0.85 * lat + noise * rng.normal(size=n) * 1.6
        v = speed.copy()
        # abort: brief stop (2 s) then walk back
        stopped = active_abort & (t < t_event + 8)
        v = np.where(stopped, 0.0, v)
        # slow down near final target
        v = v * np.clip(dist[:, 0] / 0.8, 0.0, 1.0)
        step = (u * v[:, None] + perp * (lat * (v > 0))[:, None]) * DT
        pos = pos + step
    if return_kind:
        return traj, offnom, offnom & kind
    return traj, offnom


def verify(rng, offnom, delta):
    """Human checker: returns verified-correct flag, flipped with probability delta."""
    flip = rng.random(len(offnom)) < delta
    return np.where(flip, offnom, ~offnom)


def verify_biased(rng, offnom, wrongdest, delta, miss_wrong=0.5):
    """Biased checker: symmetric flips at rate delta, plus it misses a fraction
    `miss_wrong` of wrong-destination errors (labels them correct)."""
    ok = verify(rng, offnom, delta)
    missed = wrongdest & (rng.random(len(offnom)) < miss_wrong)
    return ok | missed
