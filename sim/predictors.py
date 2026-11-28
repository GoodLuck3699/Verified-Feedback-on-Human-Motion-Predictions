"""k-NN trajectory predictors, with and without task context.

Same learner for both, so the only difference is access to the task label.
Neighbours are matched on the observed history; the predicted future is the
mean of the neighbours' futures, translated to the query's last observed point.
"""
import numpy as np
from world import T_OBS


class KNNPredictor:
    def __init__(self, k=10, use_task=False):
        self.k = k
        self.use_task = use_task

    def fit(self, traj, task_ids):
        self.obs = traj[:, :T_OBS].reshape(len(traj), -1)
        last = traj[:, T_OBS - 1:T_OBS]
        self.fut_rel = traj[:, T_OBS:] - last          # future relative to last observation
        self.task_ids = np.asarray(task_ids)
        return self

    def _predict_subset(self, q_obs, q_last, lib_idx):
        lib = self.obs[lib_idx]
        d = ((q_obs[:, None, :] - lib[None, :, :]) ** 2).sum(-1)
        k = min(self.k, len(lib_idx))
        nn = np.argpartition(d, k - 1, axis=1)[:, :k]
        fut = self.fut_rel[lib_idx][nn].mean(axis=1)
        return fut + q_last

    def predict(self, traj, task_ids=None):
        q_obs = traj[:, :T_OBS].reshape(len(traj), -1)
        q_last = traj[:, T_OBS - 1:T_OBS]
        all_idx = np.arange(len(self.obs))
        if not self.use_task:
            return self._predict_subset(q_obs, q_last, all_idx)
        out = np.zeros((len(traj),) + self.fut_rel.shape[1:])
        task_ids = np.asarray(task_ids)
        for k in np.unique(task_ids):
            m = task_ids == k
            lib_idx = np.where(self.task_ids == k)[0]
            if len(lib_idx) == 0:      # unseen task -> fall back to motion-only
                lib_idx = all_idx
            out[m] = self._predict_subset(q_obs[m], q_last[m], lib_idx)
        return out


def step_errors(pred, traj):
    """(n, T_PRED) Euclidean error per predicted step."""
    return np.linalg.norm(pred - traj[:, T_OBS:], axis=-1)


def scores(err, sigma):
    """Normalised max-over-horizon nonconformity score."""
    return (err / sigma[None, :]).max(axis=1)


class CVPredictor:
    """Constant-velocity baseline (Schoeller et al. 2020). Motion-only."""
    def __init__(self, n_vel=2):
        self.n_vel = n_vel

    def fit(self, traj, task_ids):
        return self

    def predict(self, traj, task_ids=None):
        from world import T_PRED
        obs = traj[:, :T_OBS]
        v = (obs[:, -1] - obs[:, -1 - self.n_vel]) / self.n_vel
        steps = np.arange(1, T_PRED + 1)[None, :, None]
        return obs[:, -1:, :] + steps * v[:, None, :]


class GoalCVPredictor:
    """Task-conditioned constant-speed walker toward the task's assigned goal station
    (the destination named in the work order; no route/via-point knowledge)."""
    def __init__(self, n_vel=2, tasks=None, stop_radius=0.3):
        self.n_vel, self.tasks, self.stop_radius = n_vel, tasks, stop_radius

    def fit(self, traj, task_ids):
        return self

    def predict(self, traj, task_ids):
        from world import T_PRED, GOALS, TASKS
        tasks = self.tasks or TASKS
        obs = traj[:, :T_OBS]
        speed = np.linalg.norm(obs[:, -1] - obs[:, -1 - self.n_vel], axis=1) / self.n_vel
        goal = np.array([GOALS[tasks[k]["goal"]] if k < len(tasks) else obs[i, -1]
                         for i, k in enumerate(task_ids)])
        d = goal - obs[:, -1]
        dist = np.linalg.norm(d, axis=1)
        u = d / (dist[:, None] + 1e-9)
        travel = np.minimum(np.arange(1, T_PRED + 1)[None, :] * speed[:, None],
                            np.maximum(dist[:, None] - self.stop_radius, 0))
        return obs[:, -1:, :] + travel[:, :, None] * u[:, None, :]
