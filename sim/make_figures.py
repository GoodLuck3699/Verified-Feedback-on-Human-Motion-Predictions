"""Aggregate results/*.npz into figures (PDF+PNG), a LaTeX table and summary.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results", os.environ.get("RESULTS_SUBDIR", "v2"))
FIG = os.path.join(os.path.dirname(__file__), "..", "paper", "figs")
os.makedirs(FIG, exist_ok=True)

# Validated categorical palette (fixed order) + secondary encodings for grayscale print
STYLE = {
    "MO-ACI": dict(c="#2a78d6", m="o", h="", label="Motion-only, pooled ACI"),
    "TC-ACI": dict(c="#eb6834", m="s", h="//", label="Task-cond., pooled ACI"),
    "O1":     dict(c="#1baf7a", m="^", h="..", label="O1 per-task, ungated"),
    "O2":     dict(c="#eda100", m="v", h="xx", label="O2 per-task, filter-only"),
    "O3":     dict(c="#6250d6", m="D", h="\\\\", label="O3 two-tier (ours)"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#dddcd6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "font.family": "serif", "pdf.fonttype": 42})
EPS = [0, 5, 10, 20, 30]
TASK_NAMES = ["T1\n35%", "T2\n25%", "T3\n15%", "T4\n12%", "T5\n8%", "T6\n5%"]


def load(name):
    d = np.load(os.path.join(R, name))
    seeds = sorted({int(k.split("_")[0][1:]) for k in d.files})
    return [{k.split("_", 1)[1]: d[k] for k in d.files if k.startswith(f"s{s}_")} for s in seeds]


def stats(runs, m):
    """Per-seed metrics for method m."""
    out = {"cov": [], "worst": [], "nom": [], "off": [], "area": [], "pertask": []}
    for r in runs:
        c, t, off = r[m + "_cov"], r["task"], r["off"].astype(bool)
        pt = [c[t == k].mean() for k in range(6)]
        out["cov"].append(c.mean()); out["worst"].append(min(pt)); out["pertask"].append(pt)
        out["nom"].append(c[~off].mean())
        out["off"].append(c[off].mean() if off.any() else np.nan)
        out["area"].append(r[m + "_area"].mean())
    return {k: np.array(v) for k, v in out.items()}


def ci(x, axis=0):
    """95% confidence half-width of the mean over seeds (normal approx.)."""
    x = np.asarray(x, float)
    n = np.sum(~np.isnan(x), axis=axis)
    return 1.96 * np.nanstd(x, axis=axis, ddof=1) / np.sqrt(np.maximum(n, 1))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(R, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def ref_line(ax, y=0.95):
    ax.axhline(y, color=MUTED, lw=1, ls="--", zorder=0)


def fig1(runs):
    ms = ["MO-ACI", "TC-ACI", "O1"]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    w = 0.26
    x = np.arange(6)
    for j, m in enumerate(ms):
        s = stats(runs, m)["pertask"]
        st = STYLE[m]
        ax.bar(x + (j - 1) * w, s.mean(0), w * 0.92, yerr=ci(s), color=st["c"],
               hatch=st["h"], edgecolor="white", linewidth=0.4, label=st["label"],
               error_kw=dict(lw=0.6, ecolor=INK, capsize=1.2))
    ref_line(ax)
    ax.set_xticks(x, TASK_NAMES)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Coverage")
    ax.set_xlabel("Task (frequency)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5, ncol=3, handlelength=1.2, columnspacing=0.8)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    save(fig, "fig1_per_task_coverage")


def fig2():
    ms = ["MO-ACI", "TC-ACI", "O1", "O2", "O3"]
    agg = {m: {k: [] for k in ["cov", "off", "area"]} for m in ms}
    for e in EPS:
        runs = load(f"main_eps{e:02d}.npz")
        for m in ms:
            s = stats(runs, m)
            for k in agg[m]:
                agg[m][k].append((np.nanmean(s[k]), ci(s[k]) if np.isfinite(s[k]).sum() > 1 else np.nan))
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.9))
    panels = [("cov", "Overall coverage", True), ("off", "Coverage on off-nominal\nepisodes", True),
              ("area", "Mean region area (m$^2$)", False)]
    for ax, (k, title, ref) in zip(axs, panels):
        for m in ms:
            v = np.array(agg[m][k]); st = STYLE[m]
            xs = np.array(EPS)
            ok = ~np.isnan(v[:, 0])
            ax.errorbar(xs[ok], v[ok, 0], yerr=v[ok, 1], color=st["c"], marker=st["m"],
                        ms=4, lw=1.5, capsize=1.5, label=st["label"])
        if ref:
            ref_line(ax)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel(r"Off-nominal rate $\varepsilon$ (%)")
        ax.set_xticks(EPS)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    axs[2].set_yscale("log")
    axs[0].set_ylim(0.6, 1.01); axs[1].set_ylim(-0.02, 1.02)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, "fig2_error_sweep")
    return agg


def fig3(win=60):
    runs = load("new_task.npz")
    ms = ["TC-ACI", "O1", "O3"]
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    for m in ms:
        curves = []
        for r in runs:
            idx = np.where(r["task"] == 6)[0]
            c = r[m + "_cov"][idx].astype(float)
            curves.append(np.convolve(c, np.ones(win) / win, mode="valid"))
        n = min(len(c) for c in curves)
        cm = np.array([c[:n] for c in curves])
        st = STYLE[m]
        xs = np.arange(n) + win
        ax.plot(xs, cm.mean(0), color=st["c"], lw=1.5, label=st["label"])
        ax.fill_between(xs, cm.mean(0) - ci(cm), cm.mean(0) + ci(cm), color=st["c"], alpha=0.15, lw=0)
    ref_line(ax)
    ax.set_xlabel("Episodes of the new task seen")
    ax.set_ylabel(f"Coverage (rolling {win})")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=6.5)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    save(fig, "fig3_new_task")
    out = {}
    for m in ms:
        out[m] = float(np.mean([r[m + "_cov"][r["task"] == 6].mean() for r in runs]))
    return out


def new_task_cov(name, ms=("TC-ACI", "O1", "O3")):
    """Cumulative coverage of the new task over the stream, mean over seeds."""
    runs = load(name)
    return {m: float(np.mean([r[m + "_cov"][r["task"] == 6].mean() for r in runs])) for m in ms}


def table_and_summary():
    rows = [("MO-static", "Motion-only, static CP"), ("TC-static", "Task-cond., static CP"),
            ("MO-ACI", "Motion-only, pooled ACI"), ("TC-ACI", "Task-cond., pooled ACI"),
            ("O1", "O1 per-task, ungated"), ("O2", "O2 per-task, filter-only"),
            ("O3", r"\textbf{O3 two-tier (ours)}")]
    summ = {}
    lines = []
    r0, r10 = load("main_eps00.npz"), load("main_eps10.npz")
    for m, name in rows:
        a, b = stats(r0, m), stats(r10, m)
        summ[m] = {"eps0": {k: float(np.nanmean(v)) for k, v in a.items() if k != "pertask"},
                   "eps10": {k: float(np.nanmean(v)) for k, v in b.items() if k != "pertask"}}
        lines.append(f"{name} & {a['cov'].mean():.3f} & {a['worst'].mean():.3f} & {a['area'].mean():.1f} & "
                     f"{b['cov'].mean():.3f} & {b['worst'].mean():.3f} & {np.nanmean(b['off']):.3f} & {b['area'].mean():.1f} \\\\")
    ade = {k: float(np.mean([r[k].mean() for r in r0])) for k in ["ade_mo", "ade_tc", "fde_mo", "fde_tc"]}
    summ["accuracy_eps0"] = ade
    def brief(rr, ms):
        out = {}
        for m in ms:
            st = stats(rr, m)
            out[m] = {k: [float(np.nanmean(v)), float(ci(v)) if np.isfinite(v).sum() > 1 else None]
                      for k, v in st.items() if k != "pertask"}
        return out
    ms3 = ["TC-ACI", "O1", "O2", "O3"]
    summ["main_ci"] = {f"eps{e:02d}": brief(load(f"main_eps{e:02d}.npz"), METHODS_ALL) for e in EPS}
    extra = [f"verifier_delta{d:02d}" for d in [0, 10, 20]] + ["verifier_biased", "cv_eps00", "cv_eps10",
             "v1calib_eps00", "v1calib_eps10", "sens_eta005", "sens_eta010", "sens_eta050",
             "sens_delay00", "sens_delay50"]
    for name in extra:
        if os.path.exists(os.path.join(R, name + ".npz")):
            rr = load(name + ".npz")
            summ[name] = brief(rr, ["MO-ACI"] + ms3 if name.startswith("cv") else ms3)
            if name.startswith("cv"):
                summ[name]["accuracy"] = {k: float(np.mean([r[k].mean() for r in rr]))
                                          for k in ["ade_mo", "ade_tc", "fde_mo", "fde_tc"]}
    with open(os.path.join(R, "table_main.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return summ


METHODS_ALL = ["MO-static", "TC-static", "MO-ACI", "TC-ACI", "O1", "O2", "O3"]


if __name__ == "__main__":
    r0 = load("main_eps00.npz")
    fig1(r0)
    fig2()
    summ = table_and_summary()
    if os.path.exists(os.path.join(R, "new_task.npz")):
        summ["new_task_cov"] = fig3()
    if os.path.exists(os.path.join(R, "new_task_v1.npz")):
        summ["new_task_v1_cov"] = new_task_cov("new_task_v1.npz")
    json.dump(summ, open(os.path.join(R, "summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=1))
