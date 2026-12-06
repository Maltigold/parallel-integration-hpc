"""Turn results/*.csv into the charts in reports/figures and a summary table."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
BLUE, CYAN, AMBER, GREY = "#4F6FFF", "#0EA5C6", "#F59E0B", "#94A3B8"

impl = pd.read_csv(RES / "implementations.csv")
strong = pd.read_csv(RES / "strong_scaling.csv")
weak = pd.read_csv(RES / "weak_scaling.csv")
thr = pd.read_csv(RES / "threads.csv")

# 1. implementations
base = impl.median_seconds.iloc[0]
impl["speedup_vs_python"] = base / impl.median_seconds
fig, ax = plt.subplots(figsize=(7, 3.4))
bars = ax.barh(impl.implementation[::-1], impl.median_seconds[::-1] * 1000, color=[BLUE, CYAN, GREY])
for b, s in zip(bars, impl.speedup_vs_python[::-1]):
    ax.text(b.get_width() * 1.15, b.get_y() + b.get_height() / 2, f"{s:,.0f}x" if s > 1.5 else "baseline", va="center")
ax.set_xscale("log"); ax.set(xlabel="time (milliseconds, log scale)", title="Same integral, one core: 4,096,000 trapezoids")
fig.tight_layout(); fig.savefig(FIG / "implementations.png", dpi=150); plt.close(fig)

# 2. strong scaling: speed-up and efficiency
for n, g in strong.groupby("n"):
    t1 = g.loc[g.processes == 1, "median_seconds"].iloc[0]
    strong.loc[g.index, "speedup"] = t1 / g.median_seconds
strong["efficiency"] = strong.speedup / strong.processes * 100
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
for (n, g), c in zip(strong.groupby("n"), [AMBER, BLUE]):
    label = f"N = {n:,}" + (" (coursework size)" if n == 4_096_000 else " (100x larger)")
    a1.plot(g.processes, g.speedup, "o-", color=c, lw=2.5, label=label)
    a2.plot(g.processes, g.efficiency, "o-", color=c, lw=2.5, label=label)
p = strong.processes.unique()
a1.plot(p, p, "--", color=GREY, label="ideal (linear)")
a2.axhline(100, ls="--", color=GREY)
a1.set(xlabel="MPI processes", ylabel="speed-up vs 1 process", title="Strong scaling: speed-up", xticks=p)
a2.set(xlabel="MPI processes", ylabel="parallel efficiency (%)", title="Strong scaling: efficiency", xticks=p)
a1.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "strong_scaling.png", dpi=150); plt.close(fig)

# 3. weak scaling
weak["efficiency"] = weak.median_seconds.iloc[0] / weak.median_seconds * 100
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(weak.processes, weak.median_seconds, "o-", color=BLUE, lw=2.5)
ax.set(xlabel="MPI processes (102.4 million trapezoids each)", ylabel="time (s)", title="Weak scaling: work grows with processes", xticks=weak.processes, ylim=(0, None))
fig.tight_layout(); fig.savefig(FIG / "weak_scaling.png", dpi=150); plt.close(fig)

# 4. MPI vs threads
big = strong[strong.n == strong.n.max()]
thr["speedup"] = thr.median_seconds.iloc[0] / thr.median_seconds
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(big.processes, big.median_seconds, "o-", color=BLUE, lw=2.5, label="MPI processes")
ax.plot(thr.threads, thr.median_seconds, "s--", color=CYAN, lw=2.5, label="Numba threads")
ax.set(xlabel="processes / threads", ylabel="time (s)", title="409.6 million trapezoids: MPI vs threads", xticks=thr.threads, ylim=(0, None))
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "mpi_vs_threads.png", dpi=150); plt.close(fig)

summary = strong[["n", "processes", "median_seconds", "speedup", "efficiency", "abs_error"]].round({"speedup": 2, "efficiency": 1})
summary.to_csv(RES / "strong_scaling_summary.csv", index=False)
print(impl[["implementation", "median_seconds", "speedup_vs_python"]].round(3).to_string(index=False))
print(summary.to_string(index=False))
print(weak.round(3).to_string(index=False))
print(thr.round(3).to_string(index=False))
