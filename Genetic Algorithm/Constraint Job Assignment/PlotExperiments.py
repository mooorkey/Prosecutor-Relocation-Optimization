'''
This file creates the thesis figures from the results of RunExperiments.py.
Run from this folder: python PlotExperiments.py
'''
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULT_FOLDER = Path(__file__).resolve().parent / "experiment_results"
FIGURE_FOLDER = Path(__file__).resolve().parents[2] / "thesis" / "New Results"

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
# Data size is ordered, so it uses one color from light to dark
SIZE_COLORS = {50: "#84b9f3", 100: "#338ced", 150: "#1b64be", 200: "#0e3d7e"}
FACTORS = {"crossover_rate": "Crossover rate", "mutation_rate": "Mutation rate", "elite_percentage": "Elite percentage"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False, "axes.titlesize": 11,
})


def save(figure, name):
    figure.savefig(FIGURE_FOLDER / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)
    print("saved", name)


def plot_factorial(results, column, ylabel, name):
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True, layout="constrained")
    for axis, (factor, label) in zip(axes, FACTORS.items()):
        for size, group in results.groupby("workers"):
            means = group.groupby(factor)[column].mean()
            axis.plot(means.index, means, marker="o", color=SIZE_COLORS[size], label=f"{size} workers")
        axis.set_xlabel(label)
    axes[0].set_ylabel(ylabel)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    save(figure, name)


def plot_optimum(results):
    figure, axis = plt.subplots(figsize=(6.5, 4))
    optimal = results.groupby("workers")["optimal_fitness"].mean()
    axis.plot(optimal.index, optimal, color=INK, linestyle="--", label="Optimal (exact solver)")
    for generations, color in {5000: BLUE, 1000: ORANGE}.items():
        group = results[results["generations"] == generations].groupby("workers")["best_fitness"]
        axis.plot(group.mean().index, group.mean(), marker="o", color=color, label=f"GA, {generations} generations")
        axis.fill_between(group.mean().index, group.min(), group.max(), color=color, alpha=0.15, linewidth=0)
    axis.set_xlabel("Number of workers")
    axis.set_ylabel("Fitness (average of 5 data sets)")
    axis.legend(loc="lower left")
    save(figure, "ga compared with optimal")


def plot_runtime(results):
    times = results.groupby("workers")["ga_seconds"].mean()
    figure, axis = plt.subplots(figsize=(6.5, 4))
    axis.plot(times.index, times, marker="o", color=BLUE)
    axis.set_xlabel("Number of workers")
    axis.set_ylabel("Execution time (s)")
    axis.set_ylim(bottom=0)
    save(figure, "runtime by number of workers")


def draw_convergence(axis, run):
    axis.plot(run["generation"], run["average_fitness"], color=ORANGE, linewidth=1, label="Average fitness")
    axis.plot(run["generation"], run["best_fitness"], color=BLUE, label="Best fitness in each generation")
    axis.axhline(run["optimal_fitness"].iloc[0], color=INK, linestyle="--", linewidth=1.2, label="Optimal")
    axis.set_xlabel("Generation")


def plot_convergence(results):
    small = results[results["workers"] == 13]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    for axis, elite, title in zip(axes, [0.0, 0.2], ["Without elitism", "With elitism (20%)"]):
        draw_convergence(axis, small[small["elite_percentage"] == elite])
        axis.set_title(title)
    axes[0].set_ylabel("Fitness")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    save(figure, "elitism comparison 13 workers")

    for workers in [100, 1000]:
        figure, axis = plt.subplots(figsize=(6.5, 4))
        draw_convergence(axis, results[results["workers"] == workers])
        axis.set_ylabel("Fitness")
        axis.legend(loc="lower right")
        save(figure, f"convergence {workers} workers")


if __name__ == "__main__":
    FIGURE_FOLDER.mkdir(exist_ok=True)
    factorial = pd.read_csv(RESULT_FOLDER / "factorial.csv")
    plot_factorial(factorial, "final_average_fitness", "Final average fitness", "factorial effect on fitness")
    plot_factorial(factorial, "ga_seconds", "Execution time (s)", "factorial effect on execution time")
    plot_optimum(pd.read_csv(RESULT_FOLDER / "optimum.csv"))
    plot_runtime(pd.read_csv(RESULT_FOLDER / "runtime.csv"))
    plot_convergence(pd.read_csv(RESULT_FOLDER / "convergence.csv"))
