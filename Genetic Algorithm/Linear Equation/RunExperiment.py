'''
This file runs GALoop.py many times with different seeds and saves the result as
experiment_results/linear_equation.csv. One run says little because the algorithm is random.

It also saves the average fitness of every generation of the first run (seed 0), and
draws the figure used in the thesis.

Run from this folder: python RunExperiment.py
'''
import contextlib
import csv
import io
import random
import runpy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FOLDER = Path(__file__).resolve().parent
RESULT_FOLDER = FOLDER / "experiment_results"
FIGURE = FOLDER.parents[1] / "thesis" / "New Results" / "linear equation.png"
RUNS = 1000


def run(seed):
    '''Runs GALoop.py unchanged and returns its variables.'''
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(FOLDER / "GALoop.py"), run_name="__main__")


def save(name, header, rows):
    with open(RESULT_FOLDER / name, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == "__main__":
    RESULT_FOLDER.mkdir(exist_ok=True)
    rows = []
    for seed in range(RUNS):
        result = run(seed)
        best = min(result["population"], key=lambda individual: individual.objective)
        # Checked here again instead of trusting the flag in GALoop.py
        a, b, c, d = best.chromosome
        rows.append([seed, 2 * a + 4 * b + 3 * c - 2 * d == 41, result["generation"], a, b, c, d])
        if seed == 0:
            first_run = result["result_fitness"]
    save("linear_equation.csv", ["seed", "solved", "generations", "a", "b", "c", "d"], rows)
    save("linear_equation_first_run.csv", ["generation", "average_fitness"], enumerate(first_run, start=1))

    solved = sorted(row[2] for row in rows if row[1])
    figure, axis = plt.subplots(figsize=(6.5, 4))
    axis.step(solved, [count / RUNS * 100 for count in range(1, len(solved) + 1)], where="post", color="#257de0", linewidth=2)
    axis.set_xlabel("Generation")
    axis.set_ylabel(f"Runs that found a solution (% of {RUNS:,})")
    axis.set_xlim(0, 1000)
    axis.set_ylim(0, 100)
    axis.grid(color="#e7e7e7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(FIGURE, dpi=300, bbox_inches="tight")
    print(f"{len(solved)} of {RUNS} runs solved, median generation {solved[len(solved) // 2]}, first run: {rows[0]}")
