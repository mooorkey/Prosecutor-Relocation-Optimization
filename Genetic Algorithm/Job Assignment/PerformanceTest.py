'''
This file measures the execution time of the genetic algorithm in GALoop.py
(common job assignment problem) for different input sizes and saves the plot
used in the README.

Run it from this folder: python PerformanceTest.py
'''
import contextlib
import os
import random
import runpy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import datafile

INPUT_SIZES = range(10, 101, 10)
REPEATS = 3
OUTPUT_FILE = Path(__file__).resolve().parents[2] / "docs" / "images" / "ga-job-assignment-runtime.png"


def run_galoop(size):
    # GALoop.py is a script that imports cost_matrix4, so the test data is swapped in there.
    # Costs start at 1 because GALoop.py stops early when the total cost reaches 0.
    datafile.cost_matrix4 = [[random.randint(1, 99) for _ in range(size)] for _ in range(size)]
    plt.show = lambda: None  # GALoop.py shows its own plot at the end of every run
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        result = runpy.run_path("GALoop.py", run_name="__main__")
    plt.close("all")
    return result["end"] - result["start"]


if __name__ == "__main__":
    random.seed(0)
    average_times = []
    for size in INPUT_SIZES:
        times = [run_galoop(size) for _ in range(REPEATS)]
        average_times.append(sum(times) / REPEATS)
        print(f"{size}x{size}: {average_times[-1]:.4f}s")

    plt.plot(list(INPUT_SIZES), average_times, marker="o")
    plt.title("Execution Time vs. Input Size (Genetic Algorithm)")
    plt.xlabel(f"Input Size (NxN)\nPopulation 10, 100 generations, average of {REPEATS} runs")
    plt.ylabel("Execution Time (s)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_FILE, dpi=120)
