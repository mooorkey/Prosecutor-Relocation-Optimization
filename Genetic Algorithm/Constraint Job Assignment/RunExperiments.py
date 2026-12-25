'''
This file runs the experiments for the relocation genetic algorithm and saves the
raw results as CSV files in the experiment_results folder. PlotExperiments.py
creates the figures from those files.

Run from this folder:
    python RunExperiments.py            # all experiments
    python RunExperiments.py factorial  # only one: factorial, optimum, convergence, runtime or plan
'''
import contextlib
import csv
import io
import itertools
import platform
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from DataFile import job_datas, worker_datas
from ExactSolver import solve_exact
from GeneticAlgorithmOptimized import GA
from randomize_data import randomize_ja_data

RESULT_FOLDER = Path(__file__).resolve().parent / "experiment_results"
PROCESSES = 6
POPULATION = 10
PREFERENCES = 30
MAX_SCORE_PER_WORKER = 30


def make_data(workers, data_seed, jobs=None):
    # The preferences use job 1 to 30, so there must be at least 30 jobs
    random.seed(data_seed)
    return randomize_ja_data(workers, jobs or max(workers, PREFERENCES), PREFERENCES)


def run_ga(data, crossover, mutation, elite, generations, seed):
    random.seed(seed)
    start = perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        best, average_fitness, _, best_in_generation, _ = GA(*data, crossover, mutation, elite, POPULATION, generations, False)
    return best, average_fitness, best_in_generation, perf_counter() - start


def is_over_capacity(best, data):
    workers, jobs = data
    capacity = {(job[0], rank): places for job in jobs for rank, places in enumerate(job[3], start=1)}
    for worker in workers:
        capacity[(worker[2], worker[1])] += 1
    for gene in best.chromosome:
        capacity[(gene.jobid, gene.rank)] -= 1
    return min(capacity.values()) < 0


def solve_run(config):
    '''One GA run together with the optimal fitness of the same data.'''
    data = make_data(config["workers"], config["data_seed"])
    best, average_fitness, _, seconds = run_ga(data, config["crossover_rate"], config["mutation_rate"],
                                               config["elite_percentage"], config["generations"], config["data_seed"])
    start = perf_counter()
    optimal_objective, _ = solve_exact(*data)
    exact_seconds = perf_counter() - start
    return {**config, "best_fitness": best.fitness, "final_average_fitness": average_fitness[-1],
            "optimal_fitness": optimal_objective / (config["workers"] * MAX_SCORE_PER_WORKER),
            "ga_seconds": seconds, "exact_seconds": exact_seconds, "over_capacity": is_over_capacity(best, data)}


def convergence_run(config):
    if config["workers"] == len(worker_datas):
        data = (worker_datas, job_datas)  # the small example from DataFile.py
    else:
        data = make_data(config["workers"], 0)
    _, average_fitness, best_in_generation, _ = run_ga(data, 0.8, 0.8, config["elite_percentage"], config["generations"], 0)
    optimal_fitness = solve_exact(*data)[0] / (config["workers"] * MAX_SCORE_PER_WORKER)
    return [{**config, "generation": generation, "average_fitness": average, "best_fitness": best, "optimal_fitness": optimal_fitness}
            for generation, (average, best) in enumerate(zip(average_fitness, best_in_generation), start=1)]


def save(name, rows):
    with open(RESULT_FOLDER / f"{name}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {name}.csv ({len(rows)} rows)", flush=True)


def run_parallel(function, configs):
    results = []
    with ProcessPoolExecutor(PROCESSES) as pool:
        for result in pool.map(function, configs):
            results.append(result)
            if len(results) % 200 == 0:
                print(f"{len(results)}/{len(configs)}", flush=True)
    return results


def factorial():
    levels = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    # Every parameter combination is tested on the same 3 data sets per size
    configs = [dict(workers=workers, crossover_rate=crossover, mutation_rate=mutation, elite_percentage=elite,
                    generations=1000, data_seed=data_seed)
               for data_seed, workers, crossover, mutation, elite
               in itertools.product(range(3), [50, 100, 150, 200], levels, levels, levels)]
    save("factorial", run_parallel(solve_run, configs))


def optimum():
    configs = [dict(workers=workers, crossover_rate=0.8, mutation_rate=0.8, elite_percentage=0.3,
                    generations=generations, data_seed=data_seed)
               for generations, workers, data_seed
               in itertools.product([1000, 5000], [25, 50, 100, 200, 300, 500], range(5))]
    save("optimum", run_parallel(solve_run, configs))


def convergence():
    configs = [dict(workers=13, elite_percentage=0.0, generations=500),
               dict(workers=13, elite_percentage=0.2, generations=500),
               dict(workers=100, elite_percentage=0.3, generations=10000),
               dict(workers=1000, elite_percentage=0.3, generations=2000)]
    save("convergence", [row for rows in run_parallel(convergence_run, configs) for row in rows])


def runtime():
    # Runs one at a time so the measured time is not affected by other runs.
    # Same parameters as the runtime test of the original version.
    rows = []
    for workers in [1, *range(5, 101, 5)]:
        for data_seed in range(3):
            data = make_data(workers, data_seed, jobs=50)
            rows.append(dict(workers=workers, data_seed=data_seed, ga_seconds=run_ga(data, 0.45, 0.4, 0.2, 500, data_seed)[3]))
    save("runtime", rows)


def plan():
    # The relocation plan of the 13 worker example, from the same run as the convergence experiment with elitism
    data = (worker_datas, job_datas)
    best, *_ = run_ga(data, 0.8, 0.8, 0.2, 500, 0)
    if is_over_capacity(best, data):
        raise ValueError("The plan is over capacity")
    rows = []
    for worker, gene in zip(worker_datas, best.chromosome):
        choice = worker[3].index([gene.jobid, gene.score, gene.rank]) + 1
        rows.append(dict(worker=worker[0], current_job=worker[2], current_rank=worker[1], new_job=gene.jobid,
                         new_rank=gene.rank, choice=choice, score=gene.score, plan_fitness=best.fitness))
    save("plan", rows)


EXPERIMENTS = {"runtime": runtime, "plan": plan, "convergence": convergence, "optimum": optimum, "factorial": factorial}

if __name__ == "__main__":
    RESULT_FOLDER.mkdir(exist_ok=True)
    print(f"Python {platform.python_version()}, {platform.processor()}", flush=True)
    for name in sys.argv[1:] or EXPERIMENTS:
        start = perf_counter()
        EXPERIMENTS[name]()
        print(f"{name} finished in {perf_counter() - start:.0f}s", flush=True)
