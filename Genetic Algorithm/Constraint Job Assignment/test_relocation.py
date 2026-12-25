'''
Tests for the relocation genetic algorithm and the exact solver.
Run from this folder: python -m unittest test_relocation
'''
import contextlib
import io
import itertools
import random
import unittest

import GeneticAlgorithmOptimized as ga
from ExactSolver import solve_exact
from Individual import Job, Worker
from randomize_data import randomize_ja_data


def free_capacity(worker_datas, job_datas, assignment):
    '''Capacity left per (jobid, rank) after clearing the old jobs and applying (jobid, rank) pairs.'''
    capacity = {(job[0], rank): places for job in job_datas for rank, places in enumerate(job[3], start=1)}
    for worker in worker_datas:
        capacity[(worker[2], worker[1])] += 1
    for job_and_rank in assignment:
        capacity[job_and_rank] -= 1
    return capacity


def genes(individual):
    return [(gene.jobid, gene.rank) for gene in individual.chromosome]


def recorded_capacity(individual):
    return {(job.jobid, rank): places for job in individual.jobDatas
            for rank, places in enumerate(job.capacitylist, start=1)}


class GeneticOperatorTest(unittest.TestCase):
    def setUp(self):
        random.seed(1)
        self.workers, self.jobs = randomize_ja_data(40, 30, 30)
        ga.MAX_SCORE = len(self.workers) * 30
        ga.CHROMOSOME_SIZE = len(self.workers)
        cleared = free_capacity(self.workers, self.jobs, [])
        jobs = [Job(job[0], job[1], job[2], [cleared[(job[0], rank)] for rank in range(1, 7)]) for job in self.jobs]
        workers = [Worker(*worker) for worker in self.workers]
        for worker in workers:
            for preference in worker.scores:
                preference.eligible = True
        self.population = ga.generate_initial_population(20, workers, jobs)

    def assert_valid(self, individual):
        expected = free_capacity(self.workers, self.jobs, genes(individual))
        self.assertGreaterEqual(min(expected.values()), 0, "a job is over capacity")
        self.assertEqual(recorded_capacity(individual), expected, "recorded capacity does not match the chromosome")

    def test_crossover_keeps_capacity_valid(self):
        for _ in range(20):
            for individual in ga.crossover(self.population, 1):
                self.assert_valid(individual)

    def test_crossover_can_swap_more_than_one_gene(self):
        parents = [genes(parent) for parent in self.population]
        most_changed = 0
        for child in ga.crossover(self.population, 1):
            changed = min(sum(a != b for a, b in zip(genes(child), parent)) for parent in parents)
            most_changed = max(most_changed, changed)
        self.assertGreater(most_changed, 1)

    def test_mutation_keeps_parent_and_child_valid(self):
        for individual in ga.mutation(self.population, 1) + self.population:
            self.assert_valid(individual)


class SolverTest(unittest.TestCase):
    def test_ga_is_feasible_and_not_better_than_optimal(self):
        for seed in range(6):
            random.seed(seed)
            workers, jobs = randomize_ja_data(50, 30, 30)
            with contextlib.redirect_stdout(io.StringIO()):
                best = ga.GA(workers, jobs, 0.45, 0.8, 0.2, 10, 150, False)[0]
            with self.subTest(seed=seed):
                self.assertGreaterEqual(min(free_capacity(workers, jobs, genes(best)).values()), 0)
                self.assertLessEqual(best.objective, solve_exact(workers, jobs)[0])

    def test_exact_solver_matches_brute_force(self):
        for seed in range(10):
            random.seed(seed)
            workers, jobs = randomize_ja_data(5, 4, 4)
            for job in jobs:
                job[3] = [random.randint(0, 1) for _ in range(6)]  # tight capacity
            feasible = [sum(choice[1] for choice in choices)
                        for choices in itertools.product(*(worker[3] for worker in workers))
                        if min(free_capacity(workers, jobs, [(c[0], c[2]) for c in choices]).values()) >= 0]
            with self.subTest(seed=seed):
                if feasible:
                    objective, assignment = solve_exact(workers, jobs)
                    self.assertEqual(objective, max(feasible))
                    self.assertGreaterEqual(min(free_capacity(workers, jobs, [(a[0], a[2]) for a in assignment]).values()), 0)
                else:
                    self.assertRaises(ValueError, solve_exact, workers, jobs)


if __name__ == "__main__":
    unittest.main()
