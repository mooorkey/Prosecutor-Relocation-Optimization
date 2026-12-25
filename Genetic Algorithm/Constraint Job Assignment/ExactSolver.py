'''
This file finds the optimal solution of the prosecutor relocation problem.
It is used as a baseline to see how close the genetic algorithm gets.

Each free place in a job is treated as one slot, which turns the problem into
a normal job assignment problem (one worker per slot) that scipy can solve exactly.
Like the genetic algorithm, it does not use the promotion type or the seniority.
'''
import numpy as np
from scipy.optimize import linear_sum_assignment

# Must be lower than any possible total score, so a job outside the
# preferences list is only chosen when there is no feasible solution
NOT_ALLOWED = -10**6


def solve_exact(worker_datas, job_datas):
    '''Returns (objective, assignment), where assignment[i] is the [jobid, score, rank] of worker i.'''
    # Clearing slot: every worker leaves their current job before the relocation
    capacity = {(job[0], rank): places for job in job_datas for rank, places in enumerate(job[3], start=1)}
    for _, current_rank, current_job, _, _ in worker_datas:
        capacity[(current_job, current_rank)] += 1

    slots = []
    for job_and_rank, places in capacity.items():
        # More slots than workers would never be used
        slots.extend([job_and_rank] * min(places, len(worker_datas)))

    scores = np.full((len(worker_datas), len(slots)), NOT_ALLOWED)
    for worker_index, worker in enumerate(worker_datas):
        preferences = {(jobid, rank): score for jobid, score, rank in worker[3]}
        for slot_index, job_and_rank in enumerate(slots):
            if job_and_rank in preferences:
                scores[worker_index, slot_index] = preferences[job_and_rank]

    worker_indexes, slot_indexes = linear_sum_assignment(scores, maximize=True)
    chosen_scores = scores[worker_indexes, slot_indexes]
    if len(worker_indexes) < len(worker_datas) or NOT_ALLOWED in chosen_scores:
        raise ValueError("No solution gives every worker a job from their preferences list")

    assignment = [[slots[slot][0], int(score), slots[slot][1]] for slot, score in zip(slot_indexes, chosen_scores)]
    return int(chosen_scores.sum()), assignment
