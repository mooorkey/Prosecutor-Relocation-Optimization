# Prosecutor Relocation Optimization
This repository contains a journey of my graduation/final year project called "Prosecutor Relocation Optimization".
Basically, it is a job assignment problem but with additional constraints. 
To solve the problem, I choose 2 popular optimization algorithms including "Branch and Bound" and "Genetic Algorithm" to study, compare, and optimize.

This is my Bachelor thesis in Computer Engineering at King Mongkut's University of Technology North Bangkok (KMUTNB), advised by Asst. Prof. Dr. Phongsak Keeratiwintakorn. The thesis documents (in Thai), poster and result images are in [thesis/](thesis/README.md).

### Contents
- [Job assignment problem](#job-assignment-problem)
- [Prosecutor Relocation Problem](#prosecutor-relocation-problemconstraint-job-assignment-problem)
- [Runtime Optimization](#runtime-optimization)
- [Factorial Experiment](#factorial-experiment)
- [Conclusion](#conclusion)
- [Known limitations](#known-limitations)
- [Exact solution](#exact-solution)
- [Repository structure](#repository-structure)
- [How to run](#how-to-run)
- [References](#references)

# Job assignment problem
### Problem Definition
The job assignment problem involves assigning a set of tasks or jobs to a set of agents such that to total cost of assignments is minimized while satisfying certain constraints. 
### Cost Matrix
The cost matrix is a key component in this problem. It determines the cost associated with assigning each worker to each job

<p align="center">
  <img width="302" alt="image" src="https://github.com/user-attachments/assets/a84d9ba4-fc00-40a1-bfc7-08ae1f0a2740">
</p>
<p align="center">
	<em>Cost Matrix</em>
</p>

In the above matrix:
- Rows represent workers
- Columns represent jobs
- Each cell **(n, m)** represents the cost of assigning worker **n** to job **m**

### Example
```
cost_matrix4 = [
    [9, 2, 7, 8], 
    [6, 4, 3, 7], 
    [5, 8, 1, 8], 
    [7, 6, 9, 4]  
]
```
#### For the cost matrix above
- The cost of assigning **Worker 0** to **Job 0** is **9**.
- The cost of assigning **Worker 1** to **Job 2** is **3**.

#### Constraints:
1. One Job per Worker: Each worker can be assigned to only one job.
2. One Worker per Job: Each job must be assigned to exactly one worker.
#### Objective: 
Find the optimal assignment of workers to jobs that minimizes the total cost while satisfying the constraints above.


### Methods
#### Branch and Bound
Branch and Bound is a method for solving optimization problems by exploring feasible solutions. it divides the problem into smaller subproblems and uses bounding techniques to cut the branches that cannot provide an optimal solution.

<p align='center'>
  <img width="500" alt="image" src="https://github.com/user-attachments/assets/1d7454f7-b55b-4519-92b9-5d9d37fcd24b">
</p>
<p align="center">
	<em>Branch and Bound Procedure</em>
</p>

- **Approach:** Explores all possible assignments but eliminates suboptimal solutions to reduce computation, resulting in reduced execution time.
- **Limitation:** Due to its nature, it is most likely a semi-brute-force approach. It can be inefficient for large-scale problems.
- **Result:** Proved inefficient for large-scale problems with a high number of workers and jobs because the execution time or time complexity grows exponentially with the size of the problem.
<p align="center">
  <img width="388" alt="image" src="https://github.com/user-attachments/assets/95634c7c-5902-4837-b436-95f7984e4acf">
</p>
<p align="center">
	<em>Branch and Bound Time Complexity</em>
</p>



#### Genetic Algorithm
The genetic algorithm is an evolutionary optimization technique inspired by natural selection. It evolves a population of candidate solutions over generations to find an optimal or in most cases near-optimal solution.
<p align='center'>
  <img width="388" alt="image" src="https://github.com/user-attachments/assets/b2ed2744-a450-40f8-b5e8-60b57db575c4">
</p>
<p align="center">
	<em>Genetic Algorithm Procedure</em>
</p>

- **Approach:** The picture above shows the main cycle of the Genetic Algorithm including 
  - Initial Population: The algorithm begins with a randomly generated set of assignments.
  - Selection: Each assignment is evaluated based on its fitness, and the best-performing assignments are selected. In this case, **Roulette Wheel Selection** is used, where individuals are selected probabilistically based on their fitness.
  - Crossover: Selected assignments are combined to produce new candidates. **PMX (Partially Mapped Crossover)** is used, where two crossover points are chosen, and segments between these points are exchanged between parent solutions while preserving the relative ordering and position of genes.
  - Mutation: Random changes are applied to some assignments to introduce diversity and expand the solution space. **Swap Mutation** is used to prevent gene duplication within chromosomes, which could violate the constraint. In Swap Mutation, two genes are randomly selected and swapped to maintain valid assignments.
  - Iteration: This process of selection, crossover, and mutation is repeated over multiple generations until a termination condition is met, such as a maximum number of generations or achieving a satisfactory solution.
- **Result:** The Genetic Algorithm is effective for exploring a large solution space and can efficiently find good solutions. 

On a 5x5 problem, the best solution of each generation can be lost when elitism is not used. With elitism, the best solution is kept once it is found. Both runs reach the optimal cost of 9.
<p align="center">
  <img width="450" alt="5x5 without elitism" src="thesis/Job%20Assignment/JA5x5VerifiedNonElite100.png">
</p>
<p align="center">
	<em>5x5 without elitism</em>
</p>
<p align="center">
  <img width="450" alt="5x5 with elitism" src="thesis/Job%20Assignment/JA5x5VerifiedElite100.png">
</p>
<p align="center">
	<em>5x5 with elitism</em>
</p>

The execution time grows far more slowly than Branch and Bound. A 100x100 problem takes about 0.3 seconds for 100 generations.
<p align="center">
  <img width="600" alt="Genetic Algorithm Execution Time vs. Input Size" src="docs/images/ga-job-assignment-runtime.png">
</p>
<p align="center">
	<em>Genetic Algorithm Execution Time vs. Input Size</em>
</p>

A fast run does not guarantee an optimal solution. On the 100x100 `assign100` data set, the best cost found in 100,000 generations was 488, while the optimal cost is 305.
<p align="center">
  <img width="450" alt="Genetic Algorithm on the 100x100 data set" src="thesis/Job%20Assignment/JAtestWithDataset.png">
</p>
<p align="center">
	<em>Genetic Algorithm on the 100x100 data set</em>
</p>

# Prosecutor Relocation Problem(Constraint Job Assignment Problem)
### Problem Definition
The prosecutor relocation problem involves assigning jobs to workers(prosecutors) while maximizing the satisfaction/appraisal score and maintaining the satisfaction of capacity constraint. Each worker has their own list of job preferences. Each job has their own rank and each rank has thier capacity that must not be exceeded.
### Prosecutor Relocation's Cost Matrix
```
### The data
worker_datas = [
        # PriorityNo, Rank, Job
        [1, 5, 1, [ # worker 1
            # JobId, Score, JobRank
            [2, 30, 5],
            [3, 29, 5],
            [4, 28, 5]
        ], 0], # Relocation Type 1 -> Promotion, 0 -> Relocation
        [2, 5, 1, [ # worker 2
            [2, 30, 6],
            [3, 29, 6],
            [4, 28, 6]
        ], 1],
etc...
```
The code above is what the cost matrix of prosecutor relocation problem look like and structured as follows:
- Priority Number: Indicate which worker should be assigned to a job first(1 is highest).
- Rank: The current rank of the worker(maximum rank of 6).
- Job: The jobId of worker current job.
- Job Preferences List: Each worker can choose up to 30 different job to relocate.
  - JobId: jobId of preferred job.
  - Score: Appraisal/Satisfaction score(maximum score of 30).
  - JobRank: The required rank of preferred job(maximum rank of 6).
- Relocation Type: 0 for Normal Relocation, 1 for Promotion. We have to assign job to worker who's promoting first(assign to worker relocType 1 before 0).
```
job_datas = [ 
#  jobId, Name, Pos, [rank 1 ------------>6]
    [1, "Job1", "Pos1", [6, 5, 4, 1, 2, 1]],
    [2, "Job2", "Pos2", [1, 2, 3, 69, 5, 6]],
    [3, "Job3", "Pos3", [1, 0, 1, 1, 0, 1]],
    [4, "Job4", "Pos4", [1, 1, 0, 1, 0, 0]],
    [5, "Job5", "Pos5", [0, 1, 0, 1, 1, 0]],
    [6, "Job6", "Pos6", [1, 1, 1, 0, 0, 1]],
    [7, "Job7", "Pos7", [0, 0, 1, 1, 1, 0]],
    [8, "Job8", "Pos8", [1, 1, 0, 0, 1, 1]],
    [9, "Job9", "Pos9", [1, 1, 1, 1, 0, 0]],
    [10, "Job10", "Pos10", [0, 1, 1, 0, 0, 1]],
    [11, "Job11", "Pos11", [1, 0, 1, 0, 1, 1]],
    [12, "Job12", "Pos12", [0, 0, 0, 0, 0, 0]],
    [13, "Job13", "Pos13", [0, 0, 0, 0, 0, 0]]
]
```
The job_data list is the matrix that indicate the capacities of each job and structured as follows:
- jobId: Id of the job.
- Name: The name of the job.
- Pos: The position name of the job.
- Capacity List: The number of capacity for each started from rank 1 up to rank 6. for example: ```[1, "Job1", "Pos1", [6, 5, 4, 1, 2, 1]]```, the job with jobId 1 has the name "Job1" and position name "Pos1"
  - rank 1 of this job has capacity of 6 or 6 available.
  - rank 2 of this job has capacity of 5 or 5 available.
  - rank 6 of this job has capacity of 1 or 1 available.
### Methods
#### Branch and Bound
The implemented version of Branch and Bound algorithm for solving prosecutor relocation problem is as followed:
<p align='center'>
	<img width="500" alt="image" src="https://github.com/user-attachments/assets/48722bac-1481-4308-ac34-2d092bf22cd2">
</p>
<p align="center">
	<em>Implemented Branch and Bound for Prosecutor Relocation Problem</em>
</p>

- **Approach:** In order to solve the prosecutor relocation problem, one of the constraints is the capacity, so we need to know exactly how much capacity we have left for each job. The process of "clearing slot" is doing by +1 capacity in job_data for each worker job before relocation. By doing "clearing slot" process we know the exact capacity number, now we have to assign worker to their preferred job by exploring their job preferences list, skipping any preferred job that violates the constraint and reducing the capacity of job in job_data once it is assigned.
- **Limitation:** Similar to the normal one, with the larger data set, it may lead to longer processing time.
- **Result:** Proved inefficient for large-scale problems. Time complexity grows exponentially.
- **Measured time:** With 5 preferences per worker, there are up to 5<sup>n</sup> combinations to explore for n workers. Each extra worker makes it about 5 to 6 times slower.

| Workers | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|
| Time (s) | 0.12 | 0.66 | 4.09 | 22.5 | 125.9 | 691.7 | 3868.1 |

<p align="center">
  <img width="600" alt="Branch and Bound Execution Time vs. Input Size" src="docs/images/bnb-relocation-runtime.png">
</p>
<p align="center">
	<em>Branch and Bound Execution Time vs. Input Size</em>
</p>

#### Genetic Algorithm
The process that's being added to the loop is keeping elitism. This process preserved the best x% of population and directly propagate to next generation to maintain high quality solution.  
[References](https://www.baeldung.com/cs/elitism-in-evolutionary-algorithms)
<p align='center'>
	<img width="388" alt="image" src="https://github.com/user-attachments/assets/a1b0111b-39d0-45df-ac7b-290edf781683">
</p>
<p align="center">
	<em>Genetic Algorithm for Prosecutor Relocation Problem</em>
</p>

The crossover and mutation are also different from the normal job assignment problem, because several workers can share a job as long as its capacity allows:
- **Crossover:** Two crossover points are chosen and the genes between them are considered for swapping between the parents, subject to a capacity check. PMX is not needed because a job may appear more than once.
- **Mutation:** One random worker is moved to another job from their preferences list that still has capacity.

#### Fitness Evaluation
The fitness value can be calculated by using the objective divided by the maximum possible score that the assignment can be. For example, if we have 13 workers and each worker can choose up to 30 jobs/positions which means the maximum satisfaction score of each worker is 30, the maximum score for the assignment would be 13*30 which is 390 and if the assignment has an objective of 390 this means we have fitness value of 390/390 or 1.0 and that's the best possible case the assignment could be.
```
def fitness_function(individual :Individual) -> tuple[int, float]:
    objective = 0
    for gene in individual.chromosome:
        objective += gene.score
    # fitness = 1 - (1/objective) 
    global MAX_SCORE
    fitness = (objective) / MAX_SCORE
    individual.objective = objective
    individual.fitness = fitness

    return objective, fitness
```
#### Result
Without elitism, the best chromosome of a generation can be lost in the next one. With 13 workers, the run without elitism never reached the optimal fitness of 0.987 (its best was 0.956). With 20% elitism it reached the optimum in generation 83 and kept it.
<p align="center">
  <img width="900" alt="Without and with elitism, 13 workers" src="thesis/New%20Results/elitism%20comparison%2013%20workers.png">
</p>
<p align="center">
	<em>Without and with elitism, 13 workers</em>
</p>

With 100 workers, the best fitness reached 0.993 in generation 7,483, which is the optimal solution.
<p align="center">
  <img width="600" alt="100 workers, 10,000 generations" src="thesis/New%20Results/convergence%20100%20workers.png">
</p>
<p align="center">
	<em>100 workers, 10,000 generations</em>
</p>

With 1000 workers, 2,000 generations only reached a fitness of 0.791, while the optimum is 0.981. The fitness was still increasing, so larger problems need more generations.
<p align="center">
  <img width="600" alt="1000 workers, 2,000 generations" src="thesis/New%20Results/convergence%201000%20workers.png">
</p>
<p align="center">
	<em>1000 workers, 2,000 generations</em>
</p>

#### Compared with the optimal solution
The optimal solution comes from the [exact solver](#exact-solution). Each value is the average of 5 random data sets. No solution exceeded the capacity of a job.

| Workers | Optimal fitness | GA, 1,000 generations | Gap | GA, 5,000 generations | Gap |
|---|---|---|---|---|---|
| 25 | 0.9941 | 0.9915 | 0.27% | 0.9941 | 0.00% |
| 50 | 0.9975 | 0.9832 | 1.43% | 0.9975 | 0.00% |
| 100 | 0.9955 | 0.9555 | 4.02% | 0.9945 | 0.09% |
| 200 | 0.9953 | 0.9097 | 8.61% | 0.9860 | 0.94% |
| 300 | 0.9932 | 0.8661 | 12.80% | 0.9755 | 1.79% |
| 500 | 0.9910 | 0.7971 | 19.57% | 0.9519 | 3.95% |

<p align="center">
  <img width="600" alt="Genetic algorithm compared with the optimal solution" src="thesis/New%20Results/ga%20compared%20with%20optimal.png">
</p>
<p align="center">
	<em>Genetic algorithm compared with the optimal solution</em>
</p>

# Runtime Optimization
<p align='center'>
	<img width="1040" alt="image" src="https://github.com/user-attachments/assets/dddc787e-b851-4c27-a681-229233a9ee3f">
</p>
<p align="center">
	<em>Genetic Algorithm Runtime</em>
</p>
This is the runtime of the first accomplished genetic algorithm. With the total of 100 workers, 50 jobs and 30 preferences size 
<p align='center'>
	<img width="1343" alt="image" src="https://github.com/user-attachments/assets/45c6139e-ea6c-4d6d-9782-520944584a31">
</p>
<p align="center">
	<em>Runtime Analysis</em>
</p>

This is the result from profiling tool(cProfile) to analyze the execution time. As you can see most of the execution time lies the "deepcopy" function from "copy" module. So what does the deepcopy do? Basically, in order the perform each operation of genetic algorithm like crossover or mutation. Most of the time we create a copy of the object, So as this project is written in python and we are using list. There is a thing called mutable object when you create a copy of object like ```a=b``` it did not create a copy of object but instead it is referring. For more example:
```
a = [1 ,2 ,3, 4, 5, 6]
b = a
b[0] = -1
print(a, b)
```
```
Output: [-1, 2, 3, 4, 5, 6] [-1, 2, 3, 4, 5, 6]
```
As you can see when we create our b list we are referring it to object a, when we editing our b list it modified our reference too and we don't want that to happen. So this is when the deepcopy come in handy.
```
import copy
a = [1 ,2 ,3, 4, 5, 6]
b = copy.deepcopy(a)
b[0] = -1
print(a, b)
```
```
Output: [1, 2, 3, 4, 5, 6] [-1, 2, 3, 4, 5, 6]
```
I've created a little function to look inside their addresses.
```
def addr(item: any):
    return hex(id(item))    
def plist(list: list) -> None:
    print(f'list : {addr(list)}')
    for index, element in enumerate(list):
        print(f'\telement {index}: {element}->{addr(element)}')
    print()
```
if we take a look at the addresses of object a, b(not using deepcopy) and b(using deepcopy)
```
a = [1 ,2 ,3, 4, 5, 6]
b = a
b[0] = -1
print(a, b)
plist(a)
plist(b)
```
```
Output:
[-1, 2, 3, 4, 5, 6] [-1, 2, 3, 4, 5, 6]
list : 0x1108b11c0
	element 0: -1->0x10a2c8d68
	element 1: 2->0x10a2c8dc8
	element 2: 3->0x10a2c8de8
	element 3: 4->0x10a2c8e08
	element 4: 5->0x10a2c8e28
	element 5: 6->0x10a2c8e48

list : 0x1108b11c0
	element 0: -1->0x10a2c8d68
	element 1: 2->0x10a2c8dc8
	element 2: 3->0x10a2c8de8
	element 3: 4->0x10a2c8e08
	element 4: 5->0x10a2c8e28
	element 5: 6->0x10a2c8e48
```
As you can see they are the same object. But if we use deepcopy.
```
import copy
a = [1 ,2 ,3, 4, 5, 6]
b = copy.deepcopy(a)
b[0] = -1
b[1] = 99
print(a, b)
plist(a)
plist(b)
```
```
Output:
[1, 2, 3, 4, 5, 6] [-1, 99, 3, 4, 5, 6]
list : 0x11089c8c0
	element 0: 1->0x10a2c8da8
	element 1: 2->0x10a2c8dc8
	element 2: 3->0x10a2c8de8
	element 3: 4->0x10a2c8e08
	element 4: 5->0x10a2c8e28
	element 5: 6->0x10a2c8e48

list : 0x110896540
	element 0: -1->0x10a2c8d68
	element 1: 99->0x10a2c99e8
	element 2: 3->0x10a2c8de8
	element 3: 4->0x10a2c8e08
	element 4: 5->0x10a2c8e28
	element 5: 6->0x10a2c8e48
```
The deepcopy method create new list object and put the element inside it, So when we edit the element the original one is not affected. Now we know how to prevent mutable object. With a little more of research I found other way to create a new object instead of using the deepcopy, we are using list comprehension.
```
c = [i for i in a]
c[0] = -1
plist(a)
plist(c)
```
```
list : 0x11089c8c0
	element 0: 1->0x10a2c8da8
	element 1: 2->0x10a2c8dc8
	element 2: 3->0x10a2c8de8
	element 3: 4->0x10a2c8e08
	element 4: 5->0x10a2c8e28
	element 5: 6->0x10a2c8e48

list : 0x11089ee40
	element 0: -1->0x10a2c8d68
	element 1: 2->0x10a2c8dc8
	element 2: 3->0x10a2c8de8
	element 3: 4->0x10a2c8e08
	element 4: 5->0x10a2c8e28
	element 5: 6->0x10a2c8e48
```
As you can see this approach has the same result as the deepcopy, So let's make a use of it.
<p align='center'>
	<img width="1033" alt="image" src="https://github.com/user-attachments/assets/b6804d95-4e8d-403d-83b0-17b14701e79a">
</p>
<p align="center">
	<em>Optimized Runtime</em>
</p>

The execution time at 100 workers, with the same test parameters (50 jobs, 30 preferences, population of 10, 500 generations), was reduced in two steps:

| Version | Time at 100 workers | Speedup |
|---|---|---|
| `deepcopy` | ~917 s | 1x |
| [First list comprehension version](thesis/Constraint%20Ja/project%20list%20comprehension%20500.png) | ~19.6 s | ~47x |
| Optimized version | ~2.7 s | **~340x** |
| Current version, after the crossover fix | 0.43 s | |

The first three runs may not all have been made on the same computer, so the speedup is approximate. The current version was measured later on another setup and copies each parent once per crossover instead of once per gene.

# Factorial Experiment
The genetic algorithm has parameters that must be chosen. This experiment measures how much each of them affects the fitness and the execution time.

### Setup
| Factor | Levels |
|---|---|
| Crossover rate | 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 |
| Mutation rate | 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 |
| Elite percentage | 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 |
| Data size (workers = jobs) | 50, 100, 150, 200 |

Every combination was run on 3 random data sets, 2,592 runs in total, with a population of 10, 1000 generations and 30 preferences per worker. The final fitness is the average fitness of the last generation. The results are in [experiment_results](Genetic%20Algorithm/Constraint%20Job%20Assignment/experiment_results).

### Effect on fitness
<p align="center">
  <img width="900" alt="Factorial Effect on Fitness" src="thesis/New%20Results/factorial%20effect%20on%20fitness.png">
</p>
<p align="center">
	<em>Factorial Effect on Fitness</em>
</p>

### Effect on execution time
<p align="center">
  <img width="900" alt="Factorial Effect on Execution Time" src="thesis/New%20Results/factorial%20effect%20on%20execution%20time.png">
</p>
<p align="center">
	<em>Factorial Effect on Execution Time</em>
</p>

### Result
Averages over all runs, when each factor goes from 0.3 to 0.8:

| Factor | Fitness | Execution time |
|---|---|---|
| Crossover rate | 0.891 → 0.903 | 1.73 s → 3.12 s |
| Mutation rate | 0.876 → 0.911 | 1.63 s → 2.81 s |
| Elite percentage | 0.925 → 0.839 | 3.67 s → 0.92 s |

- **Crossover rate** improves the fitness a little, but makes the algorithm slower.
- **Mutation rate** improves the fitness more, and matters more as the data size grows. It also takes more time.
- **Elite percentage** is a trade-off. Keeping more elites is faster, but the fitness drops because fewer new solutions are created.
- **Data size** has the largest effect. The average fitness drops from 0.959 at 50 workers to 0.841 at 200 workers with the same number of generations.

The best average fitness came from a crossover rate of 0.8, a mutation rate of 0.8 and an elite percentage of 0.3. All three are at the edge of the tested range, so better values may lie outside it.

# Conclusion
- **Branch and Bound** finds the optimal solution, but the execution time grows exponentially. In the relocation problem, 11 workers with 5 preferences already took more than an hour.
- **Genetic Algorithm** handles hundreds of workers and can be stopped at any time, but it does not guarantee the optimal solution. The quality depends on the number of generations and the parameters.
- **The exact solver** is better and faster than the genetic algorithm when job capacity is the only constraint: about 0.5 seconds for 500 workers.
- Replacing `deepcopy` with list comprehension had a much larger effect on the execution time than any of the parameters.

# Known limitations
- **Older results:** The Branch and Bound runtimes, the normal job assignment results and the first three runtimes in [Runtime Optimization](#runtime-optimization) were recorded during development, possibly on another computer. The relocation results from before the crossover fix are kept in [original-2025](original-2025/README.md).
- **Population size:** Every experiment uses a population of 10.
- **Branch and Bound for the relocation problem:** It does not cut branches using a bound yet, so it explores every feasible combination.
- **Assignment order:** Promotion type and seniority are part of the data, but the algorithms in this repository do not use them yet.
- **Data:** All experiments use randomly generated data, not real prosecutor data.

# Exact solution
[ExactSolver.py](Genetic%20Algorithm/Constraint%20Job%20Assignment/ExactSolver.py) finds the optimal solution of the relocation problem, to show how close the genetic algorithm gets. Each free place in a job is treated as one slot, which turns the problem into a normal job assignment problem that `scipy` can solve exactly. Like the genetic algorithm, it does not use the promotion type or the seniority.

# Repository structure
| Folder | Content |
|---|---|
| [Branch and Bound/Job Assignment Problem](Branch%20and%20Bound/Job%20Assignment%20Problem) | Branch and Bound for the normal job assignment problem |
| [Branch and Bound/Constraint Job Assignment Problem](Branch%20and%20Bound/Constraint%20Job%20Assignment%20Problem) | Branch and Bound for the relocation problem |
| [Genetic Algorithm/Linear Equation](Genetic%20Algorithm/Linear%20Equation) | First study of the genetic algorithm, solving `2a+4b+3c-2d=41` |
| [Genetic Algorithm/Job Assignment](Genetic%20Algorithm/Job%20Assignment) | Genetic algorithm for the normal job assignment problem |
| [Genetic Algorithm/Constraint Job Assignment](Genetic%20Algorithm/Constraint%20Job%20Assignment) | Genetic algorithm for the relocation problem and the factorial experiment |
| [thesis](thesis/README.md) | Thesis documents, poster and result images |
| [original-2025](original-2025/README.md) | The original version of this project, kept unchanged |

The original working repositories are [ProjectI](https://github.com/mooorkey/ProjectI) (Branch and Bound) and [Project-II](https://github.com/mooorkey/Project-II) (Genetic Algorithm).

# How to run
The scripts need Python 3.10 or newer. The factorial experiment notebook needs Python 3.12 or newer.
```
pip install numpy scipy matplotlib pandas notebook
```
Run each script from its own folder:
```
cd "Branch and Bound/Job Assignment Problem"
python BranchAndBound.py
```
```
cd "Genetic Algorithm/Job Assignment"
python GALoop.py            # solve the example and plot each generation
python PerformanceTest.py   # execution time vs. input size
```
```
cd "Genetic Algorithm/Constraint Job Assignment"
python PerformanceTest.py   # runs 1 to 100 workers, takes several minutes
python RunExperiments.py    # factorial, optimum, convergence, runtime and plan experiments, takes a long time
python PlotExperiments.py   # figures in thesis/New Results
python -m unittest test_relocation   # tests for the genetic algorithm and the exact solver
```

# References
1. K. Phalapanyakoon, "Route Planning of Heterogeneous Unmanned Aerial Vehicles with Recharging under Mission Time and Carrying Payload Constraints", Ph.D. thesis, King Mongkut's University of Technology Thonburi, 2022.
2. [Elitism in Evolutionary Algorithms](https://www.baeldung.com/cs/elitism-in-evolutionary-algorithms), Baeldung.
