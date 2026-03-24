import numpy as np
import time


def RTHA(population, fobj, lb, ub, max_iter):
    # Red-Tailed Hawk Algorithm (RTHA)
    population_size, dim = population.shape
    cg_curve = np.zeros(max_iter)

    fitness = fobj(population[:])
    best_fitness = np.min(fitness)
    best_idx = np.argmin(fitness)
    best_solution = population[best_idx, :]
    best_fitness = fitness[best_idx]

    # Main loop
    start_time = time.time()
    for iter in range(max_iter):
        # Update position of each hawk
        for i in range(population_size):
            # Calculate new position based on hawk's current position and the best solution
            new_position = population[i, :] + np.random.rand() * (best_solution - population[i, :]) + \
                           np.random.randn() * (np.random.rand() * (ub - lb) / (iter + 1))

            # Ensure the new position is within bounds
            new_position = np.clip(new_position, lb, ub)

            # Evaluate fitness of the new position
            new_fitness = fobj(new_position)

            # Update position and fitness if the new position is better
            if new_fitness[i] < fitness[i]:
                population = new_position
                fitness = new_fitness

            # Update best solution if the new position is the best found so far
            if new_fitness[i] < best_fitness:
                best_solution = new_position
                best_fitness = new_fitness[i]

    elapsed_time = time.time() - start_time
    best_fitness = cg_curve[-1]

    return best_solution, cg_curve, best_fitness, elapsed_time

