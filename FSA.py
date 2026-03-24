import numpy as np
import time


def update_position_eq2(x, best, rand_val):
    new_pos = x + rand_val * (best - x)
    return new_pos


def update_position_eq3(x, best, rand_val):
    new_pos = x + rand_val * (best - x)
    return new_pos


def FSA(population, fitness_function, lb, ub, max_iter):
    # Flamingo Search Algorithm (FSA)
    pop_size, dim = population.shape
    mp_ratio = 0.3

    fitness = fitness_function(population.flatten())
    best_fitness = np.min(fitness)
    best_idx = np.argmin(fitness)
    best_individual = population[best_idx, :]
    convergence = np.zeros(max_iter)
    start_time = time.time()

    for t in range(max_iter):
        rand_val = np.random.rand()
        mp1 = int(mp_ratio * pop_size)
        mp2 = int(rand_val * mp1 * (1 - mp_ratio))
        mp3 = pop_size - mp1 - mp2

        # Update positions for the first group
        for i in range(mp1):
            for j in range(dim):
                population[i, j] = update_position_eq3(population[i, j], best_individual[j], np.random.rand())

        # Update positions for the second group
        for i in range(mp1, mp1 + mp2):
            for j in range(dim):
                population[i, j] = update_position_eq2(population[i, j], best_individual[j], np.random.rand())

        # Update positions for the third group
        for i in range(mp1 + mp2, pop_size):
            for j in range(dim):
                population[i, j] = update_position_eq3(population[i, j], best_individual[j], np.random.rand())

        # Boundary detection
        population = np.clip(population, lb, ub)

        # Calculate new fitness values and find the best individual
        fitness = fitness_function(population)
        current_best_fitness = np.min(fitness)
        best_idx = np.argmin(fitness)
        if current_best_fitness < best_fitness:
            best_fitness = current_best_fitness
            best_individual = population[best_idx, :]
        convergence[t] = best_fitness

    elapsed_time = time.time() - start_time
    best_fit = np.min(best_fitness)
    best_sol = best_individual
    return best_fit, convergence, best_sol, elapsed_time
