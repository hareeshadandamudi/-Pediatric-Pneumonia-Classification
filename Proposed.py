import numpy as np
import time


# Updated Addax Optimization Algorithm (UAOA) Starting Line No. 37
def Proposed(X, objective_func, Lb, Ub, T):
    ub = Ub[0, :]
    lb = Lb[0, :]
    N, dim = X.shape

    F = objective_func(X[:])  # Fitness values
    cg_curve = np.zeros((T, 1))

    for i in range(N):
        F[i] = objective_func(X[i, :])  # Fitness evaluation

    # Save the best candidate solution so far
    best_F = np.min(F)
    best_idx = np.argmin(F)
    best_solution = X[best_idx, :]

    # AOA Iterations (Phase 1 and Phase 2)
    start_time = time.time()
    for t in range(1, T + 1):
        for i in range(N):
            # Phase 1: Foraging (Exploration Phase)
            CA = X[F < F[i], :]  # Collect candidates with better fitness
            if CA.size > 0:
                # Select a random target from the candidate set
                target_idx = np.random.randint(CA.shape[0])
                SA = CA[target_idx, :]
            else:
                # If no candidate, continue with the current solution
                SA = X[i, :]

            # Calculate new position of ith addax (Equation 5)
            Currentfit = F[i]
            BestFit = np.min(F)
            WorstFit = np.max(F)

            r = (Currentfit / BestFit) - BestFit * (-0.01 - 0.01 / (WorstFit - BestFit)) - 0.01
            X_new_1 = X[i, :] + r * (SA - X[i, :])  # Update the position

            # Update ith addax (Equation 6)
            F_new_1 = objective_func(X_new_1)
            if F_new_1 < F[i]:
                X[i, :] = X_new_1  # Accept the new solution
                F[i] = F_new_1  # Update the fitness

            # Phase 2: Digging (Exploitation Phase)
            # Calculate new position of ith addax (Equation 7)
            r = (Currentfit / BestFit) - BestFit * (-0.01 - 0.01 / (WorstFit - BestFit)) - 0.01
            X_new_2 = X[i, :] + (1 - 2 * r) * (ub - lb) * t  # Update the position

            # Update ith addax (Equation 8)
            F_new_2 = objective_func(X_new_2)
            if F_new_2 < F[i]:
                X[i, :] = X_new_2  # Accept the new solution
                F[i] = F_new_2  # Update the fitness

        # Save the best candidate solution so far
        current_best_F = np.min(F)
        current_best_idx = np.argmin(F)
        if current_best_F < best_F:
            best_F = current_best_F
            best_solution = X[current_best_idx, :]

        cg_curve[0] = best_F
        t = t + 1
    best_F = cg_curve[T - 1][0]
    elapsed_time = time.time() - start_time

    return best_F, cg_curve, best_solution, elapsed_time
