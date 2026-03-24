import time
import numpy as np


def GEO(x, fun, lb, ub, MaxIterations):
    # Golden Eagle Optimizer (GEO)

    nvars, PopulationSize = x.shape
    options = x
    ConvergenceCurve = np.zeros(MaxIterations)
    FitnessScores = fun(x)
    FlockMemoryF = FitnessScores.copy()
    fval = np.zeros(PopulationSize)
    FlockMemoryX = x.copy()
    AttackPropensity = np.linspace(options[0], options[1], MaxIterations)
    CruisePropensity = np.linspace(options[0], options[1], MaxIterations)

    # main loop
    ct = time.time()
    for CurrentIteration in range(MaxIterations):
        DestinationEagle = np.random.permutation(PopulationSize)
        AttackVectorInitial = FlockMemoryX[DestinationEagle, :] - x
        # calculate Radius
        Radius = np.linalg.norm(AttackVectorInitial, axis=1)
        # determine converged and unconverged eagles
        ConvergedEagles = np.sum(Radius, axis=1) == 0
        UnconvergedEagles = ~ConvergedEagles
        CruiseVectorInitial = 2 * np.random.rand(PopulationSize, nvars) - 1  # [-1,1]
        # correct vectors for converged eagles
        AttackVectorInitial[ConvergedEagles, :] = 0
        CruiseVectorInitial[ConvergedEagles, :] = 0

        # determine constrained and free variables
        for i1 in range(PopulationSize):
            if UnconvergedEagles[i1]:
                vConstrained = np.zeros(nvars, dtype=bool)  # mask
                idx = np.random.choice(np.where(AttackVectorInitial[i1, :])[0])
                vConstrained[idx] = True
                vFree = ~vConstrained
                CruiseVectorInitial[i1, idx] = -np.sum(
                    AttackVectorInitial[i1, vFree] * CruiseVectorInitial[i1, vFree]) / AttackVectorInitial[
                                                   i1, vConstrained]  # (Eq. 4 in paper)

        # calculate unit vectors
        AttackVectorUnit = AttackVectorInitial / np.linalg.norm(AttackVectorInitial, axis=1, keepdims=True)
        CruiseVectorUnit = CruiseVectorInitial / np.linalg.norm(CruiseVectorInitial, axis=1, keepdims=True)
        # correct vectors for converged eagles
        AttackVectorUnit[ConvergedEagles, :] = 0
        CruiseVectorUnit[ConvergedEagles, :] = 0
        # calculate movement vectors
        AttackVector = np.random.rand(PopulationSize)[:, np.newaxis] * AttackPropensity[CurrentIteration] * Radius[:,
                                                                                                            np.newaxis] * AttackVectorUnit
        CruiseVector = np.random.rand(PopulationSize)[:, np.newaxis] * CruisePropensity[CurrentIteration] * Radius[:,
                                                                                                          np.newaxis] * CruiseVectorUnit
        StepVector = AttackVector + CruiseVector
        # calculate new x
        x = x + StepVector
        # enforce bounds
        lbExtended = np.tile(lb, (PopulationSize, 1))
        ubExtended = np.tile(ub, (PopulationSize, 1))
        lbViolated = x < lbExtended
        ubViolated = x > ubExtended
        x[lbViolated] = lbExtended[lbViolated]
        x[ubViolated] = ubExtended[ubViolated]

        # calculate fitness
        FitnessScores = fun(x)
        # update memory
        UpdateMask = FitnessScores < FlockMemoryF
        FlockMemoryF[UpdateMask] = FitnessScores[UpdateMask]
        FlockMemoryX[UpdateMask, :] = x[UpdateMask, :]
        # update convergence curve
        ConvergenceCurve[CurrentIteration] = np.min(FlockMemoryF)
    ct = time.time() - ct

    return x, ConvergenceCurve, fval, ct

