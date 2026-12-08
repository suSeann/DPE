#Wilson CI Statistics for behavioral runs
import math

#for 95% confidence 1.96 is the 
Z_95 = 1.96


def wilson_ci(successes, n, z=Z_95):
    if n == 0:
        return (0.0, 0.0)
    p      = successes / n
    denom  = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin)) #returns Wilson Intervals
