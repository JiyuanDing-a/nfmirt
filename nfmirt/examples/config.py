"""Experiment parameter configurations for all simulation studies.

Each study defines one or more parameter grids over which experiments
are replicated. The parameter dicts are designed to be consumed by the
run_study() helper in each study script.
"""

STUDY1_CONFIGS = [
    # (N, J, K, COR, TYPE, RANDOM, SKEW, E)
    (500, 30, 3, 0.0, "Mix", "r_all", 0.0, 30),
    (500, 30, 3, 0.5, "Mix", "r_all", 0.0, 30),
    (500, 50, 5, 0.0, "Mix", "r_all", 0.0, 30),
    (500, 50, 5, 0.5, "Mix", "r_all", 0.0, 30),
    (1000, 30, 3, 0.0, "Mix", "r_all", 0.0, 30),
    (1000, 30, 3, 0.5, "Mix", "r_all", 0.0, 30),
    (1000, 50, 5, 0.0, "Mix", "r_all", 0.0, 30),
    (1000, 50, 5, 0.5, "Mix", "r_all", 0.0, 30),
]

STUDY2_CONFIGS = [
    # (N, J, K, COR, TYPE, RANDOM, SKEW, E)
    (1000, 50, 5, 0.0, "Mix", 0.3, 0.0, 30),
    (1000, 50, 5, 0.0, "Mix", 0.5, 0.0, 30),
    (1000, 50, 5, 0.0, "Mix", 0.7, 0.0, 30),
]

STUDY3_CONFIGS = [
    # (N, J, K, COR, TYPE, RANDOM, SKEW, E)
    (1000, 150, 15, 0.0, "Mix", "non", 0.0, 10),
]

EMPIRICAL_CONFIG = {
    'N': 2922,
    'J': 28,
    'K': 3,
    'COR': 0.0,
    'TYPE': "Mix",
    'RANDOM': "non",
    'SKEW': 0.0,
    'E': 1,
}
