"""Experiment parameter configurations for all simulation studies.

Each study defines one or more parameter grids over which experiments
are replicated. The parameter dicts are designed to be consumed by the
run_study() helper in each study script.
"""

STUDY1_RANDOM_TYPES = ("non", "r_theta", "r_P", "r_all")
STUDY1_CONFIGS = [
    # (N, J, K, COR, DESIGN, RANDOM_TYPE, SKEW, REPLICATIONS)
    (n_students, n_items, n_dims, correlation, "Mix", random_type, 0.0, 30)
    for n_students in (500, 1000)
    for n_items, n_dims in ((30, 3), (50, 5))
    for correlation in (0.0, 0.5)
    for random_type in STUDY1_RANDOM_TYPES
]

STUDY2_CONFIGS = [
    # (N, J, K, COR, DESIGN, NON_COMPENSATORY_RATIO, SKEW, REPLICATIONS)
    (1000, 50, 5, 0.0, "Mix", 0.3, 0.0, 30),
    (1000, 50, 5, 0.0, "Mix", 0.5, 0.0, 30),
    (1000, 50, 5, 0.0, "Mix", 0.7, 0.0, 30),
]

STUDY3_CONFIGS = [
    # (N, J, K, COR, TYPE, RANDOM, SKEW, E)
    (1000, 150, 15, 0.0, "Mix", "non", 0.0, 10),
]

EMPIRICAL_CONFIG = {
    'COR': 0.0,
    'DESIGN': "Mix",
    'SKEW': 0.0,
    'REPLICATION': 1,
}
