# NFMIRT: Neural-Function Multidimensional Item Response Theory

NFMIRT is a research implementation accompanying *Multidimensional Item
Response Theory Modeling Based on Neural Network Structure*. The package fits
the proposed monotonic neural response model and provides one command-line and
Python interface for the five estimators used in the manuscript:

- EM
- QMCEM
- JML
- VAE-MIRT
- NFMIRT

The reorganization in version 1.2 separates estimator orchestration, data
validation, and reporting from the original algorithms. The mathematical
operations, optimization rules, and default hyperparameters of the estimator
implementations have not been changed.

## Model scope

The NFMIRT implementation uses a fixed Q-matrix, bounded person and item
embeddings, and non-negative effective weights in its monotonic neural response
function. `get_exer()` returns the effective item difficulty after the item-side
mapping; `get_item_embedding()` returns the bounded pre-mapping item embedding.

The current source code uses `tanh(x) * 4` for both bounded embeddings. This
scale is preserved to avoid changing the algorithm. Researchers should report
this implementation setting explicitly when comparing estimates across scales.

## Project structure

```text
nfmirt/
|-- nfmirt/
|   |-- base.py                 # Shared neural training and evaluation
|   |-- data.py                 # Data validation, simulation, and Q matrices
|   |-- layers.py               # Non-negative linear layer
|   |-- network.py              # Original neural response function
|   |-- nirt.py                 # Basic neural estimator
|   |-- nfmirt.py               # Regularized NFMIRT estimator
|   |-- cli.py                  # Unified command-line interface
|   `-- estimation/
|       |-- registry.py         # Estimator names and metadata
|       |-- runner.py           # Unified Python entry point
|       |-- nfmirt_backend.py   # Adapter for the existing NFMIRT algorithm
|       |-- r_backend.py        # Adapter for R estimators
|       |-- r_estimators.R      # EM, QMCEM, JML, and VAE-MIRT algorithms
|       `-- r_run_estimator.R   # R command-line backend
|-- examples/                   # Manuscript-oriented examples
|-- tests/
|-- METHODS.md                  # Method and output definitions
`-- pyproject.toml
```

The manuscript-oriented example names are:

- `study_1_response_functions.py`
- `study_2_compensation_mixture.py`
- `study_3_high_dimensional.py`
- `ecpe_analysis.py`
- `run_all_estimators.py`

## Installation

Python 3.8 or later is required.

```bash
pip install -e .
```

The Python dependencies are declared in `pyproject.toml`. EM, QMCEM, JML, and
VAE-MIRT are executed by R. Install R and the packages needed by the methods
that you plan to use:

```r
install.packages(c("mirt", "MASS", "keras"))
# Install ML2Pvae from its official distribution source.
```

Set `R_SCRIPT` only when `Rscript` is not available on `PATH`. The value may be
an environment-specific executable path; no machine-specific path is stored in
the repository.

## Input format

The unified interface accepts two numeric CSV matrices with a header row:

- response matrix: `N x J`, with binary values 0 and 1;
- Q-matrix: `J x K`, with binary item-by-dimension indicators.

Every row of the Q-matrix must measure at least one dimension. Missing responses
may be represented by empty cells for EM, QMCEM, JML, and NFMIRT. The preserved
VAE-MIRT workflow requires a complete response matrix.

Example relative layout:

```text
project-root/
|-- data/
|   |-- responses.csv
|   `-- q_matrix.csv
`-- outputs/
```

## Unified command-line interface

List available methods:

```bash
python -m nfmirt list-methods
```

Fit one method:

```bash
python -m nfmirt fit \
  --method NFMIRT \
  --responses data/responses.csv \
  --q-matrix data/q_matrix.csv \
  --output-dir outputs/nfmirt \
  --seed 42
```

The same command supports `EM`, `QMCEM`, `JML`, and `VAE-MIRT`. For example:

```bash
python -m nfmirt fit \
  --method QMCEM \
  --responses data/responses.csv \
  --q-matrix data/q_matrix.csv \
  --output-dir outputs/qmcem \
  --seed 42
```

Run all five methods with the same input matrices:

```bash
python examples/run_all_estimators.py \
  --responses data/responses.csv \
  --q-matrix data/q_matrix.csv \
  --output-dir outputs/all_methods \
  --seed 42
```

All example and library paths are relative to the working directory or resolved
from the installed package. The repository contains no hard-coded drive or user
directory.

## Unified Python interface

```python
from pathlib import Path
from nfmirt import run_estimator

summary = run_estimator(
    method="NFMIRT",
    response_matrix=Path("data/responses.csv"),
    q_matrix=Path("data/q_matrix.csv"),
    output_dir=Path("outputs/nfmirt"),
    seed=42,
)
```

Each estimator writes a standardized output set:

```text
person_parameters.csv
item_parameters.csv
backend_summary.json
run_metadata.json
```

NFMIRT additionally writes the pre-mapping item embeddings and effective neural
weights. See `METHODS.md` for parameter orientation and interpretation. The
unified interface does not automatically align signs, means, or standard
deviations across replications; any identification or linking transformation
must be declared in the analysis protocol.

## Manuscript-oriented simulations

The reorganized example names correspond to the manuscript studies:

```bash
python examples/study_1_response_functions.py
python examples/study_2_compensation_mixture.py
python examples/study_3_high_dimensional.py
```

The original study implementations remain the source of all simulation and
estimation computations. The new files are naming and entry-point wrappers, not
alternative algorithms.

## Main NFMIRT API

| Method | Description |
|---|---|
| `train(train_data, val_data, **kwargs)` | Fit and restore the best validation state |
| `evaluate(test_data, **kwargs)` | Return metrics and save predictions and metrics |
| `get_alpha()` | Return bounded person ability vectors |
| `get_exer()` | Return effective item difficulties |
| `get_item_embedding()` | Return bounded pre-mapping item embeddings |
| `get_possible()` | Return probabilities from the fitted response function |
| `get_nn_layer_params()` | Return effective non-negative weights and biases |
| `load(filepath, device="cpu")` | Load a state-dict checkpoint |

## Reproducibility notes

- Record the package version, random seed, Q-matrix, estimator options, and
  software versions for every analysis.
- Compare parameters only after confirming that estimator orientation and scale
  are compatible.
- Predictive evaluation should use held-out responses or another explicitly
  defined validation design.
- NFMIRT returns point estimates. Standard errors require a separate procedure,
  such as bootstrap refitting, and are not produced by this interface.
- The package does not claim distribution-free recovery under arbitrary latent
  distributions.

## Citation and license

If you use this package, cite the accompanying NFMIRT manuscript and report the
software version and analysis configuration. The code is licensed under the MIT
License.
