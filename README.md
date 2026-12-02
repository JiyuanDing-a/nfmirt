# NFMIRT 1.2.1

R and Python scripts for Simulation Study 1, Simulation Study 2, and the ECPE
analysis. The five estimation methods are EM, QMCEM, JML, VAE, and NFMIRT.

Both simulation studies use 50 replications per condition. Study 1 has 32
conditions and Study 2 has three, for a total of 1,750 simulated datasets.
ECPE analysis includes five-fold cross-validation and a GDINA item comparison.
Each NFMIRT cross-validation fold uses one model with fixed training settings
and an independently generated, recorded random seed.

## Project structure

```text
config/                 Study settings and random-number initialization states
data/ecpe/              ECPE responses and Q mappings
data/example/           Ten response-only examples from one simulation condition
R/                      Data generation, comparison methods, summaries, and plots
R/cv/                   ECPE fold preparation and comparison-method fitting
src/nfmirt/             NFMIRT fitting, metrics, and workflow utilities
scripts/                R and Python command-line entry points
environment/            Dependency versions and environment checks
docs/                   Execution guide and data formats
tests/                  Source, input, and workflow tests
tools/                  Environment and project-content checks
```

## Environment

Use Python 3.10.1 and R 4.4.0. NFMIRT uses CPU PyTorch 2.9.1, NumPy 2.2.6,
pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, and tqdm 4.67.1.

VAE uses a separate Python environment with NumPy 1.26.0, TensorFlow 2.14.0,
Keras 2.14.0, and TensorFlow Probability 0.22.1.
See [environment/README.md](environment/README.md) for installation.

## Quick example

Run commands from the project root. Write outputs outside this directory.

```sh
python -B scripts/example.py --replicate 1 --output ../nfmirt-runs/example-network
Rscript --vanilla scripts/example.R --method JML --replicate 1 --output ../nfmirt-runs/example-jml
```

Select an example with `--replicate 1` through `--replicate 10`. The example
contains response data and Q mappings only. Generate the full study inputs to
calculate parameter-recovery metrics.

## Study workflows

```sh
Rscript --vanilla scripts/run.R generate --study all --output ../nfmirt-runs/inputs
python -B scripts/simulation.py fit --input ../nfmirt-runs/inputs --output ../nfmirt-runs/network
Rscript --vanilla scripts/run.R estimate --input ../nfmirt-runs/inputs --method JML --output ../nfmirt-runs/jml
```

The [execution guide](docs/USAGE.md) lists commands for all comparison methods,
simulation summaries and PNG plots, ECPE five-fold cross-validation, and GDINA.
See [data formats](docs/DATA.md) for input and output tables.

## Checks

```sh
python -B -m unittest discover -s tests -v
Rscript --vanilla tests/test_R.R
python -B tools/check_source.py
```

The code is distributed under the [MIT license](LICENSE). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for data and dependency notices.
