# Software environments

Use a complete source checkout, including `config/`, `data/`, `R/`, and
`scripts/`. The entry points use these files alongside `src/`.

## NFMIRT

Use Python 3.10.1 with CPU PyTorch 2.9.1, NumPy 2.2.6, pandas 2.3.3,
SciPy 1.15.3, scikit-learn 1.7.2, and tqdm 4.67.1.

```sh
python3.10 -m venv .venv
# Activate the environment for your shell.
python -m pip install --upgrade pip
python -m pip install -r environment/requirements-core.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r environment/requirements-training.txt
python -B tools/check_environment.py --backend training
```

For Windows x86-64 and Python 3.10.1, install the CPU torch wheel first, then use
`requirements-training-windows-lock.txt` to install the complete dependency set.

## R

Use R 4.4.0. `r-packages.csv` lists direct dependency versions and
`r-package-snapshot.csv` lists transitive versions. Install these packages in
a separate R library. Windows source-package installation requires the
appropriate Rtools version for R 4.4.

The direct packages include mirt 1.41, MASS 7.3-60.2, ML2Pvae 1.0.0.1,
GDINA 2.9.3, keras 2.16.1, tensorflow 2.20.0, reticulate 1.46.0,
tfprobability 0.15.2, jsonlite 1.8.8, digest 0.6.36, and ggplot2 4.0.3.
R package versions for keras and tensorflow are separate from the Python
backend versions below.

```sh
Rscript --vanilla environment/check.R
Rscript --vanilla scripts/run.R check-env
```

## VAE backend

Use a separate Python 3.10.1 environment with NumPy 1.26.0, TensorFlow 2.14.0,
Keras 2.14.0, and TensorFlow Probability 0.22.1.

```sh
python3.10 -m venv .venv-vae
# Activate the separate environment.
python -m pip install --upgrade pip
python -m pip install -r environment/requirements-vae.txt
python -B tools/check_environment.py --backend vae
```

For Windows x86-64, `requirements-vae-windows-lock.txt` lists the complete
dependency set. Use a short ASCII-only path for the VAE environment on Windows.

Pass the VAE executable through `--python` in R estimation commands or
`--vae-python` in the CV wrapper. On Windows the executable is normally
`Scripts/python.exe`. Keep the VAE environment separate from NFMIRT.

For single-threaded TensorFlow execution, set `TF_NUM_INTRAOP_THREADS=1` and
`TF_NUM_INTEROP_THREADS=1` before starting the R process.
