# Response-only examples

This directory contains replications 1-10 of Study 1 condition
`NFMIRT500_0_3Mix_non`: 500 persons, 30 items, three dimensions, zero latent
correlation, and the baseline setting.

Each replication contains `y.csv`, `train.csv`, `Q.csv`, and `Qmatrix.csv`.
The manifest records dimensions, seeds, and file checksums.

Run from the project root:

```sh
python -B scripts/example.py --replicate 1 --output ../nfmirt-runs/example-network
Rscript --vanilla scripts/example.R --method JML --replicate 1 --output ../nfmirt-runs/example-jml
```

Select an example with `--replicate 1` through `--replicate 10`. The R command
also accepts EM, QMCEM, or VAE; VAE requires `--python` with its interpreter.

For RMSE and Bias evaluation, generate the complete inputs with
`scripts/run.R generate`, then use the fitting and summary commands in
[the execution guide](../../docs/USAGE.md). Both simulation studies use
50 replications per condition. Save estimates and other outputs outside the project.

