# Execution guide

Run commands from the project root after installing the dependencies.
`python` denotes the NFMIRT interpreter and `Rscript` denotes R 4.4.0.
Replace interpreter placeholders with the executables on your system.
All output directories must be outside the project. Generation and summary
commands require a new output directory.

## 1. Run an example

```sh
python -B scripts/example.py --replicate 1 --output ../nfmirt-runs/example-network
Rscript --vanilla scripts/example.R --method JML --replicate 1 --output ../nfmirt-runs/example-jml
```

Choose an example with `--replicate 1` through `--replicate 10`. The R example
also accepts `--method EM`, `QMCEM`, or `VAE`. VAE requires `--python` with
its separate environment's executable. These examples export estimates without
calculating parameter-recovery metrics.

## 2. Generate simulation inputs

```sh
Rscript --vanilla scripts/run.R generate --study all --output ../nfmirt-runs/inputs
```

Generation produces 50 replications per selected condition. Use `--study study1`,
`--study study2`, or `--condition NFMIRT500_0_3Mix_non` to select a subset of
conditions. Settings and initialization states are in `config/`.

## 3. Fit the five methods

```sh
python -B scripts/simulation.py fit --input ../nfmirt-runs/inputs --output ../nfmirt-runs/network
Rscript --vanilla scripts/run.R estimate --input ../nfmirt-runs/inputs --method EM --output ../nfmirt-runs/em
Rscript --vanilla scripts/run.R estimate --input ../nfmirt-runs/inputs --method QMCEM --output ../nfmirt-runs/qmcem
Rscript --vanilla scripts/run.R estimate --input ../nfmirt-runs/inputs --method JML --output ../nfmirt-runs/jml
Rscript --vanilla scripts/run.R estimate --input ../nfmirt-runs/inputs --method VAE --python /path/to/vae/python --output ../nfmirt-runs/vae
```

Append `--condition CONDITION --replicate INDEX` to fit one selected case.
NFMIRT uses the replication index as its seed; comparison fits use
`2025 + replicate`. Each `fit.json` records software versions, checksums,
elapsed time, and convergence information.

To continue a NFMIRT run, repeat the same command with `--resume`.
Use the same input manifest, case selection, source, and environment.
Completed cases are reused after integrity checks.

## 4. Summarize and plot

```sh
python -B scripts/simulation.py summarize --input ../nfmirt-runs/inputs --results ../nfmirt-runs/network ../nfmirt-runs/em ../nfmirt-runs/qmcem ../nfmirt-runs/jml ../nfmirt-runs/vae --output ../nfmirt-runs/tables
Rscript --vanilla scripts/run.R figures --input ../nfmirt-runs/tables --output ../nfmirt-runs/figures
```

Study 1 reports ability and item RMSE/Bias; Study 2 reports ability RMSE/Bias.
Condition means average the per-replication metrics. A complete summary requires
50 fits per condition and requested method. For a partial summary, add
`--diagnostic`; select individual methods with `--methods JML`, for example.
PNG plotting requires a complete summary.

## 5. Run the ECPE GDINA comparison

```sh
python -B scripts/simulation.py fit --input data/ecpe --output ../nfmirt-runs/ecpe-network
Rscript --vanilla scripts/run.R estimate --input data/ecpe --method all --python /path/to/vae/python --output ../nfmirt-runs/ecpe-comparisons
Rscript --vanilla scripts/run.R ecpe --results "../nfmirt-runs/ecpe-network;../nfmirt-runs/ecpe-comparisons" --output ../nfmirt-runs/ecpe-gdina
```

The quoted semicolon-separated argument supplies both estimation directories.
The command fits GDINA and writes `gdina_item_comparison.csv`,
`gdina_item_correlations.csv`, `GDINA_model.rds`, and `analysis.json`.

## 6. Run ECPE five-fold cross-validation

```sh
python -B scripts/cross_validate.py prepare --rscript /path/to/Rscript --output ../nfmirt-runs/ecpe-cv
python -B scripts/cross_validate.py fit --method NFMIRT --output ../nfmirt-runs/ecpe-cv
python -B scripts/cross_validate.py fit --method EM --rscript /path/to/Rscript --output ../nfmirt-runs/ecpe-cv
python -B scripts/cross_validate.py fit --method QMCEM --rscript /path/to/Rscript --output ../nfmirt-runs/ecpe-cv
python -B scripts/cross_validate.py fit --method JML --rscript /path/to/Rscript --output ../nfmirt-runs/ecpe-cv
python -B scripts/cross_validate.py fit --method VAE --rscript /path/to/Rscript --vae-python /path/to/vae/python --output ../nfmirt-runs/ecpe-cv
python -B scripts/cross_validate.py summarize --input ../nfmirt-runs/ecpe-cv --output ../nfmirt-runs/ecpe-cv-tables
```

All methods use the prepared fold assignments. Each NFMIRT fold fits one model
for 100 epochs with a constant learning rate of 0.005 and batch size 32.
The fixed settings are in `config/studies.json` under `cross_validation.nfmirt`.
No hyperparameter search, ensembling, early stopping, or learning-rate scheduling
is used in cross-validation. Held-out responses are used only for evaluation.
The summary reports held-out prediction RMSE, ACC, and AUC.

Training seeds are generated independently of the responses and saved for all
five folds in `fixed_NFMIRT_run.json` before fitting. Reusing a prepared run
reuses its recorded seeds; a new prepared run draws new seeds. The fold split
uses the fixed `cross_validation.split_seed`.

Select folds with `--folds`, for example:

```sh
python -B scripts/cross_validate.py fit --method NFMIRT --folds 1 --output ../nfmirt-runs/ecpe-cv
python -B scripts/cross_validate.py fit --method NFMIRT --folds 1 2 --output ../nfmirt-runs/ecpe-cv
```

The second call reuses completed fold 1 and fits fold 2. To continue an
interrupted NFMIRT fit, repeat its command in the same prepared directory.
Keep inputs, configuration, source, and environment fixed within a run, and use
one writer per directory. Run JML folds 1-5 together and in order.
Use `--diagnostic` when summarizing a subset of completed method/fold results.
NFMIRT summaries require the matching fixed-configuration fit records.

## 7. Check inputs and software

```sh
python -B tools/check_environment.py --backend training
Rscript --vanilla environment/check.R
python -B -m unittest discover -s tests -v
Rscript --vanilla tests/test_R.R
python -B tools/check_source.py
```
