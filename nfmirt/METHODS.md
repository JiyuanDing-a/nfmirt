# Estimator definitions

The unified interface exposes the five estimators compared in the manuscript.
It standardizes input files, execution, and output names. It does not make the
estimators mathematically equivalent and does not silently transform their
native item-parameter scales.

## EM and QMCEM

EM and QMCEM call the `mirt` R package with `itemtype = "Rasch"`. The Q-matrix
defines the confirmatory loading pattern. The exported item parameter is the
last item coefficient returned by `mirt`, which is the native `mirt` intercept.

## JML

JML alternates Newton updates for Rasch item difficulties and multidimensional
person abilities. It retains the original spherical person constraint,
coordinate bound for item difficulty, ridge stabilization, step bound, logit
clipping, and mean-centering update.

## VAE-MIRT

VAE-MIRT uses `ML2Pvae::build_vae_independent` with model type 1, sigmoid
hidden and output activations, KL weight 1, learning rate 0.001, 50 epochs,
batch size 32, and validation fraction 0.15 by default. These are the settings
from the existing analysis script.

## NFMIRT

NFMIRT calls the package's existing regularized estimator. The adapter does not
change the embedding transformations, nonnegative layers, binary
cross-entropy objective, optimizer, regularization, learning-rate scheduler,
or early-stopping implementation. The exported item value is the effective
difficulty returned by `get_exer()`.

## Parameter-scale warning

The common output schema is an interoperability contract, not an identification
or linking procedure. Before calculating parameter Bias or RMSE across methods,
researchers must apply the identification and linking rules specified for their
study. In particular, a `mirt` item intercept and a Rasch difficulty have
opposite interpretations unless an explicit conversion is applied.
