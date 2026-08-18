# Changelog

## 1.2.0

- Reorganized the public documentation around the three simulation studies and
  empirical analyses described in the manuscript.
- Added one estimation entry point for EM, QMCEM, JML, VAE-MIRT, and NFMIRT.
- Added English R backends that preserve the comparison algorithms while
  removing machine-specific paths and experiment loops.
- Standardized input validation, output names, method metadata, and
  relative-path examples without changing the NFMIRT model or loss function.
- Renamed the public simulation and empirical example entry points to match
  the manuscript study labels.

## 1.1.0

- Unified training, evaluation, checkpointing, and extraction in `BaseMIRT`.
- Made probability extraction identical to the fitted forward response model.
- Changed `get_exer()` to report effective item difficulty and added
  `get_item_embedding()` for the pre-projection quantity.
- Restored the best validation state automatically and separated NIRT/NFMIRT
  artifacts by model and replication.
- Added validated response splitting, safe Q-code parsing, reproducible loader
  construction, arbitrary balanced independent Q designs, and skewed ability
  simulation.
- Corrected the Study 2 product-of-logistic generator and item-type labels.
- Reworked all study scripts around shared utilities and explicit output roots.
- Updated packaging and documentation.

These changes can alter numerical estimates and simulation results relative to
version 1.0.0.
