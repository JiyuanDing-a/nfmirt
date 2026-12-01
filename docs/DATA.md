# Data formats

## Included inputs

`data/ecpe/` contains 2,922 persons' responses to 28 binary items, Q mappings
for three dimensions, and the long-format training order.

`data/example/` contains ten response-only replications of Study 1 condition
`NFMIRT500_0_3Mix_non`: 500 persons, 30 items, three dimensions, and zero
latent correlation.

All CSV files have headers and no row-index columns. Person, item, and
dimension identifiers in the CSV files are one-based.

| File | Contents |
| --- | --- |
| `y.csv` | Persons by items, with binary response values |
| `train.csv` | `user_id,item_id,score`, in training order |
| `Qmatrix.csv` | Items by dimensions, with binary requirements |
| `Q.csv` | `item_id,knowledge_code`, with lists of dimension codes |
| `manifest.json` | Case identifiers, dimensions, file paths, seeds, and checksums |

Keep the supplied training-row order when fitting a case. The example manifest
uses `operation: simulation_example_inputs`; use the example entry points for
these response-only inputs.

## Generated simulation inputs

The generator writes 50 replications per selected condition and a manifest with
`operation: simulation_inputs` and `replications: 50`.

Study 1 adds `theta.csv`, `diff.csv`, and `all_params.csv`. Study 2 adds
`theta.csv`, `d_comp.csv`, `b_comp.csv`, and `comp_ratio.CSV`. These files
are generated in the external run directory and used for parameter evaluation.

## Fitted outputs

Fits are stored in `<output>/<condition>/<replicate>/<method>/`. Each method
exports `theta.csv`, `intercept.csv`, and `fit.json`. Intercepts use the
easiness sign; simulated item difficulty uses the opposite sign. NFMIRT also
exports difficulty, network parameters, a checkpoint, and training diagnostics.
The R example writes its parameter tables and `example.json` directly into
the selected output directory.

Simulation summaries contain per-replication metrics, condition means and
standard deviations, completion counts, and `summary.json`. CV summaries contain
held-out prediction metrics. Write all generated outputs outside the project.
