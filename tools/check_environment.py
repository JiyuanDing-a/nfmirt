"""Report numerical backend versions and check package imports."""

import argparse
import importlib.metadata
import json
import platform
import sys

VERSIONS = {
    "core": {"numpy": "2.2.6", "pandas": "2.3.3", "scipy": "1.15.3"},
    "training": {"numpy": "2.2.6", "pandas": "2.3.3", "scipy": "1.15.3",
                 "torch": "2.9.1", "scikit-learn": "1.7.2", "tqdm": "4.67.1"},
    "vae": {"numpy": "1.26.0", "tensorflow": "2.14.0", "keras": "2.14.0",
            "tensorflow-probability": "0.22.1"},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=VERSIONS, default="training")
    args = parser.parse_args()
    rows, errors = {}, []
    if platform.python_version() != "3.10.1":
        errors.append("The reference interpreter is Python 3.10.1")
    for name, expected in VERSIONS[args.backend].items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        matched = actual is not None and actual.split("+", 1)[0] == expected
        rows[name] = {"expected": expected, "actual": actual, "matched": matched}
        if not matched:
            errors.append(f"Version mismatch: {name}")
    if not errors:
        try:
            if args.backend == "vae":
                import tensorflow as tf
                import tensorflow_probability as tfp
                tfp.distributions.Normal(0.0, 1.0).log_prob(tf.constant(0.0)).numpy()
            elif args.backend == "training":
                import torch
                (torch.ones(1, device="cpu") + 1).numpy()
            else:
                import numpy
                import pandas
                import scipy
        except Exception as error:
            errors.append(f"Backend import/execution failed: {type(error).__name__}: {error}")
    print(json.dumps({"backend": args.backend, "python": platform.python_version(),
                      "executable": sys.executable, "packages": rows, "errors": errors,
                      "status": "passed" if not errors else "failed"}, indent=2))
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
