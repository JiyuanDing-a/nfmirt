"""Fit one response-only example with the NFMIRT estimator."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nfmirt.example import ExampleData
from nfmirt.runtime import fresh_output, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicate", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from nfmirt.training import train_selected

    store = ExampleData(ROOT / "data/example")
    cases = [c for c in store.cases if c["replicate"] == args.replicate]
    output = fresh_output(args.output)
    write_json(output / "run.json", {
        "operation": "response_only_example", "case_id": cases[0]["case_id"],
        "parameter_recovery_evaluated": False, "formal_study_replications": 50,
    })
    train_selected(store, cases, output)


if __name__ == "__main__":
    main()

