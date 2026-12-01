"""Read the fixed study settings shared by the execution scripts."""

import json

from .runtime import ROOT

STUDIES = json.loads((ROOT / "config/studies.json").read_text(encoding="utf-8"))
CROSS_VALIDATION = STUDIES["cross_validation"]
