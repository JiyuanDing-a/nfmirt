"""Method names and metadata used by the unified estimation interface."""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class MethodSpec:
    """Describe one estimator without importing its runtime dependencies."""

    name: str
    backend: str
    description: str
    item_parameter_scale: str


METHOD_SPECS: Dict[str, MethodSpec] = {
    "EM": MethodSpec(
        name="EM",
        backend="r",
        description="Marginal maximum likelihood with the EM algorithm in mirt.",
        item_parameter_scale="mirt intercept",
    ),
    "QMCEM": MethodSpec(
        name="QMCEM",
        backend="r",
        description="Marginal maximum likelihood with quasi-Monte Carlo EM in mirt.",
        item_parameter_scale="mirt intercept",
    ),
    "JML": MethodSpec(
        name="JML",
        backend="r",
        description="Constrained joint maximum likelihood for the multidimensional Rasch model.",
        item_parameter_scale="Rasch difficulty",
    ),
    "VAE-MIRT": MethodSpec(
        name="VAE-MIRT",
        backend="r",
        description="Variational-autoencoder MIRT estimation through ML2Pvae.",
        item_parameter_scale="ML2Pvae decoder parameter",
    ),
    "NFMIRT": MethodSpec(
        name="NFMIRT",
        backend="python",
        description="Regularized neural-network MIRT estimation.",
        item_parameter_scale="effective NFMIRT difficulty",
    ),
}

SUPPORTED_METHODS: Tuple[str, ...] = tuple(METHOD_SPECS)

_ALIASES = {
    "EM": "EM",
    "QMCEM": "QMCEM",
    "JML": "JML",
    "JMLE": "JML",
    "VAE": "VAE-MIRT",
    "VAEMIRT": "VAE-MIRT",
    "VAE-MIRT": "VAE-MIRT",
    "NFMIRT": "NFMIRT",
}


def canonical_method_name(value: str) -> str:
    """Return the canonical manuscript method name."""
    normalized = str(value).strip().upper().replace("_", "-").replace(" ", "")
    try:
        return _ALIASES[normalized]
    except KeyError as error:
        supported = ", ".join(SUPPORTED_METHODS)
        raise ValueError(f"Unknown method {value!r}. Supported methods: {supported}.") from error
