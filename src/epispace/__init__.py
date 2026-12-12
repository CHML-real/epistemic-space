"""epistemic-space (epispace): the spaces of an epistemic state.

    P  predictive simplex, Fisher-Rao metric      -> PredictiveState
    O  partition lattice of ontologies, VI metric -> Partition
    X  prompt lattice, completeness               -> PromptState
    outcome axes (truth, grounding, novelty,
    confidence, utility)                          -> Outcome5
    total resource cost                           -> CostLedger

Contributors
------------
이채문 (Chaemun Lee)  https://github.com/CHML-real   author
Claude (Anthropic)                                  co-author
"""

from .cost import CostLedger
from .outcome import LABELS, Outcome5
from .partition import Partition, mutual_information, nmi, variation_of_information
from .predictive import (
    PredictiveState,
    bhattacharyya,
    entropy,
    fisher_rao,
    hellinger,
    kl,
    normalize,
    softmax,
    sqrt_embed,
    temper,
)
from .prompt import PromptState, completeness

__version__ = "0.1.0"
__author__ = "Chaemun Lee"

__all__ = [
    "CostLedger",
    "LABELS",
    "Outcome5",
    "Partition",
    "PredictiveState",
    "PromptState",
    "bhattacharyya",
    "completeness",
    "entropy",
    "fisher_rao",
    "hellinger",
    "kl",
    "mutual_information",
    "nmi",
    "normalize",
    "softmax",
    "sqrt_embed",
    "temper",
    "variation_of_information",
]
