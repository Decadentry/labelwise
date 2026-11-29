"""labelwise: hierarchical label-wise attention networks with faithfulness evaluation.

Research and education use only; not a medical device.
"""

from .explain import METHODS, delete_tokens, explain
from .faithfulness import BINS, faithfulness, plausibility
from .models import HAGRU, HAN, HLAN, HierarchicalCoder
from .train import TrainConfig, predict, train_model

__version__ = "1.0.0"

__all__ = [
    "BINS",
    "HAGRU",
    "HAN",
    "HLAN",
    "METHODS",
    "HierarchicalCoder",
    "TrainConfig",
    "delete_tokens",
    "explain",
    "faithfulness",
    "plausibility",
    "predict",
    "train_model",
    "__version__",
]
