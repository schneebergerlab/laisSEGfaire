"""laisSEGfaire: two-step chromosome segmentation with Torch-backed HSMMs."""

__version__ = "0.2.0"

from .accessory import AccessoryTrackHSMM
from .features import FeaturePreprocessor
from .hsmm import DenseHSMM
from .io import BinnedSequence, load_sample
from .model import CompartmentHSMM, STATES
from .pipeline import predict, train_model

__all__ = [
    "AccessoryTrackHSMM",
    "BinnedSequence",
    "CompartmentHSMM",
    "DenseHSMM",
    "FeaturePreprocessor",
    "STATES",
    "load_sample",
    "predict",
    "train_model",
]
