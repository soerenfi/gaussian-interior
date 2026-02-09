"""Frozen encoder modules."""

from .dinov2 import DINOv2Encoder
from .cosmos import CosmosAppearanceEncoder, MockCosmosEncoder

__all__ = [
    "DINOv2Encoder",
    "CosmosAppearanceEncoder",
    "MockCosmosEncoder",
]
