"""Feature contract and engineering.

Only the declarative contract is re-exported here. ``engineering`` is imported
from its module directly: it depends on :mod:`creditscore.schemas`, which in
turn depends on this package's contract, so re-exporting it would close an
import cycle.
"""

from creditscore.features.definitions import (
    FEATURE_NAMES,
    FEATURE_SPECS,
    MISSING_INDICATORS,
    MODEL_COLUMNS,
    Direction,
    FeatureGroup,
    FeatureSpec,
)

__all__ = [
    "FEATURE_NAMES",
    "FEATURE_SPECS",
    "MISSING_INDICATORS",
    "MODEL_COLUMNS",
    "Direction",
    "FeatureGroup",
    "FeatureSpec",
]
