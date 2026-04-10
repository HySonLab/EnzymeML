"""EnzymeForge v2 — ForgeAS-augmented EC number predictor.

This package is the minimal downstream integration layer for milestone M7
of the ForgeAS plan (see
``new_enzyme_function_prediction/docs/forgeas_design.md``). It contains
only the files that change between EnzymeForge v1 and v2:

- :mod:`bridgenet_quad` — 4-branch BridgeNet fusion
- :mod:`model` — ``EnzymeForgeV2Predictor`` with an active-site modality
- :mod:`data_loader` — ``EnzymeForgeV2Dataset`` loading the ForgeAS feature cache
- :mod:`train` — training script wrapper

Everything else (evaluation, data preparation, losses, the existing
``enzymeforge.models.components`` primitives like ``GearNet`` and
``AttentionPooling``) is imported from the v1 :mod:`enzymeforge` package
as a library. No files under :mod:`enzymeforge` or
:mod:`new_enzyme_function_prediction` are modified.
"""

from enzymeforge_v2.bridgenet_quad import BridgeNetQuadConcat, BridgeNetQuadGated
from enzymeforge_v2.data_loader import EnzymeForgeV2Dataset, enzymeforge_v2_collate
from enzymeforge_v2.model import EnzymeForgeV2Predictor

__all__ = [
    "BridgeNetQuadConcat",
    "BridgeNetQuadGated",
    "EnzymeForgeV2Dataset",
    "EnzymeForgeV2Predictor",
    "enzymeforge_v2_collate",
]
