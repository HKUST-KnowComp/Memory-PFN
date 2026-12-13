"""
Backbone hook used to read the query representation (paper Section 3.1, appendix "Hook layer").
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class MLPInputCapturer:
    """Capture the tensor entering one block's MLP sublayer."""

    def __init__(self, base_lm: nn.Module, layer_idx: int):
        self.captured: Optional[torch.Tensor] = None

        if hasattr(base_lm, "transformer") and hasattr(base_lm.transformer, "h"):
            layers = base_lm.transformer.h
        elif hasattr(base_lm, "model") and hasattr(base_lm.model, "layers"):
            layers = base_lm.model.layers
        else:
            raise ValueError(f"unsupported backbone architecture: {type(base_lm).__name__}")

        n_layers = len(layers)
        resolved = layer_idx if layer_idx >= 0 else n_layers + layer_idx
        if not 0 <= resolved < n_layers:
            raise ValueError(f"layer_idx {layer_idx} out of range for {n_layers} layers")

        self.resolved_layer_idx = resolved
        self.handle = layers[resolved].mlp.register_forward_hook(self._hook)

    def _hook(self, module, inputs, outputs):
        self.captured = inputs[0]
        return outputs

    def close(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def __enter__(self) -> "MLPInputCapturer":
        return self

    def __exit__(self, *exc):
        self.close()
