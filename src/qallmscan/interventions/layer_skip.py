"""Layer-skip intervention helpers for decoder-only transformers."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
from types import MethodType
from typing import Any, Iterator


@contextmanager
def skip_transformer_layer(model: Any, layer_idx: int) -> Iterator[None]:
    """Temporarily bypass one decoder layer by returning input hidden states.

    Supported decoder-only architectures expose their blocks as either
    ``model.model.layers`` or ``model.transformer.h``. Within the context, the
    selected layer's ``forward`` method is replaced so its output hidden states
    are exactly its input hidden states. Modern HuggingFace decoder stacks may
    expect either a raw tensor or a tuple from each layer, so the bypass return
    shape is matched to the parent stack's forward implementation.
    """
    layers, return_tuple = _resolve_decoder_layers(model)
    if layer_idx < 0 or layer_idx >= len(layers):
        raise IndexError(f"layer_idx {layer_idx} is out of range for {len(layers)} layers")

    layer = layers[layer_idx]
    original_forward = getattr(layer, "forward", None)
    if original_forward is None or not callable(original_forward):
        raise TypeError(f"Layer at index {layer_idx} does not define a callable forward method")

    def bypass_forward(self: Any, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        """Return input hidden states in place of the real layer transformation."""
        output_attentions = bool(kwargs.get("output_attentions", False))
        use_cache = bool(kwargs.get("use_cache", False))
        if return_tuple:
            outputs: list[Any] = [hidden_states]
            if use_cache:
                outputs.append(None)
            if output_attentions:
                outputs.append(None)
            return tuple(outputs)

        if not output_attentions and not use_cache:
            return hidden_states

        outputs: list[Any] = [hidden_states]
        if output_attentions:
            outputs.append(None)
        if use_cache:
            outputs.append(None)
        return tuple(outputs)

    layer.forward = MethodType(bypass_forward, layer)
    try:
        yield
    finally:
        layer.forward = original_forward


def _resolve_decoder_layers(model: Any) -> tuple[list[Any], bool]:
    """Locate decoder layers and whether skipped layers should return tuples."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
        layer_list = list(layers)
        return layer_list, _decoder_stack_expects_tuple(model.model)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = model.transformer.h
        return list(layers), False
    raise TypeError(
        "Unsupported decoder-only architecture. Expected layers at "
        "`model.model.layers` or `model.transformer.h`."
    )


def _is_torch_module(layer: Any) -> bool:
    """Return whether a layer is a torch module without making torch mandatory."""
    try:
        import torch  # type: ignore
    except ImportError:
        return False
    return isinstance(layer, torch.nn.Module)


def _decoder_stack_expects_tuple(decoder_stack: Any) -> bool:
    """Infer whether the decoder stack indexes layer outputs as tuples.

    Recent Transformers Llama implementations assign `hidden_states` directly
    from `decoder_layer(...)`, while older implementations assign
    `layer_outputs = decoder_layer(...)` and then use `layer_outputs[0]`.
    Returning the wrong shape causes the next layer to receive a tuple instead
    of hidden-state tensors, so we inspect the stack source when available.
    """
    try:
        source = inspect.getsource(decoder_stack.forward)
    except (AttributeError, OSError, TypeError):
        return False
    if "layer_outputs = decoder_layer" in source or "layer_outputs=decoder_layer" in source:
        return True
    if "hidden_states = decoder_layer" in source or "hidden_states=decoder_layer" in source:
        return False
    return False
