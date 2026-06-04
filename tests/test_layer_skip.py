"""Tests for decoder layer skip interventions."""

from __future__ import annotations

from types import SimpleNamespace

from qallmscan.interventions.layer_skip import skip_transformer_layer


class _ToyLayer:
    """A tiny layer with a deterministic additive effect."""

    def __init__(self, delta: int) -> None:
        self.delta = delta

    def forward(self, hidden_states: int, *args: object, **kwargs: object) -> int:
        """Add the layer's delta to the hidden state."""
        return hidden_states + self.delta

    def __call__(self, hidden_states: int, *args: object, **kwargs: object) -> int:
        """Delegate calls through ``forward`` like a PyTorch module would."""
        return self.forward(hidden_states, *args, **kwargs)


class _ToyModelWithModelLayers:
    """A mock decoder-only model exposing ``model.layers``."""

    def __init__(self) -> None:
        self.model = SimpleNamespace(layers=[_ToyLayer(1), _ToyLayer(10), _ToyLayer(100)])

    def run(self) -> int:
        """Run all layers sequentially on a scalar hidden state."""
        hidden = 0
        for layer in self.model.layers:
            hidden = layer(hidden)
        return hidden


class _ModernDecoderStack:
    """Mock a modern HF decoder stack that expects tensor layer outputs."""

    def __init__(self) -> None:
        self.layers = [_ToyLayer(1), _ToyLayer(10)]

    def forward(self) -> int:
        """Assign hidden states directly from decoder layers."""
        hidden_states = 0
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states)
        return hidden_states


class _LegacyDecoderStack:
    """Mock an older HF decoder stack that expects tuple layer outputs."""

    def __init__(self) -> None:
        self.layers = [_TupleLayer(1), _TupleLayer(10)]

    def forward(self) -> int:
        """Index the hidden states from tuple-shaped decoder layer outputs."""
        hidden_states = 0
        for decoder_layer in self.layers:
            layer_outputs = decoder_layer(hidden_states)
            hidden_states = layer_outputs[0]
        return hidden_states


class _TupleLayer(_ToyLayer):
    """A tiny layer that returns tuple-shaped outputs."""

    def forward(self, hidden_states: int, *args: object, **kwargs: object) -> tuple[int]:
        """Add the layer's delta and wrap it like legacy HF decoder layers."""
        return (hidden_states + self.delta,)


def test_skip_transformer_layer_bypasses_selected_model_layer() -> None:
    """Skipping a layer should remove its contribution from the forward pass."""
    model = _ToyModelWithModelLayers()

    assert model.run() == 111
    with skip_transformer_layer(model, 1):
        assert model.run() == 101
    assert model.run() == 111


def test_skip_transformer_layer_returns_tensor_for_modern_decoder_stack() -> None:
    """Modern decoder stacks should receive raw hidden states after bypass."""
    model = SimpleNamespace(model=_ModernDecoderStack())

    assert model.model.forward() == 11
    with skip_transformer_layer(model, 0):
        assert model.model.forward() == 10
    assert model.model.forward() == 11


def test_skip_transformer_layer_returns_tuple_for_legacy_decoder_stack() -> None:
    """Legacy decoder stacks should still receive tuple-shaped bypass outputs."""
    model = SimpleNamespace(model=_LegacyDecoderStack())

    assert model.model.forward() == 11
    with skip_transformer_layer(model, 0):
        assert model.model.forward() == 10
    assert model.model.forward() == 11


def test_skip_transformer_layer_raises_for_unsupported_architecture() -> None:
    """Unsupported model layouts should raise a clear architecture error."""
    class _UnsupportedModel:
        pass

    try:
        with skip_transformer_layer(_UnsupportedModel(), 0):
            raise AssertionError("Context manager should not yield for unsupported models")
    except TypeError as exc:
        assert "Unsupported decoder-only architecture" in str(exc)
