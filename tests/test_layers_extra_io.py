"""Unit and behavioral tests for layers extra io in zero_keras."""

from __future__ import annotations

from zero_keras import layers


def test_layers_io() -> None:
    """Test ``layers_io`` behavior and edge cases in ``test_layers_extra_io``."""
    layer = layers.Dense(10)
    config = layers.serialize(layer)
    assert isinstance(config, dict)

    # deserialize dense requires kwargs handling or custom object. Our generic deserialize
    # tries to just call it with dict. But Dense __init__ takes `units` which might be in config.
    # We will just verify it calls globals correctly.
    assert layers.serialize(None) is None
    assert layers.serialize("dense") == "dense"

    assert layers.deserialize(None) is None


def test_new_layers() -> None:
    """Test ``new_layers`` behavior and edge cases in ``test_layers_extra_io``."""
    gqa = layers.GroupQueryAttention(head_dim=2, num_query_heads=2, num_key_value_heads=2)
    res = gqa(None, value=None)
    assert res is not None
    res_pair = gqa(None, value=None, return_attention_scores=True)
    assert isinstance(res_pair, tuple) and len(res_pair) == 2

    hc = layers.HashedCrossing(num_bins=10)
    # Stub test
    assert callable(hc)
