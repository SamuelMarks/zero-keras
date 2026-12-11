"""Pure-Python symbolic operation graph traversal utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from zero_keras.ops.core import compute_shape_propagation
from zero_keras.types import (
    LayerProtocol,
    TensorLike,
)


@runtime_checkable
class _InboundNodeProtocol(Protocol):
    """Structural protocol for symbolic ``Node`` records exposing ``input_tensors``."""

    input_tensors: TensorLike | Sequence[TensorLike]
    operation: LayerProtocol | TensorLike | None


@runtime_checkable
class _HasHistoryNodeProtocol(Protocol):
    """Structural protocol for symbolic tensors carrying a ``_keras_history`` node reference."""

    _keras_history: _InboundNodeProtocol | None


def _collect_tensor_leaves(item: TensorLike | Sequence[TensorLike]) -> list[TensorLike]:
    """Flatten a single tensor or nested list/tuple of tensors into leaf items.

    Args:
        item: Single tensor or nested list/tuple of tensors.

    Returns:
        list[TensorLike]: Flattened list of tensor leaves.
    """
    if isinstance(item, (list, tuple)):
        leaves: list[TensorLike] = []
        for elem in item:
            leaves.extend(_collect_tensor_leaves(elem))
        return leaves
    return [item]


def get_source_inputs(
    tensor: TensorLike,
    layer: LayerProtocol | TensorLike | None = None,
    node_index: int | None = None,
) -> list[TensorLike]:
    """Return the list of root input tensors necessary to compute ``tensor``.

    Args:
        tensor: Reference symbolic tensor or nested sequence of symbolic tensors.
        layer: Optional origin layer filter.
        node_index: Optional inbound node index on ``layer``.

    Returns:
        list[TensorLike]: Deduplicated list of root source input tensors in discovery order.
    """
    _ = layer, node_index
    queue: list[TensorLike] = _collect_tensor_leaves(tensor)
    roots: list[TensorLike] = []
    visited: set[int] = set()

    idx = 0
    while idx < len(queue):
        cur = queue[idx]
        cur_cand: TensorLike | _HasHistoryNodeProtocol = cur
        idx += 1
        cur_id = id(cur)
        if cur_id in visited:
            continue
        visited.add(cur_id)

        if isinstance(cur_cand, _HasHistoryNodeProtocol) and cur_cand._keras_history is not None:
            parents = _collect_tensor_leaves(cur_cand._keras_history.input_tensors)
            non_self = [p for p in parents if id(p) != cur_id]
            if non_self:
                queue.extend(non_self)
                continue

        roots.append(cur)

    return roots


__all__ = ["compute_shape_propagation", "get_source_inputs"]
