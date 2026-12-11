"""Nested structure (PyTree) manipulation utilities for zero_keras."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Union

from zero_keras.types import ConfigValue, NestedTensor

TreeValue = Union[
    NestedTensor,
    None,
    Sequence["TreeValue"],
    Mapping[str, "TreeValue"],
]


class _MapToNoneSentinel:
    """Sentinel indicating that a mapped leaf should be replaced with None."""


MAP_TO_NONE: _MapToNoneSentinel = _MapToNoneSentinel()


def is_nested(structure: TreeValue) -> bool:
    """Return whether ``structure`` is a nested container (list, tuple, or dict).

    Args:
        structure: Candidate value to inspect.

    Returns:
        bool: True if ``structure`` is a list, tuple, or dict.
    """
    return isinstance(structure, (list, tuple, dict))


def flatten_with_path(
    structure: TreeValue,
) -> Sequence[tuple[tuple[str | int, ...], TreeValue]]:
    """Flatten a nested structure into ``(path, leaf)`` pairs.

    Args:
        structure: Nested structure to flatten.

    Returns:
        Sequence[tuple[tuple[str | int, ...], TreeValue]]: Path-qualified leaf list.
    """
    results: list[tuple[tuple[str | int, ...], TreeValue]] = list()

    def _walk(node: TreeValue, path: tuple[str | int, ...]) -> None:
        """Recursively collect ``(path, leaf)`` pairs from ``node``.

        Args:
            node: Current node in the structure.
            path: Tuple of keys/indices leading to ``node``.
        """
        if isinstance(node, dict):
            for k in sorted(node.keys()):
                _walk(node[k], (*path, str(k)))
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, (*path, idx))
        else:
            results.append((path, node))

    _walk(structure, ())
    return results


def flatten(structure: TreeValue) -> Sequence[TreeValue]:
    """Flatten a nested structure into a flat list of leaves.

    Args:
        structure: Nested structure to flatten.

    Returns:
        Sequence[TreeValue]: Flat list of leaf elements.
    """
    out: list[TreeValue] = list()
    for _, leaf in flatten_with_path(structure):
        out.append(leaf)
    return out


def assert_same_structure(
    a: TreeValue,
    b: TreeValue,
    check_types: bool = True,
) -> None:
    """Assert that two nested structures have the same layout.

    Args:
        a: First nested structure.
        b: Second nested structure.
        check_types: Whether container types (list vs tuple) must match exactly.

    Raises:
        TypeError: If ``check_types=True`` and container types differ.
        ValueError: If nesting structure, sequence lengths, or dict keys differ.
    """
    a_nested = is_nested(a)
    b_nested = is_nested(b)
    if a_nested != b_nested:
        raise ValueError(f"Structures do not match: {a!r} vs {b!r}")
    if not a_nested:
        return
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)):
            if check_types:
                raise TypeError(f"Container types do not match: {type(a)} vs {type(b)}")
            raise ValueError(f"Structures do not match: {a!r} vs {b!r}")
        if set(a.keys()) != set(b.keys()):
            raise ValueError(
                f"Dictionary keys do not match: {sorted(a.keys())} vs {sorted(b.keys())}"
            )
        for k in sorted(a.keys()):
            assert_same_structure(a[k], b[k], check_types=check_types)
        return
    if check_types and (isinstance(a, list) != isinstance(b, list)):
        raise TypeError(f"Sequence types do not match: {type(a)} vs {type(b)}")
    seq_a: Sequence[TreeValue] = a if isinstance(a, (list, tuple)) else ()
    seq_b: Sequence[TreeValue] = b if isinstance(b, (list, tuple)) else ()
    if len(seq_a) != len(seq_b):
        raise ValueError(f"Sequence lengths do not match: {len(seq_a)} vs {len(seq_b)}")
    for item_a, item_b in zip(seq_a, seq_b):
        assert_same_structure(item_a, item_b, check_types=check_types)


def assert_same_paths(a: TreeValue, b: TreeValue) -> None:
    """Assert that two nested structures share identical key/index paths.

    Args:
        a: First nested structure.
        b: Second nested structure.

    Raises:
        ValueError: If leaf paths of ``a`` and ``b`` differ.
    """
    paths_a = [p for p, _ in flatten_with_path(a)]
    paths_b = [p for p, _ in flatten_with_path(b)]
    if paths_a != paths_b:
        raise ValueError(f"Structure paths do not match: {paths_a} vs {paths_b}")


def lists_to_tuples(structure: TreeValue) -> TreeValue:
    """Convert all lists in ``structure`` into tuples recursively.

    Args:
        structure: Input nested structure.

    Returns:
        TreeValue: Structure with lists replaced by tuples.
    """
    if isinstance(structure, dict):
        out_dict: dict[str, TreeValue] = {}
        for k, v in structure.items():
            out_dict[k] = lists_to_tuples(v)
        return out_dict
    if isinstance(structure, (list, tuple)):
        out_items: list[TreeValue] = list()
        for item in structure:
            out_items.append(lists_to_tuples(item))
        return tuple(out_items)
    return structure


def _normalize_mapped_leaf(val: TreeValue | _MapToNoneSentinel) -> TreeValue:
    """Convert ``MAP_TO_NONE`` sentinel results into ``None``.

    Args:
        val: Raw mapped leaf value.

    Returns:
        TreeValue: ``None`` if ``val is MAP_TO_NONE``, else ``val``.
    """
    if isinstance(val, _MapToNoneSentinel):
        return None
    return val


def map_structure(
    func: Callable[..., TreeValue | _MapToNoneSentinel],
    *structures: TreeValue,
    none_is_leaf: bool = False,
    **kwargs: ConfigValue,
) -> TreeValue:
    """Apply ``func`` to each leaf across ``structures``.

    Args:
        func: Callable applied to corresponding leaves.
        *structures: One or more nested structures with matching layout.
        none_is_leaf: Whether ``None`` is treated as a leaf value.
        **kwargs: Additional configuration options.

    Returns:
        TreeValue: New nested structure containing mapped leaves.

    Raises:
        ValueError: If no structures are provided or structures do not match.
    """
    _ = none_is_leaf, kwargs
    if not structures:
        raise ValueError("Must provide at least one structure to map_structure.")
    first = structures[0]
    for other in structures[1:]:
        assert_same_structure(first, other, check_types=False)

    if isinstance(first, dict):
        out_dict: dict[str, TreeValue] = {}
        for k in sorted(first.keys()):
            child_args: list[TreeValue] = [
                s[k] if isinstance(s, dict) else None for s in structures
            ]
            out_dict[k] = map_structure(func, *child_args)
        return out_dict
    if isinstance(first, (list, tuple)):
        out_items: list[TreeValue] = list()
        for idx in range(len(first)):
            seq_args: list[TreeValue] = [
                s[idx] if isinstance(s, (list, tuple)) else None for s in structures
            ]
            out_items.append(map_structure(func, *seq_args))
        return tuple(out_items) if isinstance(first, tuple) else out_items
    return _normalize_mapped_leaf(func(*structures))


def _is_shape_tuple(node: TreeValue) -> bool:
    """Return True if ``node`` is a tuple of ints/Nones representing a tensor shape.

    Args:
        node: Candidate structure node.

    Returns:
        bool: True if ``node`` is a shape tuple.
    """
    return isinstance(node, tuple) and all(isinstance(x, int) or x is None for x in node)


def map_shape_structure(
    func: Callable[..., TreeValue | _MapToNoneSentinel],
    *structures: TreeValue,
) -> TreeValue:
    """Apply ``func`` to shape tuples (or leaves) within ``structures``.

    Args:
        func: Mapping function to apply to each shape tuple.
        *structures: Input nested structures of shapes.

    Returns:
        TreeValue: Mapped shape structure.

    Raises:
        ValueError: If no structures are provided.
    """
    if not structures:
        raise ValueError("Must provide at least one structure to map_shape_structure.")
    first = structures[0]
    if _is_shape_tuple(first) or not is_nested(first):
        return _normalize_mapped_leaf(func(*structures))
    if isinstance(first, dict):
        out_dict: dict[str, TreeValue] = {}
        for k in sorted(first.keys()):
            child_args: list[TreeValue] = list()
            for s in structures:
                if isinstance(s, dict):
                    child_args.append(s[k])
            out_dict[k] = map_shape_structure(func, *child_args)
        return out_dict
    first_seq: Sequence[TreeValue] = first if isinstance(first, (list, tuple)) else ()
    out_items: list[TreeValue] = list()
    for idx in range(len(first_seq)):
        seq_args: list[TreeValue] = list()
        for s in structures:
            if isinstance(s, (list, tuple)):
                seq_args.append(s[idx])
        out_items.append(map_shape_structure(func, *seq_args))
    return out_items if isinstance(first, list) else tuple(out_items)


def map_structure_up_to(
    shallow_structure: TreeValue,
    func: Callable[..., TreeValue | _MapToNoneSentinel],
    *structures: TreeValue,
    **kwargs: ConfigValue,
) -> TreeValue:
    """Apply ``func`` up to the nesting depth of ``shallow_structure``.

    Args:
        shallow_structure: Template structure defining recursion depth.
        func: Callable applied at shallow leaves.
        *structures: Input structures to map.
        **kwargs: Additional keyword arguments.

    Returns:
        TreeValue: Mapped structure matching ``shallow_structure`` depth.

    Raises:
        ValueError: If no structures are provided or shallow layout mismatches.
    """
    _ = kwargs
    if not structures:
        raise ValueError("Must provide at least one structure to map_structure_up_to.")
    if not is_nested(shallow_structure):
        return _normalize_mapped_leaf(func(*structures))
    if isinstance(shallow_structure, dict):
        out_dict: dict[str, TreeValue] = {}
        for k in sorted(shallow_structure.keys()):
            child_args: list[TreeValue] = list()
            for s in structures:
                if not isinstance(s, dict) or k not in s:
                    raise ValueError(f"Structure {s!r} missing key {k!r}")
                child_args.append(s[k])
            out_dict[k] = map_structure_up_to(shallow_structure[k], func, *child_args)
        return out_dict
    shallow_seq: Sequence[TreeValue] = (
        shallow_structure if isinstance(shallow_structure, (list, tuple)) else ()
    )
    items: list[TreeValue] = list()
    for idx, sub_shallow in enumerate(shallow_seq):
        seq_args: list[TreeValue] = list()
        for s in structures:
            if not isinstance(s, (list, tuple)) or len(s) != len(shallow_seq):
                raise ValueError(
                    f"Structure {s!r} does not match shallow sequence {shallow_structure!r}"
                )
            seq_args.append(s[idx])
        items.append(map_structure_up_to(sub_shallow, func, *seq_args))
    return tuple(items) if isinstance(shallow_structure, tuple) else items


def pack_sequence_as(
    structure: TreeValue,
    flat_sequence: Sequence[TreeValue],
) -> TreeValue:
    """Pack ``flat_sequence`` into the layout of ``structure``.

    Args:
        structure: Target structure template.
        flat_sequence: Sequence of leaf elements.

    Returns:
        TreeValue: Repacked nested structure.

    Raises:
        ValueError: If ``flat_sequence`` has fewer or more elements than ``structure``.
    """
    cursor = [0]

    def _pack(template: TreeValue) -> TreeValue:
        """Consume elements from ``flat_sequence`` to populate ``template``.

        Args:
            template: Current template node.

        Returns:
            TreeValue: Populated structure node.
        """
        if isinstance(template, dict):
            out: dict[str, TreeValue] = {}
            for k in sorted(template.keys()):
                out[k] = _pack(template[k])
            return out
        if isinstance(template, (list, tuple)):
            out_items: list[TreeValue] = list()
            for item in template:
                out_items.append(_pack(item))
            return tuple(out_items) if isinstance(template, tuple) else out_items
        if cursor[0] >= len(flat_sequence):
            raise ValueError(
                f"Could not pack sequence: expected more elements than {len(flat_sequence)}."
            )
        val = flat_sequence[cursor[0]]
        cursor[0] += 1
        return val

    packed = _pack(structure)
    if cursor[0] != len(flat_sequence):
        raise ValueError(
            f"Could not pack sequence: structure has {cursor[0]} leaves, "
            f"but flat_sequence has {len(flat_sequence)} elements."
        )
    return packed


def traverse(
    func: Callable[..., TreeValue | _MapToNoneSentinel],
    structure: TreeValue,
    top_down: bool = True,
) -> TreeValue:
    """Traverse ``structure`` applying visitor ``func``.

    Args:
        func: Visitor callable returning ``None`` to continue, ``MAP_TO_NONE`` to
            replace with ``None``, or a replacement subtree.
        structure: Nested structure to traverse.
        top_down: Whether to apply ``func`` before (True) or after (False) children.

    Returns:
        TreeValue: Traversed and potentially transformed structure.
    """
    if top_down:
        res = func(structure)
        if isinstance(res, _MapToNoneSentinel):
            return None
        if res is not None:
            return res

    if isinstance(structure, dict):
        out_dict: dict[str, TreeValue] = {}
        for k in sorted(structure.keys()):
            out_dict[k] = traverse(func, structure[k], top_down=top_down)
        traversed: TreeValue = out_dict
    elif isinstance(structure, (list, tuple)):
        out_items: list[TreeValue] = list()
        for item in structure:
            out_items.append(traverse(func, item, top_down=top_down))
        traversed = tuple(out_items) if isinstance(structure, tuple) else out_items
    else:
        traversed = structure

    if not top_down:
        res_post = func(traversed)
        if isinstance(res_post, _MapToNoneSentinel):
            return None
        if res_post is not None:
            return res_post
    return traversed


__all__ = [
    "MAP_TO_NONE",
    "TreeValue",
    "assert_same_paths",
    "assert_same_structure",
    "flatten",
    "flatten_with_path",
    "is_nested",
    "lists_to_tuples",
    "map_shape_structure",
    "map_structure",
    "map_structure_up_to",
    "pack_sequence_as",
    "traverse",
]
