"""Algebraic law and failure-branch tests for ``zero_keras.contracts`` (`KERAS_FRONTEND_CONTRACT`)."""

from __future__ import annotations

from ml_switcheroo_compiler.contracts import (
    SpatialLayout,
    StateParadigm,
    verify_checked_iso_laws,
)
from ml_switcheroo_ir.typeclasses import Err, Ok, Valid

from zero_keras.contracts import (
    KERAS_EQUALITY_WITNESSES,
    KERAS_FRONTEND_CONTRACT,
    KERAS_RNG_DISCIPLINE,
    KERAS_TENSOR_ISO,
    SEED_GENERATOR_EQ,
    build_keras_dialect_law_samples,
    functionalize_keras_layer,
    verify_keras_frontend_contract,
)
from zero_keras.core_layers import Layer, NestedTensorLike, WeightEntry
from zero_keras.layers.core import Dense
from zero_keras.ops.core import as_eager_tensor
from zero_keras.random import SeedGenerator
from zero_keras.tensors import KerasTensor, Variable
from zero_keras.typeclasses import COMPILER_TENSOR_EQ, KERAS_TENSOR_EQ
from zero_keras.types import ConfigValue, EvaluatedTensor, TensorLike


class _StatefulBufferLayer(Layer):
    """Test layer carrying both ``Variable`` and ``Tensor`` trainable and non-trainable state."""

    def __init__(self, mode: str = "single") -> None:
        """Initialize the stateful buffer test layer.

        Args:
            mode: Forward output structure mode (``"single"``, ``"tuple"``, ``"dict"``,
                ``"scalar"``, ``"sym_concrete"``, ``"sym_dynamic"``, ``"tuple_err"``, or ``"dict_err"``).
        """
        super().__init__(name="stateful_buffer_layer")
        self.mode: str = mode
        self.t_var: Variable = Variable("ones", shape=(2,), dtype="float32", trainable=True)
        self.nt_var: Variable = Variable("zeros", shape=(2,), dtype="float32", trainable=False)
        self.t_raw: EvaluatedTensor = as_eager_tensor([2.0, 3.0], dtype="float32")
        self.nt_raw: EvaluatedTensor = as_eager_tensor([0.5, 0.5], dtype="float32")
        self.built = True

    @property
    def trainable_weights(self) -> list[WeightEntry]:
        """Return trainable ``Variable`` and ``Tensor`` weights.

        Returns:
            list[WeightEntry]: Trainable variables list.
        """
        return [self.t_var, self.t_raw]

    @property
    def non_trainable_weights(self) -> list[WeightEntry]:
        """Return non-trainable ``Variable`` and ``Tensor`` buffers.

        Returns:
            list[WeightEntry]: Non-trainable buffers list.
        """
        return [self.nt_var, self.nt_raw]

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Produce structured outputs in the configured ``mode``.

        Args:
            inputs: Primary input tensor.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Forward output in the configured ``mode``.
        """
        _ = args, kwargs
        x = as_eager_tensor(inputs if inputs is not None else [1.0, 1.0], dtype="float32")
        scaled = x * self.t_var._tensor + self.t_raw + self.nt_var._tensor + self.nt_raw
        if self.mode == "tuple":
            return (scaled, x)
        if self.mode == "scalar":
            return 3.5
        if self.mode == "sym_concrete":
            return KerasTensor(shape=(2,), dtype="float32", data=scaled)
        if self.mode == "sym_dynamic":
            return KerasTensor(shape=(None, 2), dtype="float32")
        if self.mode == "tuple_err":
            return (scaled, KerasTensor(shape=(None, 2), dtype="float32"))
        return scaled


def test_keras_frontend_dialect_contract_laws() -> None:
    """Verify ``KERAS_FRONTEND_CONTRACT`` metadata and all 5 algebraic dialect laws."""
    assert KERAS_FRONTEND_CONTRACT.dialect_name == "keras"
    assert KERAS_FRONTEND_CONTRACT.spatial_layout is SpatialLayout.NHWC
    assert KERAS_FRONTEND_CONTRACT.state_paradigm is StateParadigm.STATEFUL_OOP

    samples = build_keras_dialect_law_samples()
    assert len(samples.frontend_tensors) == 2
    assert KERAS_EQUALITY_WITNESSES.dtype_eq.eq("float32", "float32")

    iso_check = verify_checked_iso_laws(
        KERAS_TENSOR_ISO,
        KERAS_TENSOR_EQ,
        COMPILER_TENSOR_EQ,
        samples.frontend_tensors,
        samples.compiler_tensors,
    )
    assert isinstance(iso_check, Valid)

    full_check = verify_keras_frontend_contract()
    assert isinstance(full_check, Valid)


def test_keras_tensor_iso_and_rng_discipline_branches() -> None:
    """Verify ``KERAS_TENSOR_ISO`` and ``KERAS_RNG_DISCIPLINE`` on backed, unbacked, dynamic, and invalid inputs."""
    # KerasTensor backed by raw Python sequence (non-Tensor data)
    kt_list = KerasTensor(shape=(2,), dtype="float32", data=[1.5, 2.5])
    lifted_list = KERAS_TENSOR_ISO.to_target(kt_list)
    assert isinstance(lifted_list, Ok)
    assert tuple(lifted_list.value.shape) == (2,)

    # Concrete unbacked KerasTensor materializes to zeros
    kt_concrete = KerasTensor(shape=(2, 3), dtype="float32")
    lifted_concrete = KERAS_TENSOR_ISO.to_target(kt_concrete)
    assert isinstance(lifted_concrete, Ok)
    assert tuple(lifted_concrete.value.shape) == (2, 3)

    # Dynamic unbacked KerasTensor returns Err(FrontendLiftFault)
    kt_dynamic = KerasTensor(shape=(None, 3), dtype="float32")
    assert isinstance(KERAS_TENSOR_ISO.to_target(kt_dynamic), Err)

    # RNG discipline laws & failure branches
    g1 = SeedGenerator(seed=7)
    g2 = SeedGenerator(seed=7)
    assert SEED_GENERATOR_EQ.eq(g1, g2)
    assert isinstance(KERAS_RNG_DISCIPLINE.split_key(g1, 0), Err)
    split_res = KERAS_RNG_DISCIPLINE.split_key(g1, 3)
    assert isinstance(split_res, Ok)
    assert len(split_res.value) == 3

    canon_res = KERAS_RNG_DISCIPLINE.to_canonical_seed(g1)
    assert isinstance(canon_res, Ok)
    roundtrip_res = KERAS_RNG_DISCIPLINE.from_canonical_seed(canon_res.value)
    assert isinstance(roundtrip_res, Ok)
    assert SEED_GENERATOR_EQ.eq(roundtrip_res.value, g1)

    empty_seed = as_eager_tensor([], dtype="int32")
    assert isinstance(KERAS_RNG_DISCIPLINE.from_canonical_seed(empty_seed), Err)


def test_functionalize_keras_layer_all_branches() -> None:
    """Verify ``functionalize_keras_layer`` and ``_output_to_tensor_tree`` across all success and ``Err`` paths."""
    from zero_keras.contracts import _output_to_tensor_tree

    # Direct _output_to_tensor_tree mapping & None branches (valid & Err)
    t_leaf = as_eager_tensor([1.0, 2.0], dtype="float32")
    valid_map_res = _output_to_tensor_tree({"a": t_leaf})
    assert isinstance(valid_map_res, Ok)
    err_map_res = _output_to_tensor_tree({"a": KerasTensor(shape=(None, 2), dtype="float32")})
    assert isinstance(err_map_res, Err)
    assert isinstance(_output_to_tensor_tree(None), Err)

    # Unbuilt layer returns Err
    unbuilt = Dense(3, name="unbuilt_dense")
    assert isinstance(functionalize_keras_layer(unbuilt), Err)

    # Stateful layer with Variable + Tensor + KerasTensor trainable and non-trainable state
    sym_lyr = _StatefulBufferLayer(mode="single")
    sym_kt_t = KerasTensor(shape=(2,), dtype="float32", data=as_eager_tensor([1.0, 2.0]))
    sym_kt_nt = KerasTensor(shape=(2,), dtype="float32", data=as_eager_tensor([0.0, 0.0]))
    sym_lyr.t_raw = sym_kt_t  # exercise KerasTensor branch in _reconstruct
    sym_lyr.nt_raw = sym_kt_nt
    sym_fn_res = functionalize_keras_layer(sym_lyr)
    assert isinstance(sym_fn_res, Ok)
    assert isinstance(
        sym_fn_res.value.reconstruct(
            sym_fn_res.value.trainable_params,
            sym_fn_res.value.non_trainable_buffers,
        ),
        Ok,
    )

    for mode in ("single", "tuple", "scalar", "sym_concrete"):
        lyr = _StatefulBufferLayer(mode=mode)
        fn_res = functionalize_keras_layer(lyr)
        assert isinstance(fn_res, Ok)
        fm = fn_res.value
        fwd_res = fm.pure_forward(
            fm.trainable_params,
            fm.non_trainable_buffers,
            (as_eager_tensor([1.0, 2.0], dtype="float32"),),
        )
        assert isinstance(fwd_res, Ok)

    # Failure branches in _reconstruct and _pure_forward
    base_lyr = _StatefulBufferLayer(mode="single")
    fm_ok = functionalize_keras_layer(base_lyr)
    assert isinstance(fm_ok, Ok)
    fm_bundle = fm_ok.value

    # 1. Non-mapping params / buffers
    assert isinstance(fm_bundle.reconstruct((), fm_bundle.non_trainable_buffers), Err)
    assert isinstance(
        fm_bundle.pure_forward((), fm_bundle.non_trainable_buffers, (t_leaf,)),
        Err,
    )
    # 2. Trainable param arity mismatch
    assert isinstance(fm_bundle.reconstruct({}, fm_bundle.non_trainable_buffers), Err)
    # 3. Non-trainable buffer arity mismatch
    assert isinstance(fm_bundle.reconstruct(fm_bundle.trainable_params, {}), Err)
    # 4. Non-Tensor leaf in params
    assert isinstance(
        fm_bundle.reconstruct(
            {"param_0": (), "param_1": t_leaf},
            fm_bundle.non_trainable_buffers,
        ),
        Err,
    )
    # 5. Non-Tensor leaf in buffers
    assert isinstance(
        fm_bundle.reconstruct(
            fm_bundle.trainable_params,
            {"buffer_0": (), "buffer_1": t_leaf},
        ),
        Err,
    )
    # 6. Dynamic symbolic forward output -> Err
    for bad_mode in ("sym_dynamic", "tuple_err"):
        bad_lyr = _StatefulBufferLayer(mode=bad_mode)
        bad_fm = functionalize_keras_layer(bad_lyr)
        assert isinstance(bad_fm, Ok)
        assert isinstance(
            bad_fm.value.pure_forward(
                bad_fm.value.trainable_params,
                bad_fm.value.non_trainable_buffers,
                (t_leaf,),
            ),
            Err,
        )
