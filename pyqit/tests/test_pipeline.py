import copy
from functools import partial

import numpy as np
import pennylane as qml
import pytest

import pyqit
from pyqit.ansatzes import CNOTLadderAnsatz
from pyqit.core.embeddings import (
    AmplitudeEmbedding,
    HadamardAngleEmbedding,
    ZZFeatureMap,
)
from pyqit.core.pipeline import PipelineStage, QuantumPipeline
from pyqit.core.trainer import Trainer
from pyqit.data.datamodule import DataModule
from pyqit.models import (
    DataReuploadingClassifier,
    DressedQuantumClassifier,
    VQCRegressor,
)
from pyqit.models.classification.vqc import VQCClassifier
from pyqit.models.layers import DenseClassifier, DenseLayer, QuantumLayer
from pyqit.tests.utils import (
    BACKENDS,
    _as_input,
    _data,
    _mse_gradient,
    _record_inputs,
    _require,
    _rows,
)
from pyqit.utils.diagnostic import check_barren_plateau
from pyqit.utils.utils import _qnode_of, _snapshot_weights, _to_numpy


def _vqc(n_qubits=2, **kwargs):
    return VQCClassifier(n_qubits=n_qubits, n_layers=1, **kwargs)


def _dressed(**kwargs):
    return DressedQuantumClassifier(n_features=3, n_qubits=2, n_layers=2, **kwargs)


def _reuploading(**kwargs):
    return DataReuploadingClassifier(n_features=3, n_qubits=2, n_layers=2, **kwargs)


def _changed(before, model):
    after = _snapshot_weights(model)
    return any(not np.allclose(before[k], after[k]) for k in before)


def _trainer(**kwargs):
    return Trainer(max_epochs=1, verbose=0, **kwargs)


def _hybrid(n_features=3, trainable=True, passthrough=False, **circuit):
    """Dense, circuit, dense: the hybrid network, as three jointly trained stages."""
    return QuantumPipeline(
        [
            ("pre", DenseLayer(n_features, 2, activation="tanh")),
            PipelineStage(
                QuantumLayer(n_qubits=2, n_layers=1, **circuit),
                name="q",
                trainable=trainable,
                passthrough=passthrough,
            ),
            ("head", DenseClassifier(4 if passthrough else 2)),
        ],
        fit_mode="joint",
    )


def _regression_data(n_samples=24, n_features=3):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(n_samples, n_features))
    return X, np.sin(X[:, 0]) * 0.5


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_regressor_head_makes_the_pipeline_a_regressor(backend):
    """No accuracy is scored and predictions are the head's raw output."""
    _require(backend)
    X, y = _regression_data()
    dm = DataModule(X, y, split=(0.5, 0.25, 0.25), batch_size=8, seed=0)
    pyqit.set_seed(0)
    pipe = QuantumPipeline(
        [("pre", DenseLayer(3, 2, activation="tanh")), VQCRegressor(n_qubits=2)],
        fit_mode="joint",
    )
    trainer = _trainer(seed=0)

    history = trainer.fit(pipe, dm)
    preds = trainer.predict(pipe, dm)

    assert np.isnan(history.train_acc[-1]) and np.isnan(history.val_acc[-1])
    assert np.isnan(trainer.test(pipe, dm)["test_acc"])
    raw = _to_numpy(pipe.forward(_as_input(dm.X_test, backend))).ravel()
    np.testing.assert_allclose(_to_numpy(preds).ravel(), raw, atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_ensemble_of_regressors_predicts_the_mean_of_their_outputs(backend):
    _require(backend)
    X, y = _regression_data()
    pyqit.set_seed(0)
    members = [VQCRegressor(n_qubits=3, n_layers=1) for _ in range(2)]
    ensemble = QuantumPipeline(members, mode="ensemble")

    def predict(model):
        dm = DataModule(X, y, split=(0.0, 0.0, 1.0))
        return np.ravel(Trainer(verbose=0).predict(model, dm, return_format="numpy"))

    together = predict(ensemble)

    np.testing.assert_allclose(
        together, np.mean([predict(m) for m in members], 0), atol=1e-5
    )
    assert not set(np.unique(together)) <= {0.0, 1.0}


@pytest.mark.parametrize("backend", BACKENDS)
def test_bp_check_on_a_joint_hybrid_samples_its_quantum_stage(backend):
    """The floor comes from the circuit stage; dense weights are held, not drawn."""
    _require(backend)
    X, y = _data(n_features=3)
    dm = DataModule(X, y, split=(0.5, 0.25, 0.25), batch_size=8, seed=0)
    pyqit.set_seed(0)
    hybrid = _hybrid()
    _trainer(check_bp=True, bp_samples=2).fit(hybrid, dm)

    result = check_barren_plateau(hybrid, dm, num_samples=4, plot=False)

    assert result.n_qubits == 2
    assert set(result.layer_variances) == set(hybrid.weights)
    assert result.quantum_variance == result.layer_variances["q.main_circuit.weights"]
    assert result.classical_variance is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_joint_hybrid_learns_and_trains_the_stage_before_a_frozen_circuit(backend):
    """The loss sits after the last stage, so reaching `pre` means crossing `q`."""
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data(n_samples=40, n_features=3)
    pipe = _hybrid(trainable=False)
    before = {name: _snapshot_weights(stage.model) for name, stage in pipe.steps}
    dm = DataModule(X, y, normalize="minmax", split=(0.8, 0.0, 0.2))

    history = Trainer(max_epochs=8, learning_rate=0.1, verbose=0, batch_size=40).fit(
        pipe, dm
    )

    moved = {name: _changed(before[name], stage.model) for name, stage in pipe.steps}
    assert moved == {"pre": True, "q": False, "head": True}
    assert history.train_loss[-1] < history.train_loss[0]
    probs = np.ravel(_to_numpy(pipe.forward(_as_input(dm.X_test, backend))))
    assert Trainer(verbose=0, batch_size=40).test(pipe, dm)["test_loss"] == (
        pytest.approx(np.mean((probs - dm.y_test.ravel()) ** 2), rel=1e-5)
    )
    preds = Trainer(verbose=0).predict(
        pipe, dm.for_prediction(X[:5]), return_format="numpy"
    )
    assert preds.shape == (5,)
    assert set(np.unique(preds)) <= {0, 1}


def test_dressed_circuit_stage_equals_the_reference_circuit_of_mari_et_al():
    """`quantum_net` of PennyLane's transfer-learning demo, on the same features."""
    _require("pennylane")
    pyqit.set_seed(0)
    n, depth = 3, 2
    circuit = QuantumLayer(
        n_qubits=n,
        n_layers=depth,
        ansatz=CNOTLadderAnsatz,
        encoder=HadamardAngleEmbedding,
    )
    head = DenseClassifier(n)
    head_saw = _record_inputs(head)
    features = np.tanh(np.random.default_rng(0).normal(size=(4, n)))
    q_weights = np.asarray(circuit.weights["main_circuit.weights"])

    @qml.qnode(qml.device("default.qubit", wires=n))
    def quantum_net(q_in):
        for w in range(n):
            qml.Hadamard(wires=w)
        for w in range(n):
            qml.RY(q_in[w], wires=w)
        for k in range(depth):
            for i in range(0, n - 1, 2):
                qml.CNOT(wires=[i, i + 1])
            for i in range(1, n - 1, 2):
                qml.CNOT(wires=[i, i + 1])
            for w in range(n):
                qml.RY(q_weights[k, w], wires=w)
        return [qml.expval(qml.PauliZ(w)) for w in range(n)]

    Trainer(verbose=0).predict(
        QuantumPipeline([circuit, head]),
        DataModule(features, np.zeros(4), split=(0.0, 0.0, 1.0)),
    )

    reference = np.array([quantum_net(row * np.pi / 2) for row in features])
    np.testing.assert_allclose(head_saw[0], reference, atol=1e-9)


def test_joint_gradient_is_the_same_under_autograd_and_torch():
    """Two autodiff engines agree on every stage's gradient, passthrough included."""
    X, y = _data(n_samples=6, n_features=3)
    grads = []
    for backend in BACKENDS:
        _require(backend)
        pyqit.set_seed(0)
        grads.append(_mse_gradient(_hybrid(passthrough=True), X, y))

    assert np.abs(grads[0][:6]).min() > 0
    np.testing.assert_allclose(grads[0], grads[1], atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "build, n_shifted",
    [
        pytest.param(_dressed, 4 + 2, id="dressed"),
        pytest.param(_reuploading, 12 - 3, id="reuploading"),
        pytest.param(_hybrid, 6 + 2, id="angle-pipeline"),
        pytest.param(partial(_hybrid, encoder=ZZFeatureMap), 6 + 6, id="zz-pipeline"),
    ],
)
def test_parameter_shift_matches_backprop_when_the_circuit_input_is_trainable(
    backend, build, n_shifted
):
    """Each row costs one circuit, plus two per trained angle.

    The re-uploading circuit's last rotation on the unmeasured wire is not shifted.
    """
    _require(backend)
    X, y = _data(n_samples=3, n_features=3)
    models = []
    for method in ("backprop", "parameter-shift"):
        pyqit.set_seed(0)
        models.append(build(diff_method=method))
    device = next(q.device for q in map(_qnode_of, models[1]._qnodes.values()) if q)

    with qml.Tracker(device) as tracker:
        shifted = _mse_gradient(models[1], X, y)

    np.testing.assert_allclose(shifted, _mse_gradient(models[0], X, y), atol=1e-10)
    assert tracker.totals["executions"] == len(X) * (1 + 2 * n_shifted)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("build", [_dressed, _reuploading])
def test_models_with_a_trainable_circuit_input_train_on_shots(backend, build):
    """Hardware and shot-based simulators only offer parameter-shift."""
    _require(backend)
    X, y = _data(n_samples=12, n_features=3)
    model = build(shots=200)
    before = _snapshot_weights(model)

    history = _trainer(check_bp=True, bp_samples=2).fit(
        model, DataModule(X, y, split=(0.5, 0.25, 0.25), batch_size=4, seed=0)
    )

    assert np.isfinite(history.train_loss + history.val_loss).all()
    after = _snapshot_weights(model)
    assert all(not np.allclose(before[k], after[k]) for k in before)


@pytest.mark.parametrize("backend", BACKENDS)
def test_frozen_backbone_trains_only_the_head_then_predicts_raw_rows(backend):
    """The tutorial's flow: a multi-class backbone's outputs feed a binary head."""
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data(n_features=3)
    backbone, head = _vqc(3, n_classes=3), _vqc(3)
    backbone_before, head_before = _snapshot_weights(backbone), _snapshot_weights(head)
    pipe = QuantumPipeline(
        [PipelineStage(backbone, trainable=False), PipelineStage(head)],
        fit_mode="frozen_backbone",
    )

    dm = DataModule(X, y)
    _trainer().fit(pipe, dm)

    assert not _changed(backbone_before, backbone)
    assert _changed(head_before, head)
    preds = Trainer(verbose=0).predict(
        pipe, dm.for_prediction(X[:5]), return_format="numpy"
    )
    assert len(preds) == 5
    assert set(np.unique(preds)) <= {0, 1}


@pytest.mark.parametrize("backend", BACKENDS)
def test_sequential_greedy_trains_every_stage_except_frozen_ones(backend):
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data()
    first, middle, last = _vqc(), _vqc(), _vqc()
    before = [_snapshot_weights(m) for m in (first, middle, last)]
    pipe = QuantumPipeline(
        [
            PipelineStage(first),
            PipelineStage(middle, trainable=False),
            PipelineStage(last),
        ]
    )

    _trainer().fit(pipe, DataModule(X, y))

    assert [_changed(b, m) for b, m in zip(before, (first, middle, last))] == [
        True,
        False,
        True,
    ]


@pytest.mark.parametrize("backend", BACKENDS)
def test_predict_on_raw_rows_feeds_the_first_stage_the_preprocessed_split(backend):
    """for_prediction() carries the fitted normalizer; each stage is then prescaled."""
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data(n_samples=30)
    pipe = QuantumPipeline([_vqc(), _vqc()])
    dm = DataModule(X * 10 + 5, y, normalize="minmax", seed=1)
    _trainer().fit(pipe, dm)
    raw_test = DataModule(X * 10 + 5, y, seed=1).setup().X_test
    seen = _record_inputs(pipe[0].model)

    Trainer(verbose=0).predict(pipe, dm.for_prediction(raw_test))

    np.testing.assert_allclose(np.concatenate(seen), dm.X_test * np.pi, rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_trainer_predict_prescales_a_pipelines_first_stage(backend):
    """The pipeline's DataModule is never prescaled, so the pipeline must do it."""
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data()
    first = _vqc()
    pipe = QuantumPipeline([first, _vqc()])
    seen = _record_inputs(first)

    Trainer(verbose=0).predict(pipe, DataModule(X, y, split=(0.0, 0.0, 1.0)))

    np.testing.assert_allclose(np.concatenate(seen), X * np.pi, rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_pipeline_test_agrees_with_trainer_predict_on_the_test_split(backend):
    """The pipeline's own accuracy must match counting its predictions by hand."""
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data(n_samples=40)
    dm = DataModule(X, y, split=(0.6, 0.2, 0.2), batch_size=8)
    pipe = QuantumPipeline(
        [PipelineStage(_vqc(), trainable=False), PipelineStage(_vqc())],
        fit_mode="frozen_backbone",
    )
    _trainer().fit(pipe, dm)

    metrics = Trainer(verbose=0).test(pipe, dm)
    val_metrics = Trainer(verbose=0).validate(pipe, dm)

    preds = np.ravel(_to_numpy(Trainer(verbose=0).predict(pipe, dm)))
    expected_acc = np.mean(preds.astype(int) == dm.y_test.astype(int).ravel())
    assert metrics["test_acc"] == pytest.approx(expected_acc)
    assert set(val_metrics) == {"val_loss", "val_acc"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_passthrough_hands_the_head_the_backbones_input_unchanged(backend):
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data()
    backbone, head = _vqc(2), _vqc(3)
    backbone_saw, head_saw = _record_inputs(backbone), _record_inputs(head)
    pipe = QuantumPipeline([PipelineStage(backbone, passthrough=True), head])

    Trainer(verbose=0).predict(pipe, DataModule(X, y, split=(0.0, 0.0, 1.0)))

    np.testing.assert_allclose(head_saw[0][:, :2], backbone_saw[0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_amplitude_encoded_stages_receive_unit_norm_states(backend):
    """Both the first stage and a downstream one are padded to 2**n and normalized."""
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data(n_features=4)
    backbone = _vqc(2, encoder=AmplitudeEmbedding, n_classes=3)
    head = _vqc(2, encoder=AmplitudeEmbedding)
    backbone_saw, head_saw = _record_inputs(backbone), _record_inputs(head)
    pipe = QuantumPipeline(
        [PipelineStage(backbone, trainable=False), head], fit_mode="frozen_backbone"
    )

    dm = DataModule(X, y)
    _trainer().fit(pipe, dm)
    Trainer(verbose=0).predict(pipe, dm.for_prediction(X[:5]))

    assert backbone_saw and head_saw
    for batch in backbone_saw + head_saw:
        assert batch.shape[1] == 4
        np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1.0, rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "n_classes, aggregation",
    [
        (2, "mean"),
        (2, "vote"),
        (3, "mean"),
        (3, "vote"),
    ],
)
def test_ensemble_of_identical_models_predicts_like_the_model(
    n_classes, aggregation, backend
):
    """The mean or majority of copies of one model is that model's own answer."""
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data()
    model = _vqc(n_classes=n_classes)
    pipe = QuantumPipeline(
        [model, copy.deepcopy(model), copy.deepcopy(model)],
        mode="ensemble",
        aggregation=aggregation,
    )

    alone = Trainer(verbose=0).predict(
        model, DataModule(X, y, split=(0.0, 0.0, 1.0)), return_format="numpy"
    )

    together = Trainer(verbose=0).predict(
        pipe, DataModule(X, y, split=(0.0, 0.0, 1.0)), return_format="numpy"
    )

    np.testing.assert_array_equal(np.ravel(together), np.ravel(alone))


@pytest.mark.parametrize("backend", BACKENDS)
def test_first_stage_can_read_a_column_subset_of_wider_data(backend):
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data(n_features=4)
    first = _vqc(2)
    pipe = QuantumPipeline([PipelineStage(first, input_slice=[2, 3]), _vqc()])
    dm = DataModule(X, y)
    _trainer().fit(pipe, dm)
    seen = _record_inputs(first)

    Trainer(verbose=0).predict(pipe, dm.for_prediction(X[:3]))

    np.testing.assert_allclose(np.concatenate(seen), X[:3, [2, 3]] * np.pi, rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fine_tuning_a_clone_leaves_the_original_untouched(backend):
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data()
    pipe = QuantumPipeline([_vqc(), _vqc()])
    _trainer().fit(pipe, DataModule(X, y))
    fitted = [_snapshot_weights(stage.model) for _, stage in pipe.steps]

    clone = pipe.clone()
    _trainer().fit(clone, DataModule(X, y))

    assert not any(_changed(w, s.model) for w, (_, s) in zip(fitted, pipe.steps))
    assert all(_changed(w, s.model) for w, (_, s) in zip(fitted, clone.steps))


@pytest.mark.parametrize("backend", BACKENDS)
def test_learning_rate_per_group_moves_only_the_group_it_names(backend):
    """A hybrid's circuit and dense layers train at their own rates."""
    _require(backend)
    pyqit.set_seed(0)
    X, y = _data(n_samples=16, n_features=3)
    pipe = _hybrid()
    before = _snapshot_weights(pipe)
    groups = pipe.weight_groups()
    assert {n: g["kind"] for n, g in groups.items()} == {
        "pre": "classical",
        "q": "quantum",
        "head": "classical",
    }
    keys = {
        kind: [k for g in groups.values() if g["kind"] == kind for k in g["keys"]]
        for kind in ("quantum", "classical")
    }

    Trainer(
        max_epochs=1,
        learning_rate={"quantum": 0.0, "classical": 0.1},
        verbose=0,
        batch_size=16,
    ).fit(pipe, DataModule(X, y, normalize="minmax", split=(0.8, 0.0, 0.2)))

    after = _snapshot_weights(pipe)
    assert all(np.allclose(before[k], after[k]) for k in keys["quantum"])
    assert all(not np.allclose(before[k], after[k]) for k in keys["classical"])


def _fit_sequence_hybrid(backend):
    _require(backend)
    pyqit.set_seed(0)
    pipe = QuantumPipeline(
        [
            ("pre", DenseLayer(2, 1, activation="tanh")),
            ("q", QuantumLayer(n_qubits=3, n_layers=1)),
            ("head", DenseClassifier(3)),
        ],
        fit_mode="joint",
    )
    before = _snapshot_weights(pipe)
    X, y = _rows((24, 3, 2))
    dm = DataModule(X, y, normalize="minmax", batch_size=8)
    history = Trainer(max_epochs=2, verbose=0).fit(pipe, dm)
    return pipe, before, history


@pytest.mark.parametrize("backend", BACKENDS)
def test_sequence_hybrid_trains_through_the_flatten(backend):
    """A dense stage sees (t, f); gradients cross the flatten into the circuit."""
    pipe, before, _ = _fit_sequence_hybrid(backend)

    after = _snapshot_weights(pipe)
    assert all(not np.allclose(before[k], after[k]) for k in before)


def test_sequence_hybrid_agrees_across_backends():
    pytest.importorskip("lightning")
    _, _, pennylane = _fit_sequence_hybrid("pennylane")
    _, _, torch = _fit_sequence_hybrid("torch")

    np.testing.assert_allclose(pennylane.train_loss, torch.train_loss, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("input_slice", [[0], 0], ids=["list", "int"])
def test_input_slice_selects_features_not_positions(backend, input_slice):
    """On (n, 2, 2) both axes fit, so slicing axis 1 would not raise."""
    _require(backend)
    X, _ = _rows((4, 2, 2))
    stage = DenseLayer(1, 1)
    seen = _record_inputs(stage)
    pipe = QuantumPipeline(
        [PipelineStage(stage, input_slice=input_slice), DenseLayer(1, 1)]
    )

    pipe.forward(_as_input(X, backend))

    np.testing.assert_allclose(seen[0], X[..., [0]], rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_passthrough_joins_on_the_feature_axis(backend):
    """With f == k, joining on axis 1 would double the time steps and not raise."""
    _require(backend)
    X, _ = _rows((4, 3, 2))
    head = DenseLayer(4, 1)
    seen = _record_inputs(head)
    pipe = QuantumPipeline([PipelineStage(DenseLayer(2, 2), passthrough=True), head])

    pipe.forward(_as_input(X, backend))

    assert seen[0].shape == (4, 3, 4)
    np.testing.assert_allclose(seen[0][..., :2], X, rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_multi_target_head_trains_with_no_accuracy(backend):
    """Two targets per row have no hard label to count, so accuracy is NaN."""
    _require(backend)
    X, _ = _regression_data()
    y = np.stack([X[:, 0], X[:, 1] - X[:, 2]], axis=1)
    pyqit.set_seed(0)
    pipe = QuantumPipeline([("head", DenseLayer(3, 2))], fit_mode="joint")

    history = Trainer(max_epochs=8, learning_rate=0.1, verbose=0).fit(
        pipe, DataModule(X, y)
    )

    assert history.train_loss[-1] < history.train_loss[0]
    assert np.isnan(history.train_acc).all() and np.isnan(history.val_acc).all()
