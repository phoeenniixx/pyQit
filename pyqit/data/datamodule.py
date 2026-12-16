from collections.abc import Callable
import copy
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from pyqit.core.config import get_backend
from pyqit.data.utils import (
    _apply_prescale,
    _as_2d,
    _as_targets,
    _compose,
    _is_torch_transform,
    _make_torch_loader,
    _map_present,
    _Normalizer,
    _NumpyLoader,
)


class DataModule:
    """Lazy split, normalize, and prescale for a classical dataset.

    Nothing runs until `setup()`, which `Trainer.fit`/`.predict` call for you.
    Order is split, then stateful normalization fit on train only, then
    stateless quantum prescaling driven by the model's embedding.

    Parameters
    ----------
    X : array-like of shape (n_samples, ..., n_features)
        Sample axis first, feature axis last, any number of axes between:
        ``(n, h, w, c)`` images, ``(n, t, f)`` sequences. A 1-D ``X`` is one
        feature per sample. An embedding reads each sample flattened; a
        classical stage in front of it in a pipeline gets the axes as they are.
    y : array-like of shape (n_samples, ...)
        Sample axis first, the rest passed through untouched. Which shapes
        work depends on the loss.
    name : str, default "dataset"
    normalize : {"minmax", "zscore", "l2", "l1"}, optional
        ``minmax`` and ``zscore`` hold one statistic per feature, pooled over
        every other axis. ``l1`` and ``l2`` scale each whole sample to unit norm.
    split : tuple of float, default (0.70, 0.15, 0.15)
        Train, val, test fractions. Must sum to 1.0.
    stratify : bool, default False
        Needs a 1-D ``y``.
    seed : int, optional, default 42
    batch_size : int, default 32
    num_workers : int, default 0
        Torch backend only.
    transform : callable or list of callable, optional
    shuffle : bool, default True
    drop_last : bool, default False

    Examples
    --------
    >>> import pyqit
    >>> dm = pyqit.DataModule(X, y, normalize="minmax", batch_size=16)
    >>> history = pyqit.Trainer(max_epochs=10).fit(model, dm)  # doctest: +SKIP
    """

    _tags = {"object_type": "datamodule", "authors": "phoeenniixx"}

    _RECONFIGURABLE = (
        "normalize",
        "split",
        "stratify",
        "seed",
        "batch_size",
        "num_workers",
        "transform",
    )

    def __init__(
        self,
        X,
        y,
        name: str = "dataset",
        normalize: str | None = None,
        split: tuple = (0.70, 0.15, 0.15),
        stratify: bool = False,
        seed: int | None = 42,
        batch_size: int = 32,
        num_workers: int = 0,
        transform: Callable | list | None = None,
        shuffle: bool = True,
        drop_last: bool = False,
    ):
        self._validate(normalize, split)

        self.X_raw = _as_2d(X)
        self.y_raw = _as_targets(y, len(self.X_raw))
        self._x_ndim = self.X_raw.ndim
        self._x_shape = self.X_raw.shape[1:]

        self.name = name
        self.normalize = normalize
        self.split = tuple(split)
        self.stratify = stratify
        self.seed = seed
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.transform = transform
        self.shuffle = shuffle
        self.drop_last = drop_last

        self.encoder = None
        self.n_qubits = None

        self._backend = get_backend()
        self._normalizer = None
        self._torch_transform = None
        self._X_train = self._y_train = None
        self._X_val = self._y_val = None
        self._X_test = self._y_test = None
        self._split_idx = None
        self._predict_only = False
        self._is_setup = False

    @staticmethod
    def _validate(normalize, split):
        if normalize is not None and normalize not in _Normalizer.METHODS:
            raise ValueError(
                f"normalize={normalize!r} not supported.\n"
                f"Numpy normalizers: {_Normalizer.METHODS}\n"
                f"For torch transforms pass them via transform=."
            )
        if len(split) != 3:
            raise ValueError(
                f"split must be a 3-tuple (train, val, test), got {split!r}."
            )
        train, val, test = split
        if abs(train + val + test - 1.0) > 1e-6:
            raise ValueError(
                f"split fractions must sum to 1.0, "
                f"got {train + val + test:.6f} ({train}, {val}, {test})."
            )
        if train <= 0 and val <= 0 and test <= 0:
            raise ValueError("At least one fraction must be > 0.")

    @classmethod
    def from_numpy(cls, X, y, **kw):
        """Build like the constructor; kept for a consistent `from_*` family."""
        return cls(X, y, **kw)

    @classmethod
    def from_sklearn(cls, loader: Callable, **kw) -> "DataModule":
        """Build from an sklearn dataset loader.

        Parameters
        ----------
        loader : callable
            E.g. `sklearn.datasets.load_iris`.
        **kw
            Forwarded to the constructor.

        Examples
        --------
        >>> from sklearn.datasets import load_iris
        >>> dm = pyqit.DataModule.from_sklearn(load_iris)  # doctest: +SKIP
        """
        bunch = loader()
        name = kw.pop("name", loader.__name__.replace("load_", ""))
        return cls(bunch.data, bunch.target.astype(np.float64), name=name, **kw)

    @classmethod
    def from_dataframe(cls, df: Any, label_col: str | int = -1, **kw) -> "DataModule":
        """Build from a DataFrame, splitting off `label_col` as `y`.

        Parameters
        ----------
        df : pandas.DataFrame
        label_col : str or int, default -1
            Column name, or a position (negative indexes from the end).
        **kw
            Forwarded to the constructor.
        """
        col = (
            df.columns[label_col % len(df.columns)]
            if isinstance(label_col, int)
            else label_col
        )
        if col not in df.columns:
            raise KeyError(f"{col!r} not in {list(df.columns)}")
        name = kw.pop("name", "dataframe")
        return cls(
            df.drop(columns=[col]).to_numpy(float),
            df[col].to_numpy(float),
            name=name,
            **kw,
        )

    @classmethod
    def from_csv(
        cls, path: str | Path, label_col: str | int = -1, delimiter: str = ",", **kw
    ) -> "DataModule":
        """Build from a CSV file. See `from_dataframe` for `label_col`."""
        df = pd.read_csv(path, sep=delimiter)
        name = kw.pop("name", Path(path).stem)
        return cls.from_dataframe(df, label_col=label_col, name=name, **kw)

    def to_lightning(self):
        """Converts itself to a Lightning adapter if the backend requires it."""
        if self._backend != "torch":
            raise ValueError(
                f"Cannot generate a Lightning adapter for {self._backend} backend."
            )

        from pyqit.core.adapters.lightning import _LightningDataAdapter

        return _LightningDataAdapter(self)

    def setup(
        self,
        stage: str | None = None,
        batch_size: int | None = None,
        n_qubits: int | None = None,
        encoder: type | None = None,
        force: bool = False,
    ) -> "DataModule":
        """Split, normalize, and prescale.

        `Trainer.fit`/`.predict` call this for you, passing `n_qubits` and
        `encoder` from the model so quantum prescaling is never skipped.
        A second call returns at once, unless it passes another `encoder` or
        `n_qubits`, or fits a DataModule set up only for prediction. Then the
        data is prescaled again for the new model, over the same split.

        Parameters
        ----------
        stage : {"fit", "val", "test", "predict"}, optional
            `"predict"` skips the split and uses the whole dataset as test.
            Every other stage splits.
        batch_size : int, optional
            Applied even when already set up.
        n_qubits : int, optional
            From the model. Persists across a later `force=True` call that
            omits it.
        encoder : type, optional
            Embedding class. Same persistence as `n_qubits`.
        force : bool, default False
            Redo everything, the split included. With ``seed=None`` the new
            split differs.

        Returns
        -------
        DataModule
            `self`.
        """
        if batch_size is not None:
            self.batch_size = batch_size

        if self._is_setup and not force and not self._stale(stage, encoder, n_qubits):
            return self

        if encoder is not None:
            self.encoder = encoder
        if n_qubits is not None:
            self.n_qubits = n_qubits
        keep_split = self._is_setup and not self._predict_only and not force
        self._predict_only = stage == "predict" and not keep_split

        fns = self.transform if isinstance(self.transform, list) else [self.transform]
        fns = [fn for fn in fns if fn is not None]
        torch_fns = [fn for fn in fns if _is_torch_transform(fn)]
        if torch_fns and self._backend == "pennylane":
            names = [type(fn).__name__ for fn in torch_fns]
            raise RuntimeError(
                f"Torch transform(s) {names} cannot be used with backend='pennylane'."
            )
        numpy_transform = _compose([fn for fn in fns if not _is_torch_transform(fn)])
        self._torch_transform = _compose(torch_fns)

        if self._predict_only:
            Xs, ys = [None, None, self.X_raw], [None, None, self.y_raw]
        else:
            if not keep_split:
                self._split_idx = self._split_indices()
            i_tr, i_va, i_te = self._split_idx
            X, y = self.X_raw, self.y_raw
            Xs = [X[i_tr]] + [X[i] if len(i) else None for i in (i_va, i_te)]
            ys = [y[i_tr]] + [y[i] if len(i) else None for i in (i_va, i_te)]

        if self.normalize is not None:
            if Xs[0] is not None:
                self._normalizer = _Normalizer(self.normalize).fit(Xs[0])
            elif self._normalizer is None:
                self._normalizer = _Normalizer(self.normalize)
            Xs = _map_present(self._normalizer.transform, Xs)

        prescale = self.encoder.PRESCALE if self.encoder is not None else None
        if prescale is not None:
            if self.n_qubits is None:
                raise RuntimeError("Prescaling requires n_qubits.")
            Xs = _map_present(lambda X: _apply_prescale(X, prescale, self.n_qubits), Xs)

        if numpy_transform is not None:
            Xs = _map_present(lambda X: np.stack([numpy_transform(x) for x in X]), Xs)

        self._X_train, self._X_val, self._X_test = Xs
        self._y_train, self._y_val, self._y_test = ys
        self._is_setup = True
        return self

    def train_loader(self, shuffle: bool | None = None, drop_last: bool | None = None):
        """Build a `DataLoader` (torch) or `_NumpyLoader` (pennylane) over train.

        ``shuffle`` and ``drop_last`` default to this DataModule's own settings.
        """
        self._assert_setup("train_loader")
        if self._X_train is None or len(self._X_train) == 0:
            raise ValueError(
                f"This DataModule has no training rows with split={self.split}. "
                "Give the train fraction enough for at least one row."
            )
        return self._make_loader(
            self._X_train,
            self._y_train,
            self.shuffle if shuffle is None else shuffle,
            self.drop_last if drop_last is None else drop_last,
        )

    def val_loader(self, shuffle: bool = False):
        """Build a loader like `train_loader`, over val. `None` with no val split."""
        self._assert_setup("val_loader")
        return self._make_loader(self._X_val, self._y_val, shuffle)

    def test_loader(self, shuffle: bool = False):
        """Build a loader like `train_loader`, over test. `None` with no test split."""
        self._assert_setup("test_loader")
        return self._make_loader(self._X_test, self._y_test, shuffle)

    def _make_loader(self, X, y, shuffle, drop_last=False):
        if X is None:
            return None
        if self._backend == "torch":
            return _make_torch_loader(
                X,
                y,
                batch_size=self.batch_size,
                shuffle=shuffle,
                num_workers=self.num_workers,
                tensor_transform=self._torch_transform,
                drop_last=drop_last,
                seed=self.seed,
            )
        return _NumpyLoader(
            X,
            y,
            self.batch_size,
            shuffle,
            seed=self.seed,
            drop_last=drop_last,
        )

    @property
    def X_train(self):
        """Train split features. Raises before `setup()`."""
        self._assert_setup("X_train")
        return self._X_train

    @property
    def y_train(self):
        """Train split targets. Raises before `setup()`."""
        self._assert_setup("y_train")
        return self._y_train

    @property
    def X_val(self):
        """Val split features, or `None` with no val split. Raises before `setup()`."""
        self._assert_setup("X_val")
        return self._X_val

    @property
    def y_val(self):
        """Val split targets, or `None` with no val split. Raises before `setup()`."""
        self._assert_setup("y_val")
        return self._y_val

    @property
    def X_test(self):
        """Test split features, or `None` with no test split. Raises before setup."""
        self._assert_setup("X_test")
        return self._X_test

    @property
    def y_test(self):
        """Test split targets, or `None` with no test split. Raises before `setup()`."""
        self._assert_setup("y_test")
        return self._y_test

    @property
    def splits(self):
        """`(X_train, y_train, X_val, y_val, X_test, y_test)`."""
        self._assert_setup("splits")
        return (
            self._X_train,
            self._y_train,
            self._X_val,
            self._y_val,
            self._X_test,
            self._y_test,
        )

    @property
    def n_samples(self):
        """Total rows in `X`, before splitting."""
        return len(self.X_raw)

    @property
    def n_features(self):
        """Size of the feature axis, before any prescaling."""
        return self.X_raw.shape[-1]

    @property
    def n_classes(self):
        """Number of unique values in `y`."""
        return len(np.unique(self.y_raw))

    @property
    def class_labels(self):
        """Unique values in `y`."""
        return np.unique(self.y_raw)

    @property
    def feature_dim(self):
        """Feature count after `setup()`; falls back to `n_features` before it."""
        return self._X_train.shape[-1] if self._X_train is not None else self.n_features

    @property
    def normalizer(self) -> "_Normalizer | None":
        """The fitted `_Normalizer`, or `None` before setup or with no `normalize`."""
        return self._normalizer

    def reconfigure(self, **kwargs) -> "DataModule":
        """Update settings and clear fitted state, requiring a re-`setup()`.

        Parameters
        ----------
        **kwargs
            Any of `normalize`, `split`, `stratify`, `seed`, `batch_size`,
            `num_workers`, `transform`.

        Returns
        -------
        DataModule
            `self`.
        """
        for k in kwargs:
            if k not in self._RECONFIGURABLE:
                raise ValueError(
                    f"reconfigure() does not accept {k!r}. "
                    f"Valid: {sorted(self._RECONFIGURABLE)}"
                )
        self._validate(
            kwargs.get("normalize", self.normalize), kwargs.get("split", self.split)
        )
        for k, v in kwargs.items():
            setattr(self, k, v)
        self._is_setup = False
        self._normalizer = None
        self._torch_transform = None
        return self

    def __repr__(self):
        return (
            f"DataModule(name={self.name!r}, n={self.n_samples}, "
            f"features={self.n_features}, classes={self.n_classes}, "
            f"normalize={self.normalize!r}, "
            f"status={'ready' if self._is_setup else 'pending'})"
        )

    def __len__(self):
        return self.n_samples

    def _assert_setup(self, caller):
        if not self._is_setup:
            raise RuntimeError(
                f"'{caller}' called before setup().\n"
                f"Pass this DataModule to trainer.fit(model, dm) — "
                f"the Trainer calls setup() automatically.\n"
                f"Or call dm.setup() manually."
            )

    def _stale(self, stage, encoder, n_qubits):
        if self.X_raw is None:
            return False
        return (
            (encoder is not None and encoder is not self.encoder)
            or (n_qubits is not None and n_qubits != self.n_qubits)
            or (self._predict_only and stage != "predict")
        )

    def _split_indices(self):
        n = len(self.X_raw)
        train, val, test = self.split

        if self.stratify:
            return self._stratified_indices(n, val, test)
        idx = np.random.default_rng(self.seed).permutation(n)
        n_tr, n_va = int(n * train), int(n * val)
        if test <= 0:
            n_tr, n_va = (n_tr, n - n_tr) if val > 0 else (n, 0)
        return np.split(idx, [n_tr, n_tr + n_va])

    def _stratified_indices(self, n, val, test):
        from sklearn.model_selection import train_test_split

        if self.y_raw.ndim > 1:
            raise ValueError(
                f"stratify=True needs a 1-D y of class labels, got shape "
                f"{self.y_raw.shape}. Pass stratify=False for multi-column targets."
            )

        idx, held, empty = np.arange(n), val + test, np.array([], dtype=int)
        if held <= 0:
            return idx, empty, empty
        i_tr, i_held = train_test_split(
            idx, test_size=held, random_state=self.seed, stratify=self.y_raw
        )
        if val <= 0:
            return i_tr, empty, i_held
        if test <= 0:
            return i_tr, i_held, empty
        i_va, i_te = train_test_split(
            i_held,
            test_size=test / held,
            random_state=self.seed,
            stratify=self.y_raw[i_held],
        )
        return i_tr, i_va, i_te

    def clone_empty(self) -> "DataModule":
        """Return an unsetup shallow copy holding a copy of the fitted normalizer."""
        new_dm = copy.copy(self)
        new_dm._normalizer = copy.deepcopy(self._normalizer)
        new_dm.X_raw = new_dm.y_raw = None
        new_dm._split_idx = None
        new_dm._X_train = new_dm._y_train = None
        new_dm._X_val = new_dm._y_val = None
        new_dm._X_test = new_dm._y_test = None
        new_dm._is_setup = False
        return new_dm

    def for_prediction(self, X) -> "DataModule":
        """A predict-only DataModule over new raw rows, sharing this one's fitted state.

        Keeps the fitted normalizer, `encoder` and `n_qubits`, so `Trainer.predict`
        processes `X` exactly as it would this DataModule's own test split.

        Parameters
        ----------
        X : array-like
            Raw rows, the same kind of input this DataModule was built from.

        Returns
        -------
        DataModule
            Not yet set up; `Trainer.predict` sets it up with `stage="predict"`.

        Examples
        --------
        >>> preds = trainer.predict(model, dm.for_prediction(X_new))  # doctest: +SKIP
        """
        new_dm = self.clone_empty()
        new_dm.X_raw = self._new_rows(X)
        new_dm.y_raw = np.zeros(len(new_dm.X_raw))
        new_dm.split = (0.0, 0.0, 1.0)
        return new_dm

    def _new_rows(self, X):
        X = _as_2d(X)
        if X.ndim != self._x_ndim:
            raise ValueError(
                f"X has {X.ndim} axes, but this DataModule was built from "
                f"{self._x_ndim} axes. Keep the sample axis first and the same "
                "axes after it; a single sample needs a sample axis of length 1."
            )
        shape = getattr(self, "_x_shape", X.shape[1:])
        if X.shape[1:] != shape:
            raise ValueError(
                f"Each row of X has shape {X.shape[1:]}, but this DataModule was "
                f"built from rows of shape {shape}. A narrower row would be "
                "zero-padded. A single sample needs a sample axis of length 1, "
                "as in X[None]."
            )
        return X

    def save(self, path: str) -> str:
        """Pickle the settings and fitted preprocessing, without the data.

        Writes what `for_prediction` carries over: every constructor setting,
        `transform` included, the fitted normalizer, `encoder` and `n_qubits`.
        The raw arrays and splits are dropped, so the file is small and `load`
        needs new rows. Loading a pickle runs code from the file, so load only
        files you wrote, the same rule as ``torch.load``.

        Parameters
        ----------
        path : str
            File to write. Parent directories are created.

        Returns
        -------
        str
            ``path``.
        """
        if not self._is_setup:
            raise RuntimeError(
                "Set the DataModule up before saving it: the normalizer is fitted "
                "in setup, and Trainer.fit does that for you."
            )
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.clone_empty(), f)
        return path

    @classmethod
    def load(cls, path: str, X, y=None) -> "DataModule":
        """A DataModule over ``X`` with the settings and preprocessing in ``path``.

        Parameters
        ----------
        path : str
            A file written by `save`.
        X : array-like
            Raw rows, the same kind of input the saved DataModule was built from.
        y : array-like, optional
            Targets. Without them the result is predict-only over ``X``, as
            `for_prediction` returns, and `Trainer.predict` applies the saved
            normalizer statistics rather than refitting. With them the saved
            split is kept and ``setup`` refits the normalizer on the new rows.

        Returns
        -------
        DataModule
            Not yet set up.
        """
        with open(path, "rb") as f:
            dm = pickle.load(f)  # noqa: S301
        dm._backend = get_backend()
        if y is None:
            return dm.for_prediction(X)
        dm.X_raw = dm._new_rows(X)
        dm.y_raw = _as_targets(y, len(dm.X_raw))
        return dm

    def _map_features(self, fn) -> "DataModule":
        new_dm = self.clone_empty()
        new_dm._X_train, new_dm._X_val, new_dm._X_test = _map_present(
            fn, (self._X_train, self._X_val, self._X_test)
        )
        new_dm._y_train, new_dm._y_val, new_dm._y_test = (
            self._y_train,
            self._y_val,
            self._y_test,
        )
        new_dm._is_setup = True
        return new_dm
