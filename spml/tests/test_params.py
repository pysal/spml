"""Tests of scikit-learn parameter handling (clone, get_params, set_params)."""

import pytest
from sklearn import config_context
from sklearn.base import clone, is_regressor
from sklearn.ensemble import (
    BaggingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

from spml.base import BaseClassifier, BaseRegressor
from spml.ensemble import (
    GWGradientBoostingClassifier,
    GWGradientBoostingRegressor,
    GWRandomForestClassifier,
    GWRandomForestRegressor,
)
from spml.linear_model import GWLinearRegression, GWLogisticRegression


@pytest.mark.parametrize(
    "estimator",
    [GWLinearRegression, GWRandomForestRegressor, GWGradientBoostingRegressor],
)
def test_regressor_identification(estimator):
    """Scikit-learn recognizes geographically weighted regressors."""
    assert is_regressor(estimator(bandwidth=20))


@pytest.mark.parametrize(
    ("estimator", "kwargs"),
    [
        (GWLinearRegression, {"positive": True}),
        (GWLogisticRegression, {"C": 0.5, "max_iter": 200}),
        (GWRandomForestClassifier, {"n_estimators": 7, "max_depth": 3}),
        (GWRandomForestRegressor, {"n_estimators": 7, "max_depth": 3}),
        (GWGradientBoostingClassifier, {"n_estimators": 7}),
        (GWGradientBoostingRegressor, {"n_estimators": 7}),
    ],
)
def test_clone_preserves_model_kwargs(estimator, kwargs):
    """Keyword arguments of the local model survive cloning."""
    original = estimator(bandwidth=20, **kwargs)
    cloned = clone(original)

    assert cloned is not original
    assert cloned.bandwidth == 20
    for params in (original.get_params(), cloned.get_params()):
        assert kwargs.items() <= params.items()
    for name, value in kwargs.items():
        assert cloned._model_kwargs[name] == value


@pytest.mark.parametrize(
    ("base", "model"),
    [
        (BaseClassifier, RandomForestClassifier),
        (BaseRegressor, RandomForestRegressor),
    ],
)
def test_clone_base_preserves_model_kwargs(base, model):
    """User-set oob_score is an ordinary keyword in the base classes."""
    cloned = clone(base(model, bandwidth=20, n_estimators=7, oob_score=True))

    assert cloned.model is model
    assert cloned._model_kwargs == {"n_estimators": 7, "oob_score": True}


@pytest.mark.parametrize(
    "estimator", [GWRandomForestClassifier, GWRandomForestRegressor]
)
def test_clone_rebinds_oob_callback(estimator):
    """The internal OOB callback is not shared between clones."""
    original = estimator(bandwidth=20, n_estimators=7)
    cloned = clone(original)

    assert "oob_score" not in original.get_params()
    assert cloned._model_kwargs["oob_score"].__self__ is cloned


def test_set_params_model_kwargs():
    """Local model keywords can be set whether or not given at init."""
    model = GWRandomForestRegressor(bandwidth=20, n_estimators=7)

    assert model.set_params(n_estimators=9, max_depth=2, bandwidth=30) is model
    assert model.bandwidth == 30
    assert model._model_kwargs["n_estimators"] == 9
    assert model._model_kwargs["max_depth"] == 2

    with pytest.raises(ValueError, match="Invalid parameter"):
        model.set_params(n_estimators=11, not_a_parameter=1)
    assert model.get_params()["n_estimators"] == 9


def test_nested_params_of_model_kwargs():
    """Parameters of estimators passed as local model keywords are reachable."""
    model = BaseRegressor(
        BaggingRegressor, bandwidth=20, estimator=DecisionTreeRegressor(max_depth=2)
    )
    assert model.get_params()["estimator__max_depth"] == 2

    model.set_params(estimator__max_depth=4)
    assert clone(model)._model_kwargs["estimator"].max_depth == 4


def test_grid_search_uses_model_kwargs(sample_regression_data):
    """GridSearchCV keeps fixed keywords and tunes the searched ones."""
    X, y, geometry = sample_regression_data

    with config_context(enable_metadata_routing=True):
        model = GWRandomForestRegressor(
            bandwidth=20, n_estimators=3, keep_models=True, random_state=0, n_jobs=1
        )
        model.set_fit_request(geometry=True)
        model.set_score_request(geometry=True)
        search = GridSearchCV(model, {"max_depth": [1, 2]}, cv=2, error_score="raise")
        search.fit(X, y, geometry=geometry)

    best = search.best_estimator_
    assert best.global_model.n_estimators == 3
    assert best.global_model.max_depth == search.best_params_["max_depth"]
    assert all(m.n_estimators == 3 for m in best._local_models)
