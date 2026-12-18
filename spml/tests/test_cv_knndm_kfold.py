import warnings

import geopandas as gpd
import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from shapely.geometry import MultiPoint, Point, box
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, cross_val_predict

from spml.validation import KNNDMKFold
from spml.validation import _knndm_kfold as mod

DOMAIN = box(0, 0, 100, 100)


def _grid(step=2.5):
    """Regular grid of prediction locations covering DOMAIN."""
    g = np.arange(step / 2, 100, step)
    xx, yy = np.meshgrid(g, g)
    return np.column_stack([xx.ravel(), yy.ravel()])


@pytest.fixture
def clustered():
    """200 points in 5 tight clusters inside the 100x100 domain."""
    rng = np.random.default_rng(0)
    centres = rng.uniform(10, 90, (5, 2))
    return np.vstack([rng.normal(c, 2, (40, 2)) for c in centres])


@pytest.fixture
def uniform():
    """200 points spread at random over the domain."""
    return np.random.default_rng(1).uniform(0, 100, (200, 2))


# -- distance helpers ----------------------------------------------------------


def test_nnd_train_matches_brute_force(uniform):
    d = cdist(uniform, uniform)
    np.fill_diagonal(d, np.inf)
    np.testing.assert_allclose(mod._nnd_train(uniform), d.min(axis=1))


def test_nnd_train_colocated_points(uniform):
    # 20 locations occur twice and 5 of those four times
    coords = np.vstack([uniform, uniform[:20], uniform[:5], uniform[:5]])
    d = cdist(coords, coords)
    np.fill_diagonal(d, np.inf)
    nnd = mod._nnd_train(coords)
    np.testing.assert_allclose(nnd, d.min(axis=1))
    assert (nnd[:20] == 0).all()
    assert (nnd[20:200] > 0).all()
    assert (nnd[200:] == 0).all()


def test_nnd_prediction_matches_brute_force(uniform):
    pred = _grid(10)
    np.testing.assert_allclose(
        mod._nnd_prediction(uniform, pred), cdist(pred, uniform).min(axis=1)
    )


def test_nnd_cv_matches_brute_force(uniform):
    folds = np.arange(len(uniform)) % 4
    d = cdist(uniform, uniform)
    d[folds[:, None] == folds[None, :]] = np.inf  # same-fold pairs excluded
    np.testing.assert_allclose(mod._nnd_cv(uniform, folds), d.min(axis=1))


def test_candidate_grid():
    grid = mod._candidate_grid(5, 200, 100)
    assert grid[0] == 5
    assert grid[-1] == 198  # CAST stops at n - 2
    assert (np.diff(grid) > 0).all()
    # small q sampled densely, large q sparsely
    assert np.diff(grid)[:5].max() < np.diff(grid)[-5:].min()


# -- cluster merging -----------------------------------------------------------


def test_merge_clusters_round_robin_along_pc1():
    # six equal clusters along the x axis, given out of order
    centres = np.array([3.0, 0.0, 5.0, 1.0, 4.0, 2.0])
    labels = np.repeat(np.arange(6), 2)
    scores = np.repeat(centres, 2)
    folds = mod._merge_clusters(labels, scores, k=3)
    by_cluster = folds[::2]
    # PC1 order is clusters 1,3,5,0,4,2 -> folds 0,1,2,0,1,2
    np.testing.assert_array_equal(by_cluster[[1, 3, 5, 0, 4, 2]], [0, 1, 2, 0, 1, 2])


def test_merge_clusters_big_cluster_keeps_own_fold():
    # cluster 0 holds half the points (>= n/k), so it is not merged
    labels = np.array([0] * 6 + [1, 2, 3, 4, 5, 6])
    scores = np.array([0.5] * 6 + [0.0, 0.1, 0.2, 0.6, 0.7, 0.8])
    folds = mod._merge_clusters(labels, scores, k=3)
    assert len(np.unique(folds[:6])) == 1
    assert not np.isin(folds[6:], folds[0]).any()
    assert set(folds) == {0, 1, 2}


def test_merge_clusters_q_equals_k_gives_identity_partition():
    labels = np.array([2, 2, 0, 0, 1, 1])
    folds = mod._merge_clusters(labels, np.arange(6.0), k=3)
    assert len(np.unique(folds)) == 3
    for lab in range(3):
        assert len(np.unique(folds[labels == lab])) == 1


# -- behaviour -----------------------------------------------------------------


def test_uniform_sample_falls_back_to_random(uniform):
    cv = KNNDMKFold(_grid(), n_splits=5, random_state=0).fit(uniform)
    assert cv.method_ == "random"
    assert cv.q_ is None
    assert cv.candidates_ is None
    assert cv.ks_pvalue_ >= 0.05
    sizes = np.bincount(cv.fold_ids_)
    assert sizes.max() - sizes.min() <= 1


def test_training_points_as_prediction_points_warns(clustered):
    cv = KNNDMKFold(clustered, n_splits=5, random_state=0)
    with pytest.warns(UserWarning, match="coincides with a training point"):
        cv.fit(clustered)
    assert cv.method_ == "random"
    assert (cv.nnd_prediction_ == 0).all()


def test_partial_overlap_with_training_points_does_not_warn(clustered):
    pred = np.vstack([clustered, _grid()])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        KNNDMKFold(pred, n_splits=5, random_state=0).fit(clustered)


@pytest.mark.parametrize("clustering", ["hierarchical", "kmeans"])
def test_clustered_sample_beats_random_and_spatial_cv(clustered, clustering):
    pred = _grid()
    k = 5
    cv = KNNDMKFold(pred, n_splits=k, clustering=clustering, random_state=0).fit(
        clustered
    )
    assert cv.method_ == "knndm"
    assert cv.ks_pvalue_ < 0.05
    nnd_pred = mod._nnd_prediction(clustered, pred)

    random_folds = np.random.default_rng(0).permutation(len(clustered)) % k
    W_random = wasserstein_distance(mod._nnd_cv(clustered, random_folds), nnd_pred)
    spatial_folds = KMeans(k, n_init=10, random_state=0).fit(clustered).labels_
    W_spatial = wasserstein_distance(mod._nnd_cv(clustered, spatial_folds), nnd_pred)

    assert W_random > cv.W_
    assert W_spatial + 1e-9 >= cv.W_
    assert pytest.approx(cv.candidates_["W"].min()) == cv.W_


@pytest.mark.parametrize("fixture", ["clustered", "uniform"])
def test_folds_partition_the_data(request, fixture):
    X = request.getfixturevalue(fixture)
    cv = KNNDMKFold(_grid(), n_splits=5, random_state=0)
    splits = list(cv.split(X))
    assert len(splits) == cv.get_n_splits() == 5
    tested = np.concatenate([test for _, test in splits])
    np.testing.assert_array_equal(np.sort(tested), np.arange(len(X)))
    for train, test in splits:
        assert len(test) > 0
        assert np.intersect1d(train, test).size == 0
        assert len(train) + len(test) == len(X)


def test_max_fold_fraction_respected(clustered):
    cv = KNNDMKFold(_grid(), n_splits=5, max_fold_fraction=0.25, random_state=0)
    cv.fit(clustered)
    assert np.bincount(cv.fold_ids_).max() <= 0.25 * len(clustered)
    valid = cv.candidates_["valid"]
    assert cv.candidates_.loc[~valid, "W"].isna().all()


def test_no_valid_candidate_raises(clustered, monkeypatch):
    # every candidate collapses to a single fold, violating max_fold_fraction
    monkeypatch.setattr(mod, "_merge_clusters", lambda labels, *_: 0 * labels)
    with pytest.raises(ValueError, match="max_fold_fraction"):
        KNNDMKFold(_grid(), n_splits=5).fit(clustered)


def test_reproducible(clustered):
    a = KNNDMKFold(_grid(), n_splits=5, clustering="kmeans", random_state=3)
    b = KNNDMKFold(_grid(), n_splits=5, clustering="kmeans", random_state=3)
    np.testing.assert_array_equal(
        a.fit(clustered).fold_ids_, b.fit(clustered).fold_ids_
    )


def test_attributes_consistent(clustered):
    pred = _grid()
    cv = KNNDMKFold(pred, n_splits=5, random_state=0).fit(clustered)
    assert cv.nnd_train_.shape == (len(clustered),)
    assert cv.nnd_cv_.shape == (len(clustered),)
    assert cv.nnd_prediction_.shape == (len(pred),)
    np.testing.assert_allclose(cv.nnd_cv_, mod._nnd_cv(clustered, cv.fold_ids_))
    assert pytest.approx(wasserstein_distance(cv.nnd_cv_, cv.nnd_prediction_)) == cv.W_


# -- inputs --------------------------------------------------------------------


def test_geodataframe_and_polygon_domain(clustered):
    crs = "EPSG:3857"
    gdf = gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in clustered], crs=crs)
    domain = gpd.GeoSeries([DOMAIN], crs=crs)
    cv = KNNDMKFold(domain, n_splits=5, random_state=0).fit(gdf)
    assert cv.method_ == "knndm"
    assert cv.prediction_coords_.shape == (1000, 2)
    assert (cv.prediction_coords_ >= 0).all() and (cv.prediction_coords_ <= 100).all()


def test_point_geoseries_prediction_points(clustered):
    pred = gpd.GeoSeries(gpd.points_from_xy(*_grid().T))
    cv = KNNDMKFold(pred, n_splits=5, random_state=0).fit(clustered)
    np.testing.assert_allclose(cv.prediction_coords_, _grid())


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda g: MultiPoint(g), id="shapely-multipoint"),
        pytest.param(
            lambda g: gpd.GeoSeries([MultiPoint(g[:800]), MultiPoint(g[800:])]),
            id="multipoint-geoseries",
        ),
        pytest.param(
            lambda g: gpd.GeoDataFrame(
                geometry=[MultiPoint(g[:800]), *gpd.points_from_xy(*g[800:].T)]
            ),
            id="mixed-point-multipoint-gdf",
        ),
    ],
)
def test_multipoint_prediction_points_use_every_point(clustered, make):
    # every member point must be used, not the MultiPoint centroid
    cv = KNNDMKFold(make(_grid()), n_splits=5, random_state=0).fit(clustered)
    np.testing.assert_allclose(cv.prediction_coords_, _grid())


def test_shapely_point_prediction_point(clustered):
    cv = KNNDMKFold(Point(50, 50), n_splits=5, random_state=0).fit(clustered)
    np.testing.assert_allclose(cv.prediction_coords_, [[50.0, 50.0]])


def test_custom_sampler(clustered):
    from spml.validation import PointSampler

    cv = KNNDMKFold(
        DOMAIN, n_splits=5, sampler=PointSampler(n_samples=300, random_state=0)
    ).fit(clustered)
    assert cv.prediction_coords_.shape == (300, 2)


def test_crs_mismatch_rejected(clustered):
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*clustered.T), crs="EPSG:3857")
    domain = gpd.GeoSeries([DOMAIN], crs="EPSG:32611")
    with pytest.raises(ValueError, match="same CRS"):
        KNNDMKFold(domain, n_splits=5).fit(gdf)


def test_mixed_geometry_types_rejected(clustered):
    mixed = gpd.GeoSeries([DOMAIN, Point(1, 1)])
    with pytest.raises(ValueError, match=r"only \(Multi\)Points or only"):
        KNNDMKFold(mixed, n_splits=5).fit(clustered)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_splits": 1}, "n_splits"),
        ({"clustering": "dbscan"}, "clustering"),
        ({"max_fold_fraction": 0.1}, "max_fold_fraction"),
        ({"max_fold_fraction": 1.0}, "max_fold_fraction"),
        ({"ks_alpha": 0}, "ks_alpha"),
        ({"n_candidates": 0}, "n_candidates"),
        ({"prediction_points": None}, "prediction_points"),
    ],
)
def test_invalid_parameters(clustered, kwargs, match):
    params = {"prediction_points": _grid(), "n_splits": 5} | kwargs
    with pytest.raises(ValueError, match=match):
        KNNDMKFold(**params).fit(clustered)


def test_too_few_samples():
    with pytest.raises(ValueError, match="at least"):
        KNNDMKFold(_grid(), n_splits=5).fit(
            np.random.default_rng(0).uniform(size=(6, 2))
        )


# -- sklearn integration -------------------------------------------------------


def test_sklearn_integration(clustered):
    rng = np.random.default_rng(0)
    y = clustered[:, 0] * 0.5 + rng.normal(size=len(clustered))
    cv = KNNDMKFold(_grid(), n_splits=5, random_state=0)
    # the splitter only uses coordinates; the features here happen to be them
    pred = cross_val_predict(LinearRegression(), clustered, y, cv=cv.split(clustered))
    assert pred.shape == y.shape
    search = GridSearchCV(Ridge(), {"alpha": [0.1, 1.0]}, cv=list(cv.split(clustered)))
    search.fit(clustered, y)
    assert hasattr(search, "best_params_")


def test_plot_nnd(clustered):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with pytest.raises(AttributeError, match="fit"):
        KNNDMKFold(_grid()).plot_nnd()
    ax = KNNDMKFold(_grid(), n_splits=5, random_state=0).fit(clustered).plot_nnd()
    assert len(ax.lines) == 3
    plt.close("all")
