"""k-fold Nearest Neighbour Distance Matching (kNNDM) cross-validation.

References
----------
.. [1] Linnenbrink, J., Milà, C., Ludwig, M., and Meyer, H. (2024). kNNDM
       CV: k-fold nearest-neighbour distance matching cross-validation for map
       accuracy estimation. *Geoscientific Model Development* 17, 5897-5912.
       https://doi.org/10.5194/gmd-17-5897-2024
.. [2] Milà, C., Mateu, J., Pebesma, E., and Meyer, H. (2022). Nearest
       Neighbour Distance Matching Leave-One-Out Cross-Validation for map
       validation. *Methods in Ecology and Evolution* 13, 1304-1316.
       https://doi.org/10.1111/2041-210X.13851
"""

import warnings
from typing import Literal

import geopandas as gpd
import numpy
import pandas as pd
import shapely
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import BaseCrossValidator, KFold
from sklearn.utils import check_random_state

from ._point_samplers import PointSampler
from ._utils import _get_coords

_POINT_TYPES = ("Point", "MultiPoint")


# -- distance helpers ----------------------------------------------------------


def _nnd_train(coords):
    """Distance from each training point to its nearest *other* training point.

    This is the sample behind Ĝ_j, the nearest-neighbour distance function of
    leave-one-out cross-validation.
    """
    # With colocated points the first neighbour is not guaranteed to be self, so
    # the indices are ambiguous.  The distances are not: both are then 0, which
    # is the distance to the nearest other point.
    dist, _ = cKDTree(coords).query(coords, k=2, workers=-1)
    return dist[:, 1]


def _nnd_prediction(coords, prediction_coords):
    """Distance from each prediction location to its nearest training point (Ĝ_ij)."""
    dist, _ = cKDTree(coords).query(prediction_coords, k=1, workers=-1)
    return dist


def _nnd_cv(coords, fold_ids):
    """Distance from each held-out point to its nearest point in another fold (Ĝ*_j).

    Every observation is held out exactly once, so the result has one entry
    per observation, aligned with ``coords``.
    """
    out = numpy.empty(len(coords), dtype=float)
    for fold in numpy.unique(fold_ids):
        test = fold_ids == fold
        dist, _ = cKDTree(coords[~test]).query(coords[test], k=1, workers=-1)
        out[test] = dist
    return out


# -- fold construction helpers -------------------------------------------------


def _candidate_grid(k, n, n_candidates):
    """Numbers of clusters to try: log-spaced from *k* to ``n - 2``, deduplicated."""
    grid = numpy.exp(numpy.linspace(numpy.log(k), numpy.log(n - 2), n_candidates))
    return numpy.unique(numpy.round(grid).astype(int))


def _pc1_scores(coords):
    """Scores of each point on the first principal component of *coords*."""
    centered = coords - coords.mean(axis=0)
    # first right singular vector = first PC loading
    _, _, vt = numpy.linalg.svd(centered, full_matrices=False)
    return centered @ vt[0]


def _merge_clusters(labels, scores, k):
    """Merge cluster *labels* into *k* folds, following CAST's ``knndm``.

    Clusters are ordered by the PC1 score of their centroid.  Walking that
    order, every cluster holding at least ``n / k`` points becomes a fold of
    its own; the remaining clusters are dealt round-robin over the unused
    fold labels, so that clusters adjacent along PC1 land in different folds.

    Parameters
    ----------
    labels : ndarray of int, shape (n,)
        Cluster label of each point.
    scores : ndarray of float, shape (n,)
        PC1 score of each point.  The centroid score of a cluster is the mean
        of its members' scores (projection is linear).
    k : int
        Number of folds.

    Returns
    -------
    ndarray of int, shape (n,)
        Fold label in ``0 .. k-1`` for each point.
    """
    n = len(labels)
    _, inverse = numpy.unique(labels, return_inverse=True)
    sizes = numpy.bincount(inverse)
    centroid_scores = numpy.bincount(inverse, weights=scores) / sizes
    order = numpy.argsort(centroid_scores, kind="stable")

    cluster_fold = numpy.full(len(sizes), -1, dtype=int)
    next_fold = 0
    for c in order:
        if sizes[c] >= n / k:
            cluster_fold[c] = next_fold
            next_fold += 1

    rest = order[cluster_fold[order] == -1]
    if len(rest):
        free = numpy.arange(next_fold, k)
        cluster_fold[rest] = free[numpy.arange(len(rest)) % len(free)]
    return cluster_fold[inverse]


# -- input handling ------------------------------------------------------------


def _crs_of(obj):
    if isinstance(obj, gpd.GeoDataFrame | gpd.GeoSeries):
        return obj.crs
    return None


def _is_polygonal(obj):
    """True if *obj* is a polygon geometry or a GeoSeries/GeoDataFrame of polygons."""
    if isinstance(obj, shapely.Geometry):
        return not isinstance(obj, shapely.Point | shapely.MultiPoint)
    if isinstance(obj, gpd.GeoDataFrame | gpd.GeoSeries):
        types = set(obj.geom_type.unique())
        if types <= {"Polygon", "MultiPolygon"}:
            return True
        if types <= set(_POINT_TYPES):
            return False
        raise ValueError(
            "prediction_points must contain only (Multi)Points or only "
            "(Multi)Polygons; "
            f"got geometry types {sorted(types)}."
        )
    return False


def _point_coords(obj):
    """(m, 2) coordinates of every point in *obj*.

    MultiPoints contribute each of their member points (not their centroid),
    and a bare shapely Point or MultiPoint is accepted.  Arrays go through
    :func:`_get_coords`.
    """
    if isinstance(obj, shapely.Geometry):
        return shapely.get_coordinates(obj)
    if isinstance(obj, gpd.GeoDataFrame | gpd.GeoSeries):
        return shapely.get_coordinates(obj.geometry.array)
    return _get_coords(obj)


# -- the splitter --------------------------------------------------------------


class KNNDMKFold(BaseCrossValidator):
    """k-fold Nearest Neighbour Distance Matching (kNNDM) cross-validator.

    Builds *n_splits* folds whose held-out-to-training distances resemble the
    distances from the prediction locations to the training data, so that
    cross-validation mimics the task the model faces when it predicts the map.
    Method introduced by :cite:t:`linnenbrink2024`.  When the training points
    are spread like the prediction locations this reduces to random k-fold;
    when they are clustered it yields spatially grouped folds, with the degree
    of grouping chosen by the data.

    Parameters
    ----------
    prediction_points : GeoDataFrame, GeoSeries, shapely geometry, or (m, 2) ndarray
        Where the model will be used.  Either the prediction locations
        themselves (Points or MultiPoints, e.g. raster cell centres, or an
        ``(m, 2)`` coordinate array; every member of a MultiPoint counts as
        a location), or a polygonal prediction domain from which
        locations are drawn with *sampler*.  Must be in the same projected
        coordinate system as the training data.  Do not pass the training
        locations themselves: every distance to match is then zero, and
        random folds are returned with a warning.
    n_splits : int, default 10
        Number of folds.  :cite:t:`linnenbrink2024` found that the *k* with
        the lowest W can still give a poor accuracy estimate when it is very
        small, because too much data is held out; they advise
        ``n_splits >= 4``.
    clustering : {'hierarchical', 'kmeans'}, default 'hierarchical'
        How candidate clusterings are built.  ``'hierarchical'`` fits one
        Ward linkage and cuts it at every ``q``; it needs O(n²) memory.
        ``'kmeans'`` fits :class:`sklearn.cluster.KMeans` for every ``q``;
        slower for small n but avoids the quadratic memory cost.
    n_candidates : int, default 100
        Length of the log-spaced grid of cluster numbers (before removing
        duplicates).
    max_fold_fraction : float, default 0.5
        Largest share of the observations a single fold may hold.  Must lie
        strictly between ``1 / n_splits`` and 1.  Raising it can help when
        the training data are very strongly clustered.
    ks_alpha : float, default 0.05
        Significance level of the clustering test (step 1 in Notes).
    sampler : point sampler, optional
        Used only when *prediction_points* is polygonal.  Any spml point
        sampler with a ``sample(geometry)`` method.  Defaults to
        ``PointSampler(n_samples=1000, quasi_random="halton")``, a
        space-filling stand-in for CAST's regular sample.
    random_state : int, RandomState instance, or None
        Controls the random fold assignment, k-means initialisation and the
        default sampler.

    Attributes
    ----------
    fold_ids_ : ndarray of int, shape (n,)
        Fold of each observation.
    method_ : {'random', 'knndm'}
        Whether the clustering test fell back to random folds.
    q_ : int or None
        Number of clusters of the selected candidate (``None`` for random).
    W_ : float
        Wasserstein statistic of the selected folds.
    ks_pvalue_ : float
        p-value of the clustering test.
    nnd_train_ : ndarray, shape (n,)
        Training-to-training NNDs (Ĝ_j, the leave-one-out situation).
    nnd_prediction_ : ndarray, shape (m,)
        Prediction-to-training NNDs (Ĝ_ij).
    nnd_cv_ : ndarray, shape (n,)
        Held-out-to-training NNDs under the selected folds (Ĝ*_j).
    prediction_coords_ : ndarray, shape (m, 2)
        Prediction locations used.
    candidates_ : pandas.DataFrame or None
        One row per candidate cluster number, with columns ``q``, ``W``
        (NaN where discarded) and ``valid``.  ``None`` for random folds.

    Notes
    -----
    kNNDM extends the leave-one-out method of :cite:t:`mila2022` to *k* folds.
    The match is measured by the Wasserstein statistic W, the area between the
    empirical CDFs of two nearest-neighbour distance (NND) samples:

    - Ĝ_ij: distance from each prediction location to its nearest training
      point, and
    - Ĝ*_j: distance from each held-out point to its nearest point in the
      other folds.

    The algorithm follows ``CAST::knndm`` (geographic space):

    1. A one-sided two-sample Kolmogorov-Smirnov test asks whether training
       points are closer to each other (Ĝ_j) than prediction locations are to
       training points (Ĝ_ij).  If not (``p >= ks_alpha``), random k-fold
       folds are returned.
    2. Otherwise the training coordinates are clustered into ``q`` clusters
       for each ``q`` in a log-spaced grid from ``n_splits`` to ``n - 2``.
    3. The clusters are ordered by the projection of their centroid on the
       first principal component of the coordinates.  Clusters holding at
       least ``n / n_splits`` points become folds of their own; the rest are
       dealt round-robin over the remaining folds.
    4. Candidates with a fold larger than ``max_fold_fraction * n`` are
       discarded, and the candidate with the smallest W is kept.

    Score the stacked out-of-fold predictions (e.g. with
    :func:`sklearn.model_selection.cross_val_predict`) rather than averaging
    per-fold scores: folds can be unbalanced, and the distance matching is
    defined over all folds together.

    kNNDM cannot create distances the training data do not contain.  When
    the prediction area requires extrapolation far beyond the sample, Ĝ*_j
    will stay below Ĝ_ij; inspect :meth:`plot_nnd` before trusting the
    result.  When a probability sample of the prediction area is available,
    design-based accuracy assessment is preferable to any cross-validation.

    All distances are Euclidean and a geographic CRS is not rejected, so
    project the data first: longitude/latitude input would be measured in
    degrees.  Unlike CAST, great-circle distances and feature-space
    matching are not implemented.  Results will not reproduce
    CAST's folds exactly (clustering ties, the sign of the principal
    component, k-means implementation and KS p-value details differ), but
    the procedure is the same.

    Examples
    --------
    >>> import numpy as np
    >>> from shapely.geometry import box
    >>> from spml.validation import KNNDMKFold
    >>> rng = np.random.default_rng(0)
    >>> centres = rng.uniform(0, 100, (5, 2))
    >>> X = np.vstack([rng.normal(c, 2, (40, 2)) for c in centres])
    >>> cv = KNNDMKFold(box(0, 0, 100, 100), n_splits=5, random_state=0).fit(X)
    >>> cv.method_
    'knndm'
    >>> len(list(cv.split(X)))
    5
    """

    def __init__(
        self,
        prediction_points,
        n_splits: int = 10,
        clustering: Literal["hierarchical", "kmeans"] = "hierarchical",
        n_candidates: int = 100,
        max_fold_fraction: float = 0.5,
        ks_alpha: float = 0.05,
        sampler=None,
        random_state=None,
    ):
        self.prediction_points = prediction_points
        self.n_splits = n_splits
        self.clustering = clustering
        self.n_candidates = n_candidates
        self.max_fold_fraction = max_fold_fraction
        self.ks_alpha = ks_alpha
        self.sampler = sampler
        self.random_state = random_state

    # -- parameter validation --------------------------------------------------

    def _validate(self, n):
        k = self.n_splits
        if not isinstance(k, int | numpy.integer) or k < 2:
            raise ValueError(f"n_splits must be an integer >= 2, got {k!r}.")
        if n < k + 2:
            raise ValueError(
                f"KNNDMKFold needs at least n_splits + 2 = {k + 2} samples, got {n}."
            )
        if self.clustering not in ("hierarchical", "kmeans"):
            raise ValueError(
                "clustering must be 'hierarchical' or 'kmeans', "
                f"got {self.clustering!r}."
            )
        if not (1 / k < self.max_fold_fraction < 1):
            raise ValueError(
                "max_fold_fraction must lie strictly between 1 / n_splits "
                f"({1 / k:.3g}) and 1, got {self.max_fold_fraction!r}."
            )
        if not (0 < self.ks_alpha < 1):
            raise ValueError(f"ks_alpha must lie in (0, 1), got {self.ks_alpha!r}.")
        if self.n_candidates < 1:
            raise ValueError(f"n_candidates must be >= 1, got {self.n_candidates!r}.")

    def _prediction_coords(self, X, rng):
        pp = self.prediction_points
        if pp is None:
            raise ValueError("prediction_points is required.")
        crs_x, crs_p = _crs_of(X), _crs_of(pp)
        if crs_x is not None and crs_p is not None and crs_x != crs_p:
            raise ValueError("X and prediction_points must share the same CRS.")

        if _is_polygonal(pp):
            # A polygon is a prediction *domain*, not a set of locations, so
            # draw locations from it (as CAST does with its ``modeldomain``).
            # The default below is only the sampler for that step; it does not
            # stand in for missing prediction_points, which raise above.
            sampler = self.sampler
            if sampler is None:
                sampler = PointSampler(
                    n_samples=1000, quasi_random="halton", random_state=rng
                )
            pp = sampler.sample(pp)
        return _point_coords(pp)

    # -- clustering ------------------------------------------------------------

    def _candidate_labels(self, coords, grid, rng):
        """Yield ``(q, labels)`` for each candidate cluster number."""
        if self.clustering == "hierarchical":
            cuts = cut_tree(linkage(coords, method="ward"), n_clusters=grid)
            for j, q in enumerate(grid):
                yield int(q), cuts[:, j]
        else:
            from sklearn.cluster import KMeans

            for q in grid:
                with warnings.catch_warnings():
                    # duplicate locations can yield fewer distinct clusters than q
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    km = KMeans(
                        n_clusters=int(q),
                        n_init=1,
                        random_state=rng.randint(numpy.iinfo(numpy.int32).max),
                    ).fit(coords)
                yield int(q), km.labels_

    # -- public API ------------------------------------------------------------

    def fit(self, X, y=None, groups=None):  # noqa: ARG002
        """Choose the fold assignment for the training locations *X*.

        Parameters
        ----------
        X : GeoDataFrame | GeoSeries | (n, 2) ndarray
            Training locations, in a projected coordinate system.
        y, groups : ignored, present for sklearn API compatibility.

        Returns
        -------
        self
        """
        coords = _get_coords(X)
        if coords.shape[1] != 2:
            raise ValueError("KNNDMKFold needs two-dimensional coordinates.")
        n = len(coords)
        k = self.n_splits
        self._validate(n)
        rng = check_random_state(self.random_state)

        pred = self._prediction_coords(X, rng)
        nnd_train = _nnd_train(coords)
        nnd_pred = _nnd_prediction(coords, pred)
        if (nnd_pred == 0).all():
            warnings.warn(
                "Every prediction location coincides with a training point, so "
                "there are no prediction distances to match and the folds will be "
                "random. Pass the locations or area where the model will be used "
                "as prediction_points.",
                UserWarning,
                stacklevel=2,
            )

        with warnings.catch_warnings():
            # exact p-value can fail to converge for large samples
            warnings.simplefilter("ignore", RuntimeWarning)
            ks = ks_2samp(nnd_train, nnd_pred, alternative="greater")

        self.prediction_coords_ = pred
        self.nnd_train_ = nnd_train
        self.nnd_prediction_ = nnd_pred
        self.ks_pvalue_ = ks.pvalue

        if ks.pvalue >= self.ks_alpha:
            fold_ids = numpy.empty(n, dtype=int)
            kfold = KFold(n_splits=k, shuffle=True, random_state=rng)
            for fold, (_, test) in enumerate(kfold.split(coords)):
                fold_ids[test] = fold
            nnd_cv = _nnd_cv(coords, fold_ids)
            self.method_ = "random"
            self.q_ = None
            self.candidates_ = None
        else:
            grid = _candidate_grid(k, n, self.n_candidates)
            scores = _pc1_scores(coords)
            max_size = self.max_fold_fraction * n
            rows, best = [], None
            for q, labels in self._candidate_labels(coords, grid, rng):
                folds = _merge_clusters(labels, scores, k)
                sizes = numpy.bincount(folds, minlength=k)
                valid = bool(sizes.max() <= max_size and (sizes > 0).all())
                W = numpy.nan
                if valid:
                    cv = _nnd_cv(coords, folds)
                    W = wasserstein_distance(cv, nnd_pred)
                    if best is None or best[0] > W:
                        best = (W, q, folds, cv)
                rows.append((q, W, valid))

            self.candidates_ = pd.DataFrame(rows, columns=["q", "W", "valid"])
            if best is None:
                raise ValueError(
                    "No candidate fold assignment satisfies max_fold_fraction="
                    f"{self.max_fold_fraction}. Increase max_fold_fraction or "
                    "decrease n_splits."
                )
            _, q, fold_ids, nnd_cv = best
            self.method_ = "knndm"
            self.q_ = q

        self.fold_ids_ = fold_ids
        self.nnd_cv_ = nnd_cv
        self.W_ = wasserstein_distance(nnd_cv, nnd_pred)
        return self

    def split(self, X, y=None, groups=None):
        """Yield ``(train_indices, test_indices)`` for each kNNDM fold.

        Calls :meth:`fit` on *X* first, so the fitted attributes describe the
        folds yielded.

        Parameters
        ----------
        X : GeoDataFrame | GeoSeries | (n, 2) ndarray
            Training locations, in a projected coordinate system.
        y, groups : ignored, present for sklearn API compatibility.

        Yields
        ------
        train : ndarray of int
        test  : ndarray of int
        """
        self.fit(X, y, groups)
        for fold in range(self.n_splits):
            test = self.fold_ids_ == fold
            yield numpy.flatnonzero(~test), numpy.flatnonzero(test)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:  # noqa: ARG002
        return self.n_splits

    def plot_nnd(self, ax=None):
        """Plot the ECDFs of the three nearest-neighbour distance samples.

        Shows Ĝ_ij (prediction-to-sample), Ĝ*_j (CV, the selected folds) and
        Ĝ_j (leave-one-out).  A good assignment puts the CV curve on top of
        the prediction curve.  Requires matplotlib.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on; a new figure is created if omitted.

        Returns
        -------
        matplotlib Axes
        """
        import matplotlib.pyplot as plt

        if not hasattr(self, "fold_ids_"):
            raise AttributeError("Call fit or split before plot_nnd.")
        if ax is None:
            _, ax = plt.subplots()
        series = [
            (self.nnd_prediction_, "prediction-to-sample (Ĝ$_{ij}$)", "-"),
            (self.nnd_cv_, f"kNNDM CV (Ĝ*$_j$), W = {self.W_:.3g}", "-"),
            (self.nnd_train_, "leave-one-out (Ĝ$_j$)", "--"),
        ]
        for values, label, style in series:
            x = numpy.sort(values)
            ax.step(
                x,
                numpy.arange(1, len(x) + 1) / len(x),
                where="post",
                ls=style,
                label=label,
            )
        ax.set_xlabel("nearest-neighbour distance")
        ax.set_ylabel("ECDF")
        ax.legend()
        return ax
