""" Checks that the faster helpers give the same results as the code they replace (synthetic data) """
import types
from datetime import datetime, timedelta

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter as scipy_gaussian_filter
from scipy.stats import pearsonr

from s1denoise.sentinel1image import Sentinel1Image
from s1denoise.utils import (
    cubic_hermite_interpolation,
    eval_spline_on_grid,
    fill_gaps,
    gaussian_filter,
    pearson_r,
)


def fill_gaps_v140(array, mask, distance=15):
    """ fill_gaps of s1denoise 1.4.0 """
    dist, indi = distance_transform_edt(mask, return_distances=True, return_indices=True)
    gpi = dist <= distance
    r, c = indi[:, gpi]
    array[gpi] = array[r, c]
    return array


def orbit_at_given_time_v140(self, pol, relativeAzimuthTime):
    """ Sentinel1Image.orbitAtGivenTime of s1denoise 1.4.0 """
    stateVectors = self.import_orbit(pol)
    orbitTime = np.array([(t - self.time_coverage_center).total_seconds() for t in stateVectors['time']])
    orbitAtGivenTime = {'relativeAzimuthTime': relativeAzimuthTime, 'positionXYZ': [], 'velocityXYZ': []}
    for t in relativeAzimuthTime:
        useIndices = sorted(np.argsort(abs(orbitTime - t))[:4])
        for k in ['position', 'velocity']:
            orbitAtGivenTime[k + 'XYZ'].append([
                cubic_hermite_interpolation(orbitTime[useIndices],
                    np.array(stateVectors[k][component])[useIndices], t)
                for component in ['x', 'y', 'z']])
    for k in ['positionXYZ', 'velocityXYZ']:
        orbitAtGivenTime[k] = np.squeeze(orbitAtGivenTime[k])
    return orbitAtGivenTime


@pytest.mark.parametrize('seed', range(20))
def test_fill_gaps_tiled_is_identical(seed):
    rng = np.random.default_rng(seed)
    rows, cols = rng.integers(1, 300, 2)
    a = rng.normal(size=(rows, cols))
    a[rng.random((rows, cols)) < 0.05] = np.nan
    mask = rng.random((rows, cols)) < rng.uniform(0, 0.5)
    mask |= binary_dilation(rng.random((rows, cols)) < 0.002, iterations=int(rng.integers(1, 30)))
    if seed % 4 == 0:
        # lattice of unmasked pixels: many equidistant nearest pixels
        mask = np.ones((rows, cols), bool)
        mask[::int(rng.integers(2, 9)), ::int(rng.integers(2, 9))] = False
    distance = [15, 1, 1.5, 3.7, 40][seed % 5]
    for tile in (1, 7, 128):
        ref = fill_gaps_v140(a.copy(), mask, distance)
        out = fill_gaps(a.copy(), mask, distance=distance, tile=tile)
        np.testing.assert_array_equal(out, ref)


@pytest.mark.parametrize('mask_value', [True, False])
def test_fill_gaps_uniform_mask(mask_value):
    a = np.random.default_rng(0).normal(size=(50, 60))
    mask = np.full(a.shape, mask_value)
    np.testing.assert_array_equal(fill_gaps(a.copy(), mask), fill_gaps_v140(a.copy(), mask))


@pytest.mark.parametrize('distance', [0, np.inf])
def test_fill_gaps_distance_limits(distance):
    rng = np.random.default_rng(1)
    a = rng.normal(size=(80, 90))
    mask = a < 0
    np.testing.assert_array_equal(fill_gaps(a.copy(), mask, distance=distance),
                                  fill_gaps_v140(a.copy(), mask, distance))


def test_pearson_r_matches_scipy():
    rng = np.random.default_rng(2)
    for n in (2, 3, 10, 500):
        for i in range(50):
            x, y = rng.normal(size=n), rng.normal(size=n)
            assert pearson_r(x, y) == pearsonr(x, y)[0]


@pytest.mark.parametrize('sigma', [0, 0.5, 3])
def test_gaussian_filter_matches_scipy(sigma):
    rng = np.random.default_rng(3)
    a = rng.gamma(1.0, 1e-3, size=(200, 230))
    a[50:53, 60:90] = np.nan
    ref = scipy_gaussian_filter(a, sigma)
    out = gaussian_filter(a, sigma)
    np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
    np.testing.assert_allclose(out, ref, rtol=1e-12, equal_nan=True)


def test_eval_spline_on_grid_matches_bispev():
    rng = np.random.default_rng(4)
    x = np.sort(rng.uniform(0, 1000, 25))
    y = np.arange(0, 2000, 40.)
    z = rng.normal(size=(x.size, y.size)).cumsum(0).cumsum(1)
    spline = RectBivariateSpline(x, y, z)
    # includes points outside the knot range
    xi = np.arange(-20, 1030)
    yi = np.arange(0, 2010)
    np.testing.assert_allclose(eval_spline_on_grid(spline, xi, yi), spline(xi, yi), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('seed', range(10))
def test_orbit_at_given_time_is_identical(seed):
    rng = np.random.default_rng(seed)
    center = datetime(2020, 1, 1)
    nsv = int(rng.integers(4, 15))
    relative_times = (np.arange(nsv) - nsv / 2) * 10.
    state_vectors = {
        'time': [center + timedelta(seconds=float(t)) for t in relative_times],
        'position': {c: list(rng.normal(size=nsv) * 7e6) for c in 'xyz'},
        'velocity': {c: list(rng.normal(size=nsv) * 7e3) for c in 'xyz'},
    }
    image = types.SimpleNamespace(import_orbit=lambda pol: state_vectors, time_coverage_center=center)
    for times in (np.sort(rng.uniform(-nsv * 6, nsv * 6, 500)),
                  relative_times + 5.,   # midpoints between state vectors: equidistant pairs
                  relative_times[:1]):
        ref = orbit_at_given_time_v140(image, 'HV', times)
        out = Sentinel1Image.orbitAtGivenTime(image, 'HV', times)
        for k in ['positionXYZ', 'velocityXYZ']:
            assert out[k].shape == ref[k].shape
            np.testing.assert_array_equal(out[k], ref[k])
