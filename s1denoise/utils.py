from collections import defaultdict
from datetime import datetime

import numpy as np
import scipy
import scipy.linalg
from scipy.stats import pearsonr
from scipy.optimize import fminbound
from scipy.interpolate import BSpline
from scipy.ndimage import distance_transform_edt, gaussian_filter as scipy_gaussian_filter

try:
    import cv2
except ImportError:
    cv2 = None

def cubic_hermite_interpolation(x,y,xi):
    ''' Get interpolated value for given time '''
    return np.polynomial.hermite.hermval(xi, np.polynomial.hermite.hermfit(x,y,deg=3))

SCIPY_VERSION = tuple(int(i) for i in scipy.__version__.split('.')[:2])

def pearson_r(x, y):
    """ Pearson correlation coefficient (statistic of scipy.stats.pearsonr, without p-value)

    In scipy < 1.14 building the p-value takes most of the time of scipy.stats.pearsonr, and
    cost() calls it thousands of times per image. For these versions the statistic is computed
    here with the same arithmetic as scipy (so the value is identical); for newer versions,
    which compute it differently and faster, scipy.stats.pearsonr is used.
    """
    if SCIPY_VERSION >= (1, 14):
        return pearsonr(x, y)[0]
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)
    if n != len(y):
        raise ValueError('x and y must have the same length.')
    if n < 2:
        raise ValueError('x and y must have length at least 2.')
    if (x == x[0]).all() or (y == y[0]).all():
        return np.nan
    dtype = type(1.0 + x[0] + y[0])
    if n == 2:
        return dtype(np.sign(x[1] - x[0])*np.sign(y[1] - y[0]))
    xm = x.astype(dtype) - x.mean(dtype=dtype)
    ym = y.astype(dtype) - y.mean(dtype=dtype)
    r = np.dot(xm/scipy.linalg.norm(xm), ym/scipy.linalg.norm(ym))
    return max(min(r, 1.0), -1.0)

def gaussian_filter(array, sigma, truncate=4.0):
    """ Gaussian filter of a 2D array, same as scipy.ndimage.gaussian_filter(array, sigma)

    If OpenCV is available, scipy's kernel and border mode ('reflect' = cv2.BORDER_REFLECT)
    are applied with cv2.sepFilter2D, about twice faster for float64. Values then differ from
    scipy by rounding only (~1e-15 relative for float64); NaNs spread the same way.
    """
    array = np.asarray(array)
    if (cv2 is None or array.ndim != 2 or array.dtype not in (np.float32, np.float64)
            or not np.isscalar(sigma) or not sigma > 1e-15):
        return scipy_gaussian_filter(array, sigma, truncate=truncate)
    radius = int(truncate * float(sigma) + 0.5)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 / (float(sigma) * float(sigma)) * x ** 2)
    kernel /= kernel.sum()
    kernel = kernel.astype(array.dtype)
    return cv2.sepFilter2D(np.ascontiguousarray(array), -1, kernel, kernel, borderType=cv2.BORDER_REFLECT)

def cost(x, pix_valid, interp, y_ref):
    """ Cost function for finding noise LUT shift in Range """
    y = interp(pix_valid+x)
    return 1 - pearson_r(y_ref, y)

def fit_noise_scaling_coeff(meanS0, meanN0, pixelIndex):
    """ Fit noise scaling coefficient on one vector of sigma0, nesz and pixel values """
    # weight is proportional to gradient of sigma0, the areas where s0 varies the most
    weight = abs(np.gradient(meanN0))
    weight = weight / weight.sum() * np.sqrt(len(weight))
    # polyfit is used only to return error (second return param) when fitting func:
    # s0-k*no = f(A*x + B). Where:
    # s0 - sigma0
    # n0 - thermal noise
    # k - noise scaling (to be identified at later stage of fitting)
    # x - pixel index
    # A, B - just some polynom coeffs that are not used
    errFunc = lambda k,x,s0,n0,w: np.polyfit(x,s0-k*n0,w=w,deg=1,full=True)[1].item()
    # now with polynom fitting function in place, K (the noise scaling coefficient)
    # is fitted iteratively using fminbound
    scalingFactor = fminbound(errFunc, 0, 3,
        args=(pixelIndex,meanS0,meanN0,weight), disp=False).item()
    # correlatin between sigma0 and scaled noise
    correlationCoefficient = np.corrcoef(meanS0, scalingFactor * meanN0)[0,1]
    # error of fitting of the seclected scaling factor (K)
    fitResidual = np.polyfit(pixelIndex, meanS0 - scalingFactor * meanN0,
                             w=weight, deg=1, full=True)[1].item()
    return scalingFactor, correlationCoefficient, fitResidual

def fill_gaps(array, mask, distance=15, tile=128):
    """ Fill gaps in input raster

    Each masked pixel gets the value of the nearest unmasked pixel if it is within <distance>.
    The distance transform is computed only for tiles with masked pixels, on windows padded
    by ceil(distance)+1 pixels, which gives the same result as one transform of the whole
    raster but is much faster and lighter when gaps are a small fraction of the raster.

    Parameters
    ----------
    array : 2D numpy.array
        Ratser with deformation field
    mask : 2D numpy.array
        Where are gaps
    distance : int
        Minimum size of gap to fill
    tile : int
        Size of tiles in pixels (0: one transform of the whole raster)

    Returns
    -------
    arra : 2D numpy.array
        Ratser with gaps filled

    """
    mask = np.asarray(mask, dtype=bool)
    rows, cols = mask.shape
    if (not tile or not np.isfinite(distance) or mask.all()
            or int(np.ceil(distance)) + 1 >= max(rows, cols)):
        dist, indi = distance_transform_edt(
            mask,
            return_distances=True,
            return_indices=True)
        gpi = dist <= distance
        r,c = indi[:,gpi]
        array[gpi] = array[r,c]
        return array

    halo = int(np.ceil(distance)) + 1
    for r0 in range(0, rows, tile):
        r1 = min(r0 + tile, rows)
        for c0 in range(0, cols, tile):
            c1 = min(c0 + tile, cols)
            if not mask[r0:r1, c0:c1].any():
                continue
            wr0, wc0 = max(r0 - halo, 0), max(c0 - halo, 0)
            wr1, wc1 = min(r1 + halo, rows), min(c1 + halo, cols)
            window = mask[wr0:wr1, wc0:wc1]
            if window.all():
                # no unmasked pixel within the halo: nothing to fill in this tile
                continue
            dist, indi = distance_transform_edt(
                window,
                return_distances=True,
                return_indices=True)
            core = (slice(r0 - wr0, r1 - wr0), slice(c0 - wc0, c1 - wc0))
            gpi = (dist[core] <= distance) & mask[r0:r1, c0:c1]
            r, c = np.nonzero(gpi)
            array[r0 + r, c0 + c] = array[wr0 + indi[0][core][gpi], wc0 + indi[1][core][gpi]]
    return array

def skip_swath_borders(swath_ids, skip=1):
    swath_ids_skip = []
    for swid in swath_ids:
        swid_skip = np.array(swid)
        for j in range(1,6):
            gpi = np.where(swid == j)[0]
            if gpi.size > 0:
                swid_skip[gpi[:skip]] = 0
                swid_skip[gpi[-skip:]] = 0
        swath_ids_skip.append(swid_skip)
    return swath_ids_skip

def build_AY_matrix(swath_ids, sigma0hv, apg, incang, s0hv_max, s0hv_apg_corr_min):
    "HV = 1, IA, 1, APG1, 1, APG2, 1, APG3, 1, APG4, 1, APG5"

    A_123 = []                  # [1]
    A_apg = defaultdict(list)   # [APG scale and 1]
    Y = []                      # [HV]

    for iswath in range(1,6):
        for swath_ids_v, sigma0hv_v, apg_v, incang_v in zip(swath_ids, sigma0hv, apg, incang):
            gpi = np.where((swath_ids_v == iswath) * (np.isfinite(sigma0hv_v*apg_v)))[0]
            # append only small enough values of HV
            if (
                (np.nanmean(sigma0hv_v[gpi]) < s0hv_max[iswath]) and 
                (pearsonr(sigma0hv_v[gpi], apg_v[gpi])[0] > s0hv_apg_corr_min[iswath])
            ):
                A_123.append([
                    np.ones(gpi.size),
                    incang_v[gpi],
                ])
                A_apg[iswath].append(np.vstack([
                    np.ones(gpi.size),
                    apg_v[gpi],
                ]).T)
                Y.append(sigma0hv_v[gpi])

    if len(A_123) == 0:
        return None, None
    A_123 = np.hstack(A_123).T
    Y = np.hstack(Y)[None].T

    A = []
    for iswath in A_apg:
        A_apg_stack = np.vstack(A_apg[iswath])
        A_apg_all = np.zeros((A_apg_stack.shape[0], 10))
        A_apg_all[:, int((iswath-1)*2):int((iswath-1)*2+2)] = A_apg_stack
        A.append(A_apg_all)

    A = np.hstack([np.vstack(A), A_123])
    gpi = np.isfinite(A.sum(axis=1)) * np.isfinite(Y.flat)

    A = A[gpi]
    Y = Y[gpi]

    return A, Y

def solve(A, Y):
    B = np.linalg.lstsq(A, Y, rcond=None)
    Y_rec = np.dot(A, B[0])
    rmsd = np.sqrt(np.mean((Y - Y_rec)**2))
    return B[0].flatten(), rmsd

def eval_spline_on_grid(spline, x, y):
    """ Evaluate RectBivariateSpline on the grid x by y, same as spline(x, y)

    The tensor product B_x @ C @ B_y.T is computed with dense basis matrices (BLAS), several
    times faster than FITPACK bispev on large grids. As in bispev, coordinates are clipped to
    the knot range. Values differ from bispev by rounding only (~1e-15 relative).
    """
    tx, ty, c = spline.tck
    kx, ky = spline.degrees
    nx, ny = len(tx) - kx - 1, len(ty) - ky - 1
    # BSpline.design_matrix needs scipy >= 1.8; non-finite coefficients would spread through
    # the zeros of dense basis matrices
    if not hasattr(BSpline, 'design_matrix') or not np.all(np.isfinite(c)):
        return spline(x, y)
    xc = np.clip(np.asarray(x, dtype=float), tx[kx], tx[nx])
    yc = np.clip(np.asarray(y, dtype=float), ty[ky], ty[ny])
    bx = BSpline.design_matrix(xc, tx, kx).toarray()
    by = BSpline.design_matrix(yc, ty, ky)
    cby = np.ascontiguousarray((by @ c.reshape(nx, ny).T).T)
    return bx @ cby

parse_azimuth_time = lambda x : datetime.strptime(x, '%Y-%m-%dT%H:%M:%S.%f')
