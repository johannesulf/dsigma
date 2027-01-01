# cython: language_level=3, boundscheck=False, wraparound=False
# cython: nonecheck=False, cdivision=True, initializedcheck=False
"""Main computational loop for dsigma."""

from libc.math cimport sin, cos, sqrt, pow, asin, acos, pi, floor, fmin, fmax

import multiprocessing as mp

import numpy as np
from tqdm import tqdm


def engine_array(array, n_jobs):
    """Convert an array into a contiguous or shared-memory array.

    Parameters
    ----------
    array : numpy.ndarray
        Input array. Must be one-dimensional.
    n_jobs : int
        Number of jobs.

    Returns
    -------
    array_out : numpy.ndarray or ctypes.Array
        Output array. If `n_jobs` is one, the output is a contiguous numpy
        array. Otherwise, the output is a shared-memory multiprocessing
        array. The output is always a 64-bit int or float.

    """
    if np.issubdtype(array.dtype, np.integer):
        dtype = np.int64
        ctype = 'q'
    else:
        dtype = np.float64
        ctype = 'd'

    if n_jobs == 1:
        return np.ascontiguousarray(array, dtype=dtype)
    if n_jobs > 1:
        array_out = mp.RawArray(ctype, len(array))
        array_np = np.ctypeslib.as_array(array_out)
        array_np[:] = array
        return array_out


cdef double rad2deg = 180 / pi
cdef double deg2rad = pi / 180


class EquatorialGrid():

    def __init__(self, ra, dec, n, n_jobs=1):
        """Initialize an equatorial grid for fast lookup.

        Parameters
        ----------
        ra : numpy.ndarray
            Right ascension in degrees.
        dec : numpy.ndarray
            Declination in degrees.
        n : int
            Number of bins in ra and dec.
        n_jobs : int
            Number of jobs. Only determines how attributes are stored.
            Specifically, for more than one job, the internal attributes are
            stored using shared-memory arrays. Computations always run on a
            single CPU core.

        Raises
        ------
        ValueError
            If values are outside [0, 360) for `ra` and [-90, +90] for `dec`.

        """
        self.n = n
        ra_bins = np.linspace(0, 360, n + 1)
        dec_bins = np.linspace(-90, +90, n + 1)
        self.sin_dec_bins = np.sin(np.deg2rad(dec_bins))
        self.cos_dec_bins = np.cos(np.deg2rad(dec_bins))
        if not (np.all(ra >= 0) and np.all(ra < 360) and np.all(dec >= -90) and
                np.all(dec <= +90)):
            msg = "`ra` and/or `dec` outside allowed ranges."
            raise ValueError(msg)
        i_ra = np.digitize(ra, ra_bins) - 1
        i_dec = np.digitize(dec, dec_bins) - 1
        i_dec = np.where(i_dec == self.n, self.n - 1, i_dec)
        i_obj = self.n * i_dec + i_ra
        self.n_obj = np.cumsum(np.bincount(i_obj, minlength=self.n**2),
                               dtype=np.int64)
        self.n_obj = engine_array(np.insert(self.n_obj, 0, 0), n_jobs)
        self.argsort = engine_array(np.argsort(i_obj + n * ra / 360), n_jobs)

    def search(self, double ra, double dec, double theta):
        """Search for potential matches around a position.

        Note: The returned ranges index the coordinates sorted according to
        ``grid.argsort``.

        Parameters
        ----------
        ra : float
            Right ascension in degrees.
        dec : float
            Declination in degrees.
        theta : float
            Search radius in degrees. Note that the function only works
            correctly for theta less than 90 degrees.

        Returns
        -------
        i_obj_min : numpy.ndarray
            Start indices (inclusive) of objects.
        i_obj_max : numpy.ndarray
            End indices (exclusive) of objects.

        Raises
        ------
        ValueError
            If theta is 90 degrees or larger.

        """
        if theta > 90:
            msg = "Search radius must be smaller than 90 degrees."
            raise ValueError(msg)

        cdef double[::1] sin_dec_bins = self.sin_dec_bins
        cdef double[::1] cos_dec_bins = self.cos_dec_bins
        cdef long long[::1] n_obj = self.n_obj
        cdef long long [::1] i_obj_min = np.empty(2 * self.n, dtype=np.int64)
        cdef long long [::1] i_obj_max = np.empty(2 * self.n, dtype=np.int64)

        counter = search(self.n, sin_dec_bins, cos_dec_bins, n_obj, ra, dec,
                         theta, i_obj_min, i_obj_max)

        return np.array(i_obj_min)[:counter], np.array(i_obj_max)[:counter]


cdef int search(int n, double[:] sin_dec_bins, double[:] cos_dec_bins,
                long long[:] n_obj, double ra, double dec, double theta,
                long long[:] i_obj_min, long long[:] i_obj_max):

        cdef double sin_dec = sin(dec * deg2rad)
        cdef double cos_dec = cos(dec * deg2rad)
        cdef double cos_theta = cos(theta * deg2rad)
        # Find the dec where the maximum ra-range occurs.
        cdef double sin_dec_ra_max = fmin(fmax(sin_dec / cos_theta, -1), +1)
        cdef double cos_dec_ra_max = sqrt(1 - sin_dec_ra_max * sin_dec_ra_max)

        # Determine the dec bins whose upper or lower bound intersects with the
        # search radius.
        cdef double dec_min = dec - theta, dec_max = dec + theta
        cdef int i_dec_min = 0, i_dec_max = n - 1
        if dec_min > - 90:
            i_dec_min = <int>(n * (dec_min + 90) / 180)
        if dec_max < 90:
            i_dec_max = <int>(n * (dec_max + 90) / 180)
        cdef int i_dec_ra_max = <int>(
            n * (asin(sin_dec_ra_max) * rad2deg + 90) / 180)

        # Go all dec bins and find the ra ranges.
        cdef int i_dec, i_ra_min, i_ra_max, counter = 0, i_grid_min, i_grid_max
        cdef double sin_dec_obj, cos_dec_obj, cos_diff_ra, diff_ra

        for i_dec in range(i_dec_min, i_dec_max + 1):

            # Skip dec row if it contains no targets.
            if n_obj[n * i_dec] == n_obj[n * i_dec + n]:
                continue

            if i_dec < i_dec_ra_max:
                sin_dec_obj = sin_dec_bins[i_dec + 1]
                cos_dec_obj = cos_dec_bins[i_dec + 1]
            elif i_dec > i_dec_ra_max:
                sin_dec_obj = sin_dec_bins[i_dec]
                cos_dec_obj = cos_dec_bins[i_dec]
            else:
                sin_dec_obj = sin_dec_ra_max
                cos_dec_obj = cos_dec_ra_max

            if cos_dec * cos_dec_obj < 1e-9:
                i_ra_min, i_ra_max = 0, n - 1
            else:
                cos_diff_ra = (cos_theta - sin_dec * sin_dec_obj) / (
                    cos_dec * cos_dec_obj)
                if cos_diff_ra <= -1:
                    i_ra_min, i_ra_max = 0, n - 1
                elif cos_diff_ra > 1:
                    i_ra_min = <int>(floor(n * ra / 360))
                    i_ra_max = i_ra_min
                else:
                    diff_ra = acos(cos_diff_ra) * rad2deg
                    i_ra_min = <int>(floor(n * (ra - diff_ra) / 360))
                    i_ra_max = <int>(floor(n * (ra + diff_ra) / 360))

            if i_ra_min < 0 or i_ra_max >= n:
                if i_ra_min < 0:
                    i_ra_min += n
                else:
                    i_ra_max -= n
                i_grid_min = n * i_dec + i_ra_min
                i_grid_max = n * i_dec + n
                if (n_obj[i_grid_min] != n_obj[i_grid_max]):
                    i_obj_min[counter] = n_obj[i_grid_min]
                    i_obj_max[counter] = n_obj[i_grid_max]
                    counter += 1
                i_grid_min = n * i_dec
                i_grid_max = n * i_dec + i_ra_max + 1
                if (n_obj[i_grid_min] != n_obj[i_grid_max]):
                    i_obj_min[counter] = n_obj[i_grid_min]
                    i_obj_max[counter] = n_obj[i_grid_max]
                    counter += 1
            else:
                i_grid_min = n * i_dec + i_ra_min
                i_grid_max = n * i_dec + i_ra_max + 1
                if (n_obj[i_grid_min] != n_obj[i_grid_max]):
                    i_obj_min[counter] = n_obj[i_grid_min]
                    i_obj_max[counter] = n_obj[i_grid_max]
                    counter += 1

        return counter


def precompute_engine(
        d_sq_bins, table_l, table_s, table_r, float weighting, grid_s, counter,
        progress_bar=False):
    """Sum over all lens-source pairs.

    Parameters
    ----------
    d_sq_bins : numpy.ndarray
        Angular bins for all lenses defined via chord distances. Has length
        n_l times n_bins, where n_l and n_bins are the number of lenses and
        angular bins edges, respectively.
    table_l : dict
        Table containing information about lenses.
    table_s : dict
        Table containing information about sources.
    table_r : dict
        Table storing results for lenses.
    weighting : float
        The exponent applied to the critical surface density in the weight of
        each lens-source pair. A natural choice is -2 which minimizes shape
        noise.
    grid_s : EquatorialGrid
        Grid for fast lookup of sources.
    counter : multiprocessing.Value
        Shared counter used to track progress between processes.
    progress_bar : bool, optional
        Whether to show a progress bar tracking the processed lenses. Default
        is ``False``.

    """
    cdef double[::1] d_com_l = table_l['d_com']
    cdef double[::1] d_com_s
    if 'd_com' in table_s:
        d_com_s = table_s['d_com']
    cdef double[::1] x_l = table_l['x']
    cdef double[::1] y_l = table_l['y']
    cdef double[::1] z_l = table_l['z']
    cdef double[::1] redshift_l = table_l['redshift']
    cdef double[::1] ra_l = table_l['ra']
    cdef double[::1] dec_l = table_l['dec']
    cdef double[::1] x_s = table_s['x']
    cdef double[::1] y_s = table_s['y']
    cdef double[::1] z_s = table_s['z']
    cdef double[::1] w_s = table_s['w']
    cdef double[::1] e_1 = table_s['e_1']
    cdef double[::1] e_2 = table_s['e_2']
    cdef double[::1] redshift_s = table_s['redshift']
    cdef double[::1] redshift_l_max = table_s['redshift_l_max']

    cdef bint has_sigma_crit_eff = 'sigma_crit_eff' in table_l
    cdef int n_z_bins = 0
    cdef double[::1] sigma_crit_eff, sigma_crit_factor
    cdef long long[::1] z_bin
    if has_sigma_crit_eff:
        n_z_bins = len(table_l['sigma_crit_eff']) // len(table_l['z'])
        sigma_crit_eff = table_l['sigma_crit_eff']
        z_bin = table_s['z_bin']
    else:
        sigma_crit_factor = table_l['sigma_crit_factor']

    cdef bint has_m = 'm' in table_s
    cdef double[::1] m
    if has_m:
        m = table_s['m']

    cdef bint has_e_rms = 'e_rms' in table_s
    cdef double[::1] e_rms
    if has_e_rms:
        e_rms = table_s['e_rms']

    cdef bint has_m_sel = 'm_sel' in table_s
    cdef double[::1] m_sel
    if has_m_sel:
        m_sel = table_s['m_sel']

    cdef bint has_R_matrix = 'R_11' in table_s
    cdef double[::1] R_11, R_12, R_21, R_22
    if has_R_matrix:
        R_11 = table_s['R_11']
        R_12 = table_s['R_12']
        R_21 = table_s['R_21']
        R_22 = table_s['R_22']

    cdef double[::1] d_sq_bins_c = d_sq_bins

    cdef long long[::1] sum_1 = table_r['sum 1']
    cdef double[::1] sum_w_ls = table_r['sum w_ls']
    cdef double[::1] sum_w_ls_e_t = table_r['sum w_ls e_t']
    cdef double[::1] sum_w_ls_e_t_sigma_crit = table_r[
        'sum w_ls e_t sigma_crit']
    cdef double[::1] sum_w_ls_sigma_crit = table_r['sum w_ls sigma_crit']
    cdef double[::1] sum_w_ls_z_s = table_r['sum w_ls z_s']
    cdef double[::1] sum_w_ls_m
    if has_m:
        sum_w_ls_m = table_r['sum w_ls m']
    cdef double[::1] sum_w_ls_1_minus_e_rms_sq
    if has_e_rms:
        sum_w_ls_1_minus_e_rms_sq = table_r['sum w_ls (1 - e_rms^2)']
    cdef double[::1] sum_w_ls_m_sel
    if has_m_sel:
        sum_w_ls_m_sel = table_r['sum w_ls m_sel']
    cdef double[::1] sum_w_ls_R_T
    if has_R_matrix:
        sum_w_ls_R_T = table_r['sum w_ls R_T']

    cdef int i_bin, n_bins = len(d_sq_bins) // len(table_l['z'])  - 1
    cdef long long i_l = 0, i_l_max = len(table_l['redshift']), i_s, i_result

    cdef int r, n_r
    cdef int grid_n = grid_s.n
    cdef double[::1] grid_sin_dec_bins = grid_s.sin_dec_bins
    cdef double[::1] grid_cos_dec_bins = grid_s.cos_dec_bins
    cdef long long[::1] grid_n_obj = grid_s.n_obj
    cdef long long[::1] i_s_min = np.empty(2 * grid_s.n, dtype=np.int64)
    cdef long long[::1] i_s_max = np.empty(2 * grid_s.n, dtype=np.int64)

    cdef double d_sq_pix_max, d_sq_pix_min, dx, dy, dz, d_sq
    cdef double u, v, u_sq, v_sq, sin_2phi, cos_2phi, e_t, w_ls, sigma_crit
    cdef double inf = float('inf'), summand

    if progress_bar:
        pbar = tqdm(total=len(table_l['z']),
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} Lenses "
                    "[{elapsed}<{remaining}]", smoothing=0.001)

    while i_l < i_l_max:

        # Get the next lens (batch of 10) to process.
        if i_l % 10 == 0:
            if progress_bar:
                pbar.update(i_l - pbar.n)
            with counter.get_lock():
                i_l = counter.value
                counter.value += 10
            if i_l >= i_l_max:
                break

        d_sq = d_sq_bins_c[(i_l + 1) * (n_bins + 1) - 1]
        n_r = search(
            grid_n, grid_sin_dec_bins, grid_cos_dec_bins, grid_n_obj,
            ra_l[i_l], dec_l[i_l], acos(1 - d_sq / 2.0) * rad2deg, i_s_min,
            i_s_max)

        for r in range(n_r):
            for i_s in range(i_s_min[r], i_s_max[r]):

                if redshift_l[i_l] > redshift_l_max[i_s]:
                    continue

                dx = x_l[i_l] - x_s[i_s]
                dy = y_l[i_l] - y_s[i_s]
                dz = z_l[i_l] - z_s[i_s]
                d_sq = dx * dx + dy * dy + dz * dz

                if (d_sq >= d_sq_bins_c[i_l * (n_bins + 1) + n_bins] or
                        d_sq < d_sq_bins_c[i_l * (n_bins + 1)]):
                    continue

                i_bin = n_bins - 1
                while d_sq_bins_c[i_l * (n_bins + 1) + i_bin] > d_sq:
                    i_bin -= 1

                if has_sigma_crit_eff:
                    sigma_crit = sigma_crit_eff[i_l * n_z_bins + z_bin[i_s]]
                elif d_com_l[i_l] < d_com_s[i_s]:
                    sigma_crit = sigma_crit_factor[i_l] / (
                        1 - d_com_l[i_l] / d_com_s[i_s])
                elif weighting < 0:
                    continue
                else:
                    sigma_crit = inf

                if weighting == -2:
                     w_ls = w_s[i_s] / (sigma_crit * sigma_crit)
                elif weighting == 0:
                    w_ls = w_s[i_s]
                else:
                    w_ls = w_s[i_s] * pow(sigma_crit, weighting)

                u = z_l[i_l] + z_s[i_s] * (d_sq / 2 - 1)
                v = x_s[i_s] * y_l[i_l] - x_l[i_l] * y_s[i_s]
                u_sq = u * u
                v_sq = v * v
                cos_2phi = (v_sq - u_sq) / (u_sq + v_sq)
                sin_2phi = 2 * u * v / (u_sq + v_sq)
                e_t = - e_1[i_s] * cos_2phi + e_2[i_s] * sin_2phi

                i_result = i_l * n_bins + i_bin
                sum_1[i_result] += 1
                summand = w_ls
                sum_w_ls[i_result] += summand
                summand *= e_t
                sum_w_ls_e_t[i_result] += summand
                summand *= sigma_crit
                sum_w_ls_e_t_sigma_crit[i_result] += summand
                sum_w_ls_z_s[i_result] += w_ls * redshift_s[i_s]
                sum_w_ls_sigma_crit[i_result] += w_ls * sigma_crit
                if has_m:
                    sum_w_ls_m[i_result] += w_ls * m[i_s]
                if has_e_rms:
                    sum_w_ls_1_minus_e_rms_sq[i_result] += (
                        w_ls * (1 - e_rms[i_s] * e_rms[i_s]))
                if has_m_sel:
                    sum_w_ls_m_sel[i_result] += w_ls * m_sel[i_s]
                if has_R_matrix:
                    sum_w_ls_R_T[i_result] += w_ls * (
                        R_11[i_s] * cos_2phi * cos_2phi +
                        R_22[i_s] * sin_2phi * sin_2phi -
                        (R_12[i_s] + R_21[i_s]) * sin_2phi * cos_2phi)

        i_l = i_l + 1

    if progress_bar:
        pbar.update(len(table_l['z']) - pbar.n)
        pbar.close()
