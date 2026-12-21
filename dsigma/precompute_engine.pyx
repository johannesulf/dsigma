# cython: language_level=3, boundscheck=False, wraparound=False
# cython: nonecheck=False, cdivision=True, initializedcheck=False
"""Main computational loop for dsigma."""

from libc.math cimport sin, cos, sqrt, fmin, fmax, pow, asin, acos, atan2, pi, floor

import numpy as np
from astropy import constants as c
from astropy import units
from tqdm import tqdm


cdef double sigma_crit_factor = (
    1e-6 * c.c**2 / (4 * np.pi * c.G)).to(units.Msun / units.pc).value


cdef int bsearch(long long i, long long* idx, int n):
    cdef int i_min = 0, i_max = n
    return i_min


cdef class EquatorialGrid():

    cdef int n
    cdef double[::1] ra_bins, dec_bins, sin_dec_bins, cos_dec_bins
    cdef public long long[::1] n_obj

    def __init__(self, n, n_obj=None):
        """Initialize an equatorial grid for fast lookup.

        Parameters
        ----------
        n : int
            Number of bins in ra and dec.
        n_obj : numpy.ndarray, optional
            Cumulative number of objects in each bin, starting with 0. Must
            have length n^2 + 1. Default is ``None``.

        Raises
        ------
        ValueError
            If `n_obj` doesn't have the right length.

        """
        self.n = n
        self.ra_bins = np.linspace(0, 2 * np.pi, n + 1)
        self.dec_bins = np.linspace(-np.pi / 2.0, +np.pi / 2.0, n + 1)
        self.sin_dec_bins = np.sin(self.dec_bins)
        self.cos_dec_bins = np.cos(self.dec_bins)
        if n_obj is None:
            self.n_obj = np.zeros(n**2 + 1, dtype=np.int64)
        else:
            if len(n_obj) != n**2 + 1:
                msg = f"`n_obj` must have length {n**2 + 1}, not {len(n_obj)}."
                raise ValueError(msg)
            self.n_obj = n_obj

    def __reduce__(self):
        return self.__class__, (self.n, np.asarray(self.n_obj))

    def argsort(self, ra, dec):
        """Sort coordinates and create lookup table.

        Parameters
        ----------
        ra : numpy.ndarray
            Right ascension in radians.
        dec : numpy.ndarray
            Declination in radians.

        Returns
        -------
        idx : numpy.ndarray
            Indices that sort the coordinates according to the internal grid.

        Raises
        ------
        ValueError
            If values are outside [0, 2 pi) for `ra` and [-pi/2, pi/2] for
            `dec`.

        """
        if not (np.all(ra >= 0) and np.all(ra < 2 * np.pi) and
                np.all(dec >= -np.pi / 2) and np.all(dec <= np.pi / 2)):
            msg = "`ra` and/or `dec` outside allowed ranges."
            raise ValueError(msg)
        i_ra = np.digitize(ra, self.ra_bins) - 1
        i_dec = np.digitize(dec, self.dec_bins) - 1
        i_dec = np.where(i_dec == self.n, self.n - 1, i_dec)
        i_obj = self.n * i_dec + i_ra
        self.n_obj = np.cumsum(np.bincount(i_obj, minlength=self.n**2),
                               dtype=np.int64)
        self.n_obj = np.insert(self.n_obj, 0, 0)
        return np.argsort(i_obj)

    cdef int add(self, long long[::1] i_obj_min, long long[::1] i_obj_max,
                 int counter, int i_dec, int i_ra_min, int i_ra_max) noexcept:
        if i_ra_min < 0 or i_ra_max >= self.n:
            if i_ra_min < 0:
                i_ra_min += self.n
            else:
                i_ra_max -= self.n
            if (self.n_obj[self.n * i_dec + i_ra_min] !=
                    self.n_obj[self.n * i_dec + self.n]):
                i_obj_min[counter] = self.n_obj[self.n * i_dec + i_ra_min]
                i_obj_max[counter] = self.n_obj[self.n * i_dec + self.n]
                counter += 1
            if (self.n_obj[self.n * i_dec] !=
                    self.n_obj[self.n * i_dec + i_ra_max + 1]):
                i_obj_min[counter] = self.n_obj[self.n * i_dec]
                i_obj_max[counter] = self.n_obj[self.n * i_dec + i_ra_max + 1]
                counter += 1
        else:
            if (self.n_obj[self.n * i_dec + i_ra_min] !=
                    self.n_obj[self.n * i_dec + i_ra_max + 1]):
                i_obj_min[counter] = self.n_obj[self.n * i_dec + i_ra_min]
                i_obj_max[counter] = self.n_obj[self.n * i_dec + i_ra_max + 1]
                counter += 1
        return counter

    cdef (int, int) i_ra_range(
            self, double ra, double sin_dec_1, double sin_dec_2,
            double cos_dec_1, double cos_dec_2, double d_sq):
        if cos_dec_1 * cos_dec_2 < 1e-9:
            return 0, self.n
        cdef double cos_diff_ra, diff_ra
        cos_diff_ra = (1 - d_sq / 2 - sin_dec_1 * sin_dec_2) / (
            cos_dec_1 * cos_dec_2)
        cos_diff_ra = fmax(cos_diff_ra, -1)
        diff_ra = acos(cos_diff_ra)
        cdef int i_ra_min = <int>(floor(self.n * (ra - diff_ra) / (2 * pi)))
        cdef int i_ra_max = <int>(floor(self.n * (ra + diff_ra) / (2 * pi)))
        return i_ra_min, i_ra_max


    cpdef search(self, double x, double y, double z, double d_sq):
        cdef double ra = atan2(y, x)
        cdef double dec = asin(z)
        cdef double sin_dec = sin(dec)
        cdef double cos_dec = cos(dec)

        cdef double theta = acos(1 - d_sq / 2)
        cdef double dec_min = dec - theta, dec_max = dec + theta

        # Determine the dec bins whose upper or lower bound intersects with the
        # search radius.
        cdef int i_dec_min = 0, i_dec_max = self.n
        if dec_min > - pi / 2:
            i_dec_min = int(self.n * (dec_min + pi / 2) / pi)
        if dec_max < pi / 2:
            i_dec_max = int(self.n * (dec_max + pi / 2) / pi)

        # Determine which dec bin includes the search center.
        cdef int i_dec_center = int(self.n * (dec + pi / 2) / pi)

        # Go upward through the dec bins and find the ra ranges.
        cdef int i_dec, i_ra_min, i_ra_max, counter = 0
        cdef double sin_dec_obj, cos_dec_obj
        i_obj_min_py = np.zeros(2 * (i_dec_max - i_dec_min + 1), dtype=int)
        i_obj_max_py = np.zeros(2 * (i_dec_max - i_dec_min + 1), dtype=int)
        cdef long long[::1] i_obj_min = i_obj_min_py
        cdef long long[::1] i_obj_max = i_obj_max_py

        for i_dec in range(i_dec_min, i_dec_max + 1):
            if (i_dec == 0 and dec_min <= - pi / 2) or (
                    i_dec == self.n and dec_max >= + pi / 2):
                i_ra_min, i_ra_max = 0, self.n
            else:
                if i_dec < i_dec_center:
                    sin_dec_obj = self.sin_dec_bins[i_dec + 1]
                    cos_dec_obj = self.cos_dec_bins[i_dec + 1]
                elif i_dec > i_dec_center:
                    sin_dec_obj = self.sin_dec_bins[i_dec]
                    cos_dec_obj = self.cos_dec_bins[i_dec]
                else:
                    # Find dec where maximum ra-range is.
                    sin_dec_obj = sin_dec / (1 - d_sq / 2)
                    sin_dec_obj = fmax(
                        sin_dec_obj, self.sin_dec_bins[i_dec_center])
                    sin_dec_obj = fmin(
                        sin_dec_obj, self.sin_dec_bins[i_dec_center + 1])
                    cos_dec_obj = sqrt(1 - sin_dec_obj * sin_dec_obj)
                i_ra_min, i_ra_max = self.i_ra_range(
                    ra, sin_dec, sin_dec_obj, cos_dec, cos_dec_obj, d_sq)
                counter = self.add(i_obj_min, i_obj_max, counter, i_dec,
                                   i_ra_min, i_ra_max)

        return counter, i_obj_min_py[:counter], i_obj_max_py[:counter]

def precompute_engine(
        d_sq_bins, table_l, table_s, table_r, bint comoving, float weighting,
        grid, counter, progress_bar=False):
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
    comoving : bool
        Whether the critical surface density assumes comoving coordinates.
    weighting : float
        The exponent of weighting of each lens-source pair by the critical
        surface density. A natural choice is -2 which minimizes shape noise.
    grid : EquatorialGrid
        Grid for fast lookup.
    counter : multiprocessing.Value
        Shared counter used to track progress between processes.
    progress_bar : bool, optional
        Whether to show a progress bar tracking the processed lens pixels.

    """
    cdef double[::1] d_com_l = table_l['d_com']
    cdef double[::1] d_com_s
    if 'd_com' in table_s:
        d_com_s = table_s['d_com']
    cdef double[::1] x_l = table_l['x']
    cdef double[::1] y_l = table_l['y']
    cdef double[::1] z_l = table_l['z']
    cdef double[::1] redshift_l = table_l['redshift']
    cdef double[::1] x_s = table_s['x']
    cdef double[::1] y_s = table_s['y']
    cdef double[::1] z_s = table_s['z']
    cdef double[::1] w_s = table_s['w']
    cdef double[::1] e_1 = table_s['e_1']
    cdef double[::1] e_2 = table_s['e_2']
    cdef double[::1] redshift_s = table_s['redshift']
    cdef double[::1] d_com_l_max = table_s['d_com_l_max']

    cdef bint has_sigma_crit_eff = 'sigma_crit_eff' in table_l
    cdef int n_z_bins = 0
    cdef double[::1] sigma_crit_eff
    cdef long long[::1] z_bin
    if has_sigma_crit_eff:
        n_z_bins = len(table_l['sigma_crit_eff']) // len(table_l['z'])
        sigma_crit_eff = table_l['sigma_crit_eff']
        z_bin = table_s['z_bin']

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
    cdef double[::1] sum_w_ls_e_t_sigma_crit = table_r['sum w_ls e_t sigma_crit']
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
    cdef long long i_l, i_s, i_result
    cdef int r, n_r
    cdef long long[:] i_s_min, i_s_max
    cdef double d_sq_pix_max, d_sq_pix_min, dx, dy, dz, d_sq
    cdef double u, v, u_sq, v_sq, sin_2phi, cos_2phi, e_t, w_ls, sigma_crit
    cdef double inf = float('inf'), summand

    if progress_bar:
        pbar = tqdm(total=len(table_l['z']))

    while True:

        # Get the next lens to process.
        with counter.get_lock():
            i_l = counter.value
            counter.value += 1

        if i_l >= len(table_l['z']):
            break

        d_sq = d_sq_bins_c[(i_l + 1) * (n_bins + 1) - 1]
        n_r, i_s_min, i_s_max = grid.search(
            x_l[i_l], y_l[i_l], z_l[i_l], d_sq)

        for r in range(n_r):
            for i_s in range(i_s_min[r], i_s_max[r]):

                if d_com_l[i_l] > d_com_l_max[i_s]:
                    continue

                dx = x_l[i_l] - x_s[i_s]
                dy = y_l[i_l] - y_s[i_s]
                dz = z_l[i_l] - z_s[i_s]
                d_sq = dx * dx + dy * dy + dz * dz

                if (d_sq > d_sq_bins_c[i_l * (n_bins + 1) + n_bins] or
                        d_sq <= d_sq_bins_c[i_l * (n_bins + 1)]):
                    continue
                else:
                    i_bin = n_bins
                    while i_bin >= 0:
                        if d_sq > d_sq_bins_c[i_l * (n_bins + 1) + i_bin]:
                            break
                        i_bin -= 1

                if has_sigma_crit_eff:
                    sigma_crit = sigma_crit_eff[
                        i_l * n_z_bins + z_bin[i_s]]
                elif d_com_l[i_l] < d_com_s[i_s]:
                    sigma_crit = (sigma_crit_factor * (1 + redshift_l[i_l]) *
                        d_com_s[i_s] / d_com_l[i_l] /
                        (d_com_s[i_s] - d_com_l[i_l]))
                    if comoving:
                        sigma_crit /= (1.0 + redshift_l[i_l]) * (1.0 + redshift_l[i_l])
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

        if progress_bar:
            pbar.update(i_l + 1 - pbar.n)

    if progress_bar:
        pbar.update(len(table_l['z']) - pbar.n)
        pbar.close()
