# cython: language_level=3, boundscheck=False, wraparound=False
# cython: nonecheck=False, cdivision=True, initializedcheck=False
"""Main computational loop for dsigma."""

from libc.math cimport sin, cos, sqrt, fmax, pow, asin, acos, atan2, pi

import numpy as np
from astropy import constants as c
from astropy import units
from astropy_healpix import HEALPix
from scipy.spatial import cKDTree
from tqdm import tqdm


cdef double sigma_crit_factor = (
    1e-6 * c.c**2 / (4 * np.pi * c.G)).to(units.Msun / units.pc).value


cdef class EquatorialGrid():

    cdef int n
    cdef double[::1] ra_bins, dec_bins, sin_dec_bins, cos_dec_bins
    cdef public long long[::1] sort, unsort, idx

    def __init__(self, ra, dec, n):
        self.n = n
        self.ra_bins = np.linspace(0, 2 * np.pi, n + 1)
        self.dec_bins = np.linspace(-np.pi / 2.0, +np.pi / 2.0, n + 1)
        self.sin_dec_bins = np.sin(self.dec_bins)
        self.cos_dec_bins = np.cos(self.dec_bins)
        pixel = (n * np.digitize(np.deg2rad(dec), self.dec_bins) +
                 np.digitize(np.deg2rad(ra), self.ra_bins))
        self.sort = np.argsort(pixel)
        self.unsort = np.argsort(self.sort)
        self.idx = np.cumsum(np.bincount(pixel, minlength=n * n))

    cdef add(self, list i_min, list i_max, int i_ra_min, int i_ra_max,
             int i_dec):
        if i_ra_min < 0 or i_ra_max > self.n:
            if i_ra_min < 0:
                i_ra_min += self.n
            else:
                i_ra_max -= self.n
            if (self.idx[self.n * i_dec + i_ra_min] !=
                    self.idx[self.n * i_dec + self.n]):
                i_min.append(self.idx[self.n * i_dec + i_ra_min])
                i_max.append(self.idx[self.n * i_dec + self.n])
            if (self.idx[self.n * i_dec] !=
                    self.idx[self.n * i_dec + i_ra_max + 1]):
                i_min.append(self.idx[self.n * i_dec])
                i_max.append(self.idx[self.n * i_dec + i_ra_max + 1])
        else:
            if (self.idx[self.n * i_dec + i_ra_min] !=
                    self.idx[self.n * i_dec + i_ra_max + 1]):
                i_min.append(self.idx[self.n * i_dec + i_ra_min])
                i_max.append(self.idx[self.n * i_dec + i_ra_max + 1])


    cpdef search(self, double x, double y, double z, double d_sq):
        cdef double ra = atan2(y, x)
        cdef double dec = asin(z)
        cdef double sin_dec = sin(dec)
        cdef double cos_dec = cos(dec)

        cdef double theta = acos(1 - d_sq / 2)
        cdef double dec_min = dec - theta, dec_max = dec + theta

        # Determine the bin edges in dec that intersect with the search radius.
        cdef int i_dec_min = 0, i_dec_max = self.n
        if dec_min > - pi / 2:
            i_dec_min = int(self.n * (dec_min + pi / 2) / pi) + 1
        if dec_max < pi / 2:
            i_dec_max = int(self.n * (dec_max + pi / 2) / pi)

        # For each dec bin edge, find the ra ranges and corresponding bins.
        cdef int i
        cdef double cos_diff_ra, diff_ra, ra_min, ra_max
        cdef list i_ra_min_edges = [], i_ra_max_edges = []
        for i in range(i_dec_min, i_dec_max + 1):

            # Entire dec bin edge in search radius.
            if cos_dec * self.cos_dec_bins[i] < 1e-9:
                i_ra_min_edges.append(0)
                i_ra_max_edges.append(self.n - 1)
                continue

            # Small angles may numerically become 0 but that's fine. The bin
            # that constains the ra and dec around the search radius will be
            # included, even if the angle becomes 0.
            cos_diff_ra = (1 - d_sq / 2 - sin_dec * self.sin_dec_bins[i]) / (
                           cos_dec * self.cos_dec_bins[i])

            # Entire dec bin edge in search radius.
            if cos_diff_ra <= -1:
                i_ra_min_edges.append(0)
                i_ra_max_edges.append(self.n - 1)
                continue

            diff_ra = acos(cos_diff_ra)
            i_ra_min_edges.append(int(self.n * (ra - diff_ra) / (2 * pi)))
            i_ra_max_edges.append(int(self.n * (ra + diff_ra) / (2 * pi)))

        cdef list i_min = [], i_max = []
        cdef int i_dec_edge, i_dec_center = int(self.n * (ra / (2 * pi)))
        cdef int i_ra_min, i_ra_max

        for i_dec in range(i_dec_min, i_dec_max):

            # The center is inside the dec bin. This is a special case.
            if i_dec == i_dec_center:
                diff_ra = theta
                i_ra_min = int(self.n * (ra - diff_ra) / (2 * pi))
                i_ra_max = int(self.n * (ra + diff_ra) / (2 * pi)) + 1
                self.add(i_min, i_max, i_ra_min, i_ra_max, i_dec)
                continue

            i_dec_edge = i_dec - i_dec_min

            if i_dec < i_dec_center:
                i_dec_edge += 1 # Look at the upper dec bin edge.

            self.add(i_min, i_max, i_ra_min_edges[i_dec_edge],
                     i_ra_max_edges[i_dec_edge], i_dec)

        return i_min, i_max


def precompute_engine(
        pix_l, n_pix_l, pix_s, n_pix_s, d_sq_bins, table_l, table_s,
        table_r, bint comoving, float weighting, int nside, grid, counter,
        progress_bar=False):
    """Sum over all lens-source pairs.

    Parameters
    ----------
    pix_l : numpy.ndarray
        HEALPix pixels containing lenses.
    n_pix_l : numpy.ndarray
        Number of lenses in each HEALPix pixel.
    pix_s : numpy.ndarray
        HEALPix pixels containing sources.
    n_pix_s : numpy.ndarray
        Number of sources in each HEALPix pixel.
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
    nside : int
        nside parameter used by HEALPix.
    counter : multiprocessing.Value
        Shared counter used to track progress between processes.
    progress_bar : bool, optional
        Whether to show a progress bar tracking the processed lens pixels.

    """
    cdef long long[::1] n_pix_l_c = n_pix_l
    cdef long long[::1] n_pix_s_c = n_pix_s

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

    hp = HEALPix(nside, order='ring')
    xyz_pix_l = np.column_stack(hp.healpix_to_xyz(pix_l))
    xyz_pix_s = np.column_stack(hp.healpix_to_xyz(pix_s))
    kdtree = cKDTree(xyz_pix_s)
    cdef double[::1] x_pix_l = np.ascontiguousarray(xyz_pix_l[:, 0])
    cdef double[::1] y_pix_l = np.ascontiguousarray(xyz_pix_l[:, 1])
    cdef double[::1] z_pix_l = np.ascontiguousarray(xyz_pix_l[:, 2])
    cdef double[::1] x_pix_s = np.ascontiguousarray(xyz_pix_s[:, 0])
    cdef double[::1] y_pix_s = np.ascontiguousarray(xyz_pix_s[:, 1])
    cdef double[::1] z_pix_s = np.ascontiguousarray(xyz_pix_s[:, 2])

    cdef long long i_pix_l, i_l, i_l_min, i_l_max
    cdef long long i_pix_s, i_s, i_s_min, i_s_max
    cdef int i_bin, n_bins = len(d_sq_bins) // len(table_l['z'])  - 1
    cdef long long i_result
    cdef double d_sq_pix_max, d_sq_pix_min, dx, dy, dz, d_sq
    cdef double u, v, u_sq, v_sq, sin_2phi, cos_2phi, e_t, w_ls, sigma_crit
    cdef double inf = float('inf'), summand

    # Approximate healpy.pixelfunc.max_pixrad. The following is a
    # reverse-engineered, empirical upper bound.
    cdef double max_pixrad = 1.05 * hp.pixel_resolution.to(units.rad).value

    if progress_bar:
        pbar = tqdm(total=len(pix_l))

    while True:

        # Get the next lens pixel to process.
        with counter.get_lock():
            i_pix_l = counter.value
            counter.value += 1

        if i_pix_l >= len(pix_l):
            break

        if i_pix_l == 0:
            i_l_min = 0
        else:
            i_l_min = n_pix_l_c[i_pix_l - 1]
        i_l_max = n_pix_l_c[i_pix_l]

        # Loop over all lenses in the pixel.
        for i_l in range(i_l_min, i_l_max):
            d_sq = d_sq_bins_c[(i_l + 1) * (n_bins + 1) - 1]

            # Loop over all possible sources.
            for i_s_min, i_s_max in zip(*grid.search(
                    x_l[i_l], y_l[i_l], z_l[i_l], d_sq)):
                for i_s in range(i_s_min, i_s_max):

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
                        sum_w_ls_1_minus_e_rms_sq[i_result] += (w_ls * (1 - e_rms[i_s] * e_rms[i_s]))
                    if has_m_sel:
                        sum_w_ls_m_sel[i_result] += w_ls * m_sel[i_s]
                    if has_R_matrix:
                        sum_w_ls_R_T[i_result] += w_ls * (
                            R_11[i_s] * cos_2phi * cos_2phi +
                            R_22[i_s] * sin_2phi * sin_2phi -
                            (R_12[i_s] + R_21[i_s]) * sin_2phi * cos_2phi)

        if progress_bar:
            pbar.update(i_pix_l + 1 - pbar.n)

    if progress_bar:
        pbar.update(len(pix_l) - pbar.n)
        pbar.close()
