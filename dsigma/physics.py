"""Physics functions for the dsigma pipeline."""

from functools import partial

import numpy as np
from astropy import constants as c
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM
from astropy.cosmology import units as cu
from scipy.special import jn_zeros, jv

from . import default_cosmology

__all__ = ['critical_surface_density', 'effective_critical_surface_density',
           'lens_magnification_shear_bias', 'mpc_per_degree']


def mpc_per_degree(z, cosmology=None, comoving=False):
    """Calculate the conversion factor between angular and physical scales.

    Parameters
    ----------
    z : float or numpy.ndarray
        Redshift of the object.
    cosmology : astropy.cosmology or None, optional
        Cosmology to use for calculation. If ``None``, use
        ``dsigma.default_cosmology``. Default is ``None``.
    comoving : bool, optional
        Use comoving distance instead of physical distance when ``True``.
        Default is ``False``.

    Returns
    -------
    factor : astropy.units.quantity.Quantity
        Conversion factor.

    """
    cosmology = default_cosmology if cosmology is None else cosmology

    if comoving:
        d = cosmology.comoving_transverse_distance(z)
    else:
        d = cosmology.angular_diameter_distance(z)

    d = d.to(u.Mpc / cu.littleh, cu.with_H0(cosmology.H0))

    return (d / u.rad).to(u.Mpc / cu.littleh / u.deg)


def critical_surface_density(
        z_l, z_s, cosmology=None, comoving=True, d_l=None, d_s=None):
    """Compute the critical surface density.

    Parameters
    ----------
    z_l : float or numpy.ndarray
        Redshift of lens.
    z_s : float, numpy.ndarray, or None
        Redshift of source. If ``None``, only compute the pre-factor such that
        the critical surface density is obtained by dividing by
        ``(1 - d_l / d_s)``.
    cosmology : astropy.cosmology or None, optional
        Cosmology to assume for calculations. Only used if comoving distances
        are not passed. If ``None``, use ``dsigma.default_cosmology``. Default
        is ``None``.
    comoving : bool, optional
        Flag for using comoving instead of physical units. Default is ``True``.
    d_l : astropy.units.quantity.Quantity, optional
        Comoving transverse distance to the lens. If not given, it is
        calculated from the redshift provided. Default is ``None``.
    d_s : astropy.units.quantity.Quantity, optional
        Comoving transverse distance to the source. If not given, it is
        calculated from the redshift provided. Default is ``None``.

    Returns
    -------
    sigma_crit : astropy.units.quantity.Quantity
        Critical surface density for each lens-source pair.

    Raises
    ------
    ValueError
        If the cosmology is not flat.

    """
    cosmology = default_cosmology if cosmology is None else cosmology

    if cosmology.Ok0 != 0:
        msg = "dsigma does not support non-flat cosmologies."
        raise ValueError(msg)

    if d_l is None:
        d_l = cosmology.comoving_transverse_distance(z_l)
    if z_s is not None and d_s is None:
        d_s = cosmology.comoving_transverse_distance(z_s)

    with np.errstate(divide='ignore'):
        sigma_crit = c.c**2 / (4 * np.pi * c.G) * (1 + z_l) / d_l
        if z_s is not None:
            sigma_crit = sigma_crit / (1 - d_l / d_s)
            sigma_crit = np.where(d_s <= d_l, np.inf * sigma_crit.unit,
                                  sigma_crit)

    if comoving:
        sigma_crit /= (1.0 + z_l)**2

    return sigma_crit.to(
        cu.littleh * u.Msun / u.pc**2, cu.with_H0(cosmology.H0))


def effective_critical_surface_density(
        z_l, z_s, n_s, cosmology=None, comoving=True):
    """Compute the effective critical surface density.

    Parameters
    ----------
    z_l : float or numpy.ndarray
        Redshift of lens.
    z_s : numpy.ndarray
        Redshifts of sources.
    n_s : numpy.ndarray
        Fraction of source galaxies in each redshift bin. Does not need to be
        normalized.
    cosmology : astropy.cosmology or None, optional
        Cosmology to assume for calculations. If ``None``, use
        ``dsigma.default_cosmology``. Default is ``None``.
    comoving : bool, optional
        Flag for using comoving instead of physical units. Default is ``True``.

    Returns
    -------
    sigma_crit_eff : astropy.units.quantity.Quantity
        Effective critical surface density for the lens redshift given the
        source redshift distribution. Has the same length as `z_l`.

    """
    cosmology = default_cosmology if cosmology is None else cosmology
    d_l = cosmology.comoving_transverse_distance(z_l)
    d_s = cosmology.comoving_transverse_distance(z_s)

    if hasattr(z_l, '__len__'):
        z_l = np.repeat(z_l, len(z_s)).reshape((len(z_l), len(z_s)))
        d_l = np.repeat(d_l, len(z_s)).reshape(z_l.shape)
        z_s = np.tile(z_s, len(z_l)).reshape(z_l.shape)
        d_s = np.tile(d_s, len(z_l)).reshape(z_l.shape)
        n_s = np.tile(n_s, len(z_l)).reshape(z_l.shape)

    sigma_crit_eff_inv = 1.0 / critical_surface_density(
        z_l=z_l, d_l=d_l, z_s=z_s, d_s=d_s, cosmology=cosmology,
        comoving=comoving)
    sigma_crit_eff_inv = np.average(sigma_crit_eff_inv, weights=n_s, axis=-1)

    with np.errstate(divide='ignore'):
        return 1.0 / sigma_crit_eff_inv


def _to_camb(cosmology, z, k_max=1e3):
    r"""Convert an astropy cosmology object into a CAMB result object.

    Parameters
    ----------
    cosmology : astropy.cosmology.FlatLambdaCDM
        Astropy cosmology. Note that :math:`\sigma_8` and :math:`n_s` need to
        be defined in the cosmology's metadata.
    z : numpy.ndarray
        Redshifts for which to compute the power spectrum.
    k_max : float, optional
        The maximum wavenumber (in :math:`\mathrm{Mpc}^{-1}`) beyond which the
        power spectrum is assumed to be 0. Default is 1000.

    Returns
    -------
    results : camb.results.CAMBdata
        CAMB results object that contains information about the matter power
        spectrum.

    Raises
    ------
    ValueError:
        If the power spectrum parameters are not defined in ``cosmology.meta``
        or the cosmology has no radiation/neutrinos.
    TypeError
        If ``cosmology`` is not an instance of
        ``astropy.cosmology.FlatLambdaCDM``.
    ImportError
        If ``camb`` is not installed.

    """
    if not isinstance(cosmology, FlatLambdaCDM):
        msg = "Cosmology must be instance of astropy.cosmology.FlatLambdaCDM."
        raise TypeError(msg)

    if cosmology.Tcmb0 == 0 * u.K:
        msg = "Cosmology must have non-zero CMB temperature, i.e., Tcmb0 > 0."
        raise ValueError(msg)

    for key, desc in zip(
            ['n', 'sigma8'],
            ["power spectrum index", "amplitude of matter fluctations"]):
        if key not in cosmology.meta:
            msg = (f"The cosmology object metadata needs a value for `{key}`, "
                   f"the {desc}.")
            raise ValueError(msg)

    sigma_8 = cosmology.meta['sigma8']
    n_s = cosmology.meta['n']

    try:
        import camb
    except ImportError:
        msg = "CAMB needs to be installed for this operation."
        raise ImportError(msg)

    h = cosmology.H0.to(u.km / u.s / u.Mpc).value / 100
    a_s = 2e-9  # initial guess
    m_nu = cosmology.m_nu.to(u.eV).value

    # Note that astropy considers all neutrinos for Onu but CAMB only takes
    # into account massive neutrinos for "nu".
    pars = camb.set_params(
        H0=100 * h, omch2=(cosmology.Om0 - cosmology.Ob0) * h**2,
        ombh2=cosmology.Ob0 * h**2,
        omnuh2=(
            cosmology.Onu0 - 0.227107318 * cosmology.Ogamma0 * cosmology.Neff *
            np.mean(m_nu == 0)) * h**2,
        TCMB=cosmology.Tcmb0.to(u.K).value,
        num_nu_massless=cosmology.Neff * np.mean(m_nu == 0),
        num_nu_massive=np.sum(m_nu > 0),
        nu_mass_eigenstates=len(np.unique(m_nu[m_nu > 0])),
        nu_mass_numbers=np.unique(m_nu[m_nu > 0], return_counts=True)[1],
        nu_mass_fractions=[np.average(m_nu == m_nu_i, weights=m_nu) for
                           m_nu_i in np.unique(m_nu[m_nu > 0])],
        nu_mass_degeneracies=cosmology.Neff / len(m_nu) * np.unique(
            m_nu[m_nu > 0], return_counts=True)[1],
        ns=n_s, As=a_s, NonLinear='NonLinear_pk', kmax=k_max, redshifts=z)

    results = camb.get_results(pars)
    a_s *= (sigma_8 / results.get_sigma8_0())**2
    pars.InitPower.set_params(ns=n_s, As=a_s)
    results = camb.get_results(pars)

    return results


def _gaussian_quadrature_2d(f, n_x, x_min, x_max, n_y, y_min, y_max):
    """Integrate a two-dimensional function using Gaussian quadrature.

    Parameters
    ----------
    f : callable
        Function to integrate.
    n_x : int
        Number of points in the x-dimension.
    x_min : float
        Lower integration limit for x.
    x_max : float
        Upper integration limit for x.
    n_y : int
        Number of points in the y-dimension.
    y_min : float
        Lower integration limit for y.
    y_max : float
        Upper integration limit for y.

    Returns
    -------
    integral : float
        Computed integral.

    """
    x, w_x = np.polynomial.legendre.leggauss(n_x)
    x = (x_max - x_min) / 2.0 * x + (x_max + x_min) / 2.0
    w_x = w_x * (x_max - x_min) / 2.0

    y, w_y = np.polynomial.legendre.leggauss(n_y)
    y = (y_max - y_min) / 2.0 * y + (y_max + y_min) / 2.0
    w_y = w_y * (y_max - y_min) / 2.0

    x, y = np.meshgrid(x, y)
    z = f(x.ravel(), y.ravel())
    w_z = np.outer(w_x, w_y).T.ravel()

    return np.sum(z * w_z)


def lens_magnification_shear_bias(
        theta, alpha_l, z_l, z_s, cosmology=None, n_z=10, n_ell=1000,
        bessel_function_zeros=100, k_max=1e3):
    r"""Compute the lens magnification bias to the mean tangential shear.

    This function is based on equations (13) and (14) in Unruh et al. (2020).

    Parameters
    ----------
    theta : float, numpy.ndarray or astropy.units.quantity.Quantity
        Angular separation :math:`\theta` from the lens sample. If it has no
        unit, assume the value is given in radians.
    alpha_l : float
        Local slope of the flux distribution of lenses near the flux limit.
    z_l : float or numpy.ndarray
        Redshift of lens. Can also be a array if ``theta`` is an array.
    z_s : float or numpy.ndarray
        Redshift of source. Can also be a array if ``theta`` is an array.
    cosmology : astropy.cosmology or None, optional
        Cosmology to assume for calculations. If ``None``, use
        ``dsigma.default_cosmology``. Note that :math:`\sigma_8` and
        :math:`n_s` need to be defined in the cosmology's metadata. Default is
        ``None``.
    n_z : int, optional
        Number of redshift bins used in the integral. Larger numbers will be
        more accurate. Default is 10.
    n_ell : int, optional
        Number of :math:`\ell` bins used in the integral. Larger numbers will
        be more accurate. Default is 1000.
    bessel_function_zeros : int, optional
        The calculation involves an integral over the second order Bessel
        function :math:`J_2 (\ell \theta)` from :math:`\ell = 0` to
        :math:`\ell = \infty`. In practice, this function replaces the upper
        bound with the bessel_function_zeros-th zero point of the Bessel
        function. Larger number should lead to more accurate results. However,
        in practice, this also requires larger `n_ell`. Particularly, `n_ell`
        should never fall below `bessel_function_zeros`. Default is 100.
    k_max : float, optional
        The maximum wavenumber (in :math:`\mathrm{Mpc}^{-1}`) beyond which the
        power spectrum is assumed to be 0. Default is 1000.

    Returns
    -------
    gt : float or numpy.ndarray
        Bias in the mean tangential shear due to lens magnification effects.

    """
    cosmology = default_cosmology if cosmology is None else cosmology

    if not isinstance(theta, u.Quantity):
        theta *= u.rad
    theta = theta.to(u.rad).value

    r = _to_camb(cosmology, np.linspace(np.amax(z_l), 0, 10))
    p = r.get_matter_power_interpolator(hubble_units=False, k_hunit=False).P

    def f(theta, z_l, z_s, z, ell):
        z_u, idx = np.unique(z, return_inverse=True)
        k = (ell + 0.5) / ((1 + z) * cosmology.angular_diameter_distance(
            z_u).to(u.Mpc).value[idx])
        return ((1 + z)**2 * ell * jv(2, ell * theta) *
                (cosmology.H0 / cosmology.H(z_u)[idx]) *
                cosmology.angular_diameter_distance(z_u, z_l)[idx] /
                cosmology.angular_diameter_distance(z_l) *
                cosmology.angular_diameter_distance(z_u, z_s)[idx] /
                cosmology.angular_diameter_distance(z_s) *
                np.where(k > k_max, 0, np.array(
                    [np.squeeze(p(z_i, k_i)) for z_i, k_i in zip(z, k)])))

    ell_max = np.amax(jn_zeros(2, bessel_function_zeros)) / theta

    if not hasattr(theta, '__len__'):
        integral = _gaussian_quadrature_2d(
            partial(f, theta, z_l, z_s), n_z, 0, z_l, n_ell, 0, ell_max)
    else:
        if not hasattr(z_l, '__len__'):
            z_l = np.repeat(z_l, len(theta))
        if not hasattr(z_s, '__len__'):
            z_s = np.repeat(z_s, len(theta))
        integral = np.array([_gaussian_quadrature_2d(
            partial(f, theta[i], z_l[i], z_s[i]), n_z, 0, z_l[i], n_ell, 0,
            ell_max[i]) for i in range(len(theta))])

    integral = integral * u.Mpc**3  # units for the P(k) used earlier

    return (2 * (alpha_l - 1) * 9 * cosmology.H0**3 * cosmology.Om0**2 /
            (8 * np.pi * c.c**3) * integral).to(u.dimensionless_unscaled).value
