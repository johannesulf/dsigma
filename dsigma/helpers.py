"""Convenience functions for the dsigma pipeline."""

from warnings import warn

import numpy as np
from astropy import units as u
from scipy.interpolate import make_interp_spline

from . import default_cosmology

__all__ = ['in_degrees', 'interpolate_over_redshift', 'spherical_to_cartesian']


def interpolate_over_redshift(f, z, *args, **kwargs):
    """Interpolate a function over redshift.

    For many cosmological calculations such as comoving distances performing
    the precise calculation for all objects in the catalog would be very
    expensive. Instead, we can perform the calculation on a grid in redshift
    and then interpolate. For most calculations, this is extremely accurate
    and much faster.

    Parameters
    ----------
    f : callable
        Function to evaluate over redshift.
    z : numpy.ndarray
        Redshifts to evaluate.
    *args
        Additional arguments passed to `f`.
    **kwargs
        Extra keyword arguments passed to `f`.

    Returns
    -------
    f_of_z : numpy.ndarray or astropy.units.quantity.Quantity
        Interpolated values.

    """
    z_min, z_max = np.amin(z), np.amax(z)

    if z_min == z_max:
        return np.repeat(f(z[0], *args, **kwargs), len(z))

    a_support = np.linspace(1.0 / (1 + z_max), 1.0 / (1 + z_min), 10000)
    y_support = f(1 / a_support - 1, *args, **kwargs)

    # Interpolating the sorted array is faster.
    idx = np.argsort(z)
    y_sorted = make_interp_spline(a_support, y_support)(1.0 / (1 + z[idx]))
    y = np.empty_like(y_sorted)
    y[idx] = y_sorted

    if isinstance(y_support, u.Quantity):
        y = y * y_support.unit

    return y


def in_degrees(angle):
    """Add a degree unit to an angle if it doesn't have a unit, yet.

    Parameters
    ----------
    angle : astropy.units.quantity.Quantity
        Angle with or without units.

    Returns
    -------
    angle : astropy.units.quantity.Quantity
        Angle with units.

    """
    if angle.unit == u.Unit(''):
        angle = u.Quantity(angle.value, u.deg, copy=False)
    return angle.to(u.deg)


def spherical_to_cartesian(ra, dec):
    """Convert spherical coordinates to Cartesian coordinates on a unit sphere.

    Parameters
    ----------
    ra : astropy.units.quantity.Quantity
        Right ascension.
    dec : astropy.units.quantity.Quantity
        Declination.

    Returns
    -------
    x, y, z : float or numpy.ndarray
        Cartesian coordinates.

    """
    x = np.cos(ra) * np.cos(dec)
    y = np.sin(ra) * np.cos(dec)
    z = np.sin(dec)
    return x, y, z


def check_table(table, columns, ignore_missing=False):
    """Check that a table has the required columns and no masked data.

    Parameters
    ----------
    table : astropy.table.Table
        Astropy table.
    columns : list of str
        Column names which are checked.
    ignore_missing : bool
        If ``True``, ignore missing columns, i.e., only check that they do
        not contain masked data if they exist. Default is ``False``.

    Raises
    ------
    KeyError
        If any column does not exist and `ignore_missing` is ``False``.
    ValueError
        If any column has masked entries.

    """
    for column in columns:
        if not ignore_missing and column not in table.colnames:
            msg = f"The table is missing the required column `{column}`. "
            if column == 'field_jk':
                msg += ("This column is added by "
                        "`dsigma.jackknife.compute_jackknife_fields`.")
            elif column[:3] == 'sum':
                msg += ("This column is added by "
                        "`dsigma.precompute.precompute` "
                        "if all required inputs are provided.")
            else:
                msg += ("See https://dsigma.readthedocs.io/en/stable/workflow/"
                        "preparation.html for required columns.")
            raise KeyError(msg)

        if (column in table.colnames and
                isinstance(table[column].data, np.ma.MaskedArray) and
                np.any(table[column].data.mask)):
            msg = f"The column `{column}` contains masked entries."
            raise ValueError(msg)


def process_cosmology(cosmology, warn_none=True):
    """Process the cosmology the user provided.

    Parameters
    ----------
    cosmology : astropy.cosmology.Cosmology or None
        User-provided cosmology.
    warn_none : bool
        Whether to warn is `cosmology` is ``None``.

    Returns
    -------
    cosmology
        If `cosmology` is ``None``, the default cosmology is returned.
        Otherwise, `cosmology` is returned directly.

    Raises
    ------
    ValueError
        If the cosmology has spatial curvature.

    Warns
    -----
    UserWarning
        If `cosmology` is ``None`` and `warn_none` is ``True``.

    """
    if cosmology is None:
        if warn_none:
            msg = f'No cosmology specified. Using {default_cosmology}.'
            warn(msg, UserWarning, stacklevel=2)
        cosmology = default_cosmology

    if cosmology.Ok0 != 0:
        msg = "dsigma does not support non-flat cosmologies."
        raise ValueError(msg)

    return cosmology
