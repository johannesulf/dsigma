from importlib.util import find_spec

import numpy as np
import pytest
from astropy import units as u
from astropy.cosmology import WMAP1
from astropy.table import Table

from dsigma import precompute, stacking
from test_fixtures import test_catalogs


@pytest.mark.parametrize('stacking_function', [
    stacking.excess_surface_density, stacking.tangential_shear])
def test_correction_factors(test_catalogs, stacking_function):
    # Check that all correction factors are correctly included.

    table_l, table_s = test_catalogs
    rp_bins = np.logspace(0, 1, 11)

    table_l = precompute.precompute(table_l, table_s, rp_bins)
    kwargs = dict(scalar_shear_response_correction=True,
                  matrix_shear_response_correction=True,
                  shear_responsivity_correction=True,
                  selection_bias_correction=True, return_table=True)

    result = stacking_function(table_l, **kwargs)
    if stacking_function == stacking.excess_surface_density:
        key = 'ds'
    else:
        key = 'gt'

    assert np.allclose(
        result[key], result[f'{key}_raw'] / result['1+m'] / result['R_t'] /
        result['2R'] / result['1+m_sel'], rtol=0, atol=1e-9)


@pytest.mark.parametrize('stacking_function', [
    stacking.excess_surface_density, stacking.tangential_shear])
def test_random_subtraction(test_catalogs, stacking_function):
    # Check that random subtraction works.

    table_l, table_s = test_catalogs
    rp_bins = np.logspace(0, 1, 11)

    table_l = precompute.precompute(table_l, table_s, rp_bins)
    kwargs = dict(scalar_shear_response_correction=True,
                  matrix_shear_response_correction=True,
                  shear_responsivity_correction=True,
                  selection_bias_correction=True,
                  table_r=table_l, random_subtraction=True)

    assert np.all(0 == stacking_function(table_l, **kwargs))

    kwargs['random_subtraction'] = False
    with pytest.warns():
        stacking_function(table_l, **kwargs)


@pytest.mark.parametrize('stacking_function', [
    stacking.excess_surface_density, stacking.tangential_shear])
def test_boost_factor(test_catalogs, stacking_function):
    # Check that the boost factor works.

    table_l, table_s = test_catalogs
    rp_bins = np.logspace(0, 1, 11)

    table_l = precompute.precompute(table_l, table_s, rp_bins)
    kwargs = dict(boost_correction=True, table_r=table_l)

    assert np.allclose(
        stacking_function(table_l), stacking_function(table_l, **kwargs),
        rtol=0, atol=1e-9)

    kwargs['boost_correction'] = False
    with pytest.warns():
        stacking_function(table_l, **kwargs)


@pytest.mark.skipif(find_spec('camb') is None, reason="CAMB not installed.")
def test_lens_magnification(test_catalogs):
    # Check that lens magnification doesn't crash and passes sanity check.

    table_l, table_s = test_catalogs
    rp_bins = np.logspace(0, 1, 11)

    table_l = precompute.precompute(table_l, table_s, rp_bins)
    ds_lm = stacking.lens_magnification_bias(table_l, 2.0)

    assert np.all(ds_lm > 0)

@pytest.mark.parametrize('stacking_function', [
    stacking.excess_surface_density, stacking.tangential_shear])
def test_bias_correction(test_catalogs, stacking_function):
    # Check that scalar and matrix response corrections work.

    table_l, table_s = test_catalogs
    rp_bins = np.logspace(0, 1, 11)

    for key in ['R_11', 'R_12', 'R_21', 'R_22']:
        table_s[key] = 1
    table_s['m'] = 0

    table_l_0 = precompute.precompute(table_l.copy(), table_s, rp_bins)

    table_s_m = table_s.copy()
    m = 0.05
    table_s_m['m'] = m
    for key in ['e_1', 'e_2']:
        table_s_m[key] *= 1 + m
    table_l_m = precompute.precompute(table_l.copy(), table_s_m, rp_bins)
    assert np.allclose(
        stacking_function(table_l_0),
        stacking_function(table_l_m, scalar_shear_response_correction=True),
        rtol=0, atol=1e-9)

    table_s_R = table_s.copy()
    # Unfortunately, the identity below doesn't hold in general. It's only
    # an average correction that's exact under certain special conditions.
    R = [[0.9, 0.0], [0.0, 0.9]]
    for i in [1, 2]:
        for j in [1, 2]:
            table_s_R[f'R_{i}{j}'] = R[i - 1][j - 1]
        table_s_R[f'e_{i}'] = table_s[f'e_{i}'] * table_s_R[f'R_{i}{i}']
    table_l_R = precompute.precompute(table_l.copy(), table_s_R, rp_bins)
    assert np.allclose(
        stacking_function(table_l_0),
        stacking_function(table_l_R, matrix_shear_response_correction=True),
        rtol=0, atol=1e-9)


def test_matrix_shear_response_correction():
    # Check that matrix response corrections work, including the sign of the
    # (R_12 + R_21) component.
    n_s = 100

    # Sources on an arc around lens with (close to) purely tangential shear.
    # Note that the (R_12 + R_21) term involves sin(2 phi) * cos(2 phi). Thus,
    # phi going from 0 to 45 degrees would reveal an error.
    phi = np.deg2rad(np.linspace(0, 45, n_s))
    g = 0.01 * np.array([np.cos(2 * phi), np.sin(2 * phi)])
    R = np.array([[0.9, 0.1], [0.4, 1.1]])
    e_t = []
    for e, r, flip in [(g, np.eye(2), False), (R @ g, R, False),
                       (R @ g, R, True)]:
        # The shear is purely tangential only in the small separation limit.
        table_s = Table(
            {'ra': 30 + 0.01 * np.sin(phi), 'dec': 0.01 * np.cos(phi),
             'z': np.ones(n_s), 'w': np.ones(n_s), 'e_1': e[0], 'e_2': e[1]})
        table_s['R_11'], table_s['R_12'], table_s['R_21'], table_s['R_22'] =\
            r.ravel()
        table_l = Table(
            {'ra': [30.0], 'dec': [0.0], 'z': [0.2], 'w_sys': [1.0]})
        if flip:
            table_s['R_12'] = -table_s['R_12']
            table_s['R_21'] = -table_s['R_21']
        precompute.precompute(table_l, table_s, np.array([0, 10]) * u.deg)
        e_t.append(stacking.tangential_shear(
            table_l, matrix_shear_response_correction=True))
    assert np.isclose(e_t[0], e_t[1], rtol=0, atol=1e-9)
    assert not np.isclose(e_t[0], e_t[2], rtol=0, atol=1e-9)


def test_missing_randoms_raises(test_catalogs):
    # Check that without randoms, we cannot compute boost factors or random
    # subtraction.

    table_l, table_s = test_catalogs
    rp_bins = np.logspace(0, 1, 11)
    precompute.precompute(table_l, table_s, rp_bins)

    for f in [stacking.tangential_shear, stacking.excess_surface_density]:
        for boost_correction, random_subtraction in (
                [True, False], [False, True]):
            with pytest.raises(ValueError):
                f(table_l, boost_correction=boost_correction,
                  random_subtraction=random_subtraction)


def test_conflict_raises(test_catalogs):
    # Check that giving conflicting options for lenses and randoms raises an
    # error.

    table_l, table_s = test_catalogs
    table_r = table_s.copy()
    rp_bins = np.logspace(0, 1, 11)
    precompute.precompute(table_l, table_s, rp_bins)
    precompute.precompute(table_r, table_s, rp_bins[:-1])
    with pytest.raises(ValueError):
        stacking.excess_surface_density(
            table_l, table_r, random_subtraction=True)
    precompute.precompute(table_r, table_s, rp_bins[:-1], cosmology=WMAP1)
    with pytest.raises(ValueError):
        stacking.excess_surface_density(
            table_l, table_r, random_subtraction=True)


def test_missing_precompute_raises(test_catalogs):
    # Check that without precompute, the user gets the correct error message.
    table_l, table_s = test_catalogs
    with pytest.raises(KeyError, match='precompute'):
        stacking.excess_surface_density(table_l)
