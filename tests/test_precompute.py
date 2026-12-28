import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import angular_separation
from astropy.cosmology import LambdaCDM
from astropy.table import MaskedColumn, Table

from dsigma.precompute import precompute
from dsigma.precompute_engine import EquatorialGrid
from dsigma.stacking import number_of_pairs
from test_fixtures import test_catalogs


@pytest.mark.parametrize('n', [100, 500, 1000, 5000])
@pytest.mark.parametrize('pole', [None, 'North', 'South'])
def test_grid(test_catalogs, n, pole):
    # Check that the grid search works reliably.

    np.random.seed(0)

    table_l, table_s = test_catalogs

    if pole is not None:
        if pole == 'North':
            dec_min, dec_max = 70, 90
        else:
            dec_min, dec_max = -90, -70
        table_l['dec'] = np.rad2deg(np.arcsin(np.random.uniform(
            low=np.sin(np.deg2rad(dec_min)), high=np.sin(np.deg2rad(dec_max)),
            size=len(table_l)))) * u.deg
        table_s['dec'] = np.rad2deg(np.arcsin(np.random.uniform(
            low=np.sin(np.deg2rad(dec_min)), high=np.sin(np.deg2rad(dec_max)),
            size=len(table_l)))) * u.deg

    grid = EquatorialGrid(table_s['ra'].value, table_s['dec'].value, n)
    table_s = table_s[grid.argsort]

    for i_l in np.random.randint(0, high=len(table_l), size=1000):
        ra_l = table_l['ra'].quantity.to(u.deg)[i_l]
        dec_l = table_l['dec'].quantity.to(u.deg)[i_l]
        theta = angular_separation(
            ra_l, dec_l, table_s['ra'].quantity, table_s['dec'].quantity)
        theta = theta.to(u.deg).value
        for theta_search in [1, 2, 5, 10, 15]:
            use = np.zeros(len(table_s), dtype=bool)
            for i_min, i_max in zip(*grid.search(
                    ra_l.value, dec_l.value, theta_search)[1:]):
                # No double counting!
                assert not np.any(use[i_min:i_max])
                use[i_min:i_max] = True
            # No close pairs should be missed.
            assert not np.any(~use & (theta < theta_search))
            # No suggested pairs should be too far away.
            assert not np.any(
                theta[use] > theta_search + np.sqrt(360**2 + 180**2) / n)


def test_warnings_errors(test_catalogs):
    # Check that dsigma throws expected value errors.

    np.random.seed(0)

    rp_bins = np.logspace(-1, 0, 3)
    table_l, table_s = test_catalogs

    # non-flat cosmology
    cosmology = LambdaCDM(70, 0.2, 0.7)
    with pytest.raises(ValueError):
        precompute(table_l, table_s, rp_bins, cosmology=cosmology)

    # lens redshifts negative
    table_l['z'][0] *= -1
    with pytest.raises(ValueError):
        precompute(table_l, table_s, rp_bins)
    table_l['z'][0] *= -1

    # bins not sorted
    with pytest.raises(ValueError):
        precompute(table_l, table_s, rp_bins[::-1])

    # n_jobs invalid
    for n_jobs in [0, -1, 1.5]:
        with pytest.raises(ValueError):
            precompute(table_l, table_s, rp_bins, n_jobs=n_jobs)

    # table_c and table_n both given
    with pytest.raises(ValueError):
        precompute(table_l, table_s, rp_bins, table_c=Table(), table_n=Table())

    # table_n given, warning that column `z` is ignored
    table_n = Table()
    table_n['z'] = np.linspace(0.5, 1.0, 51)
    table_n['n'] = np.random.random(size=(len(table_n), 4))
    table_s['z_bin'] = np.random.randint(0, 4, len(table_s))
    with pytest.warns(UserWarning):
        precompute(table_l, table_s, rp_bins, table_n=table_n)

    table_s_orig = table_s

    # table_n given but table_s has no `z_bin` column
    table_s = table_s_orig.copy()
    table_s.remove_columns(['z', 'z_bin'])
    with pytest.raises(ValueError):
        precompute(table_l, table_s, rp_bins, table_n=table_n)

    # `z_bin` contains negative numbers
    table_s = table_s_orig.copy()
    table_s['z_bin'] = np.random.randint(0, 4, len(table_s))
    table_s['z_bin'][0] = -1
    table_s.remove_column('z')
    with pytest.raises(ValueError):
        precompute(table_l, table_s, rp_bins, table_n=table_n)

    # not all tomographic bins in table_n
    table_s = table_s_orig.copy()
    table_s['z_bin'] = np.random.randint(0, 5, len(table_s))
    table_s.remove_column('z')
    with pytest.raises(ValueError):
        precompute(table_l, table_s, rp_bins, table_n=table_n)

    # `z_l_max` larger than `z`
    table_s = table_s_orig.copy()
    table_s['z'] = np.random.random(len(table_s)) * 0.5 + 0.2
    table_s['z_l_max'] = table_s['z'] + 0.1
    with pytest.raises(ValueError):
        precompute(table_l, table_s, rp_bins)

    # table contains masked data
    table_s = table_s_orig.copy()
    for masked in [True, False]:
        mask = np.zeros(len(table_s), dtype=bool)
        if masked:
            mask[:10] = True
        table_s['z_bin'] = MaskedColumn(table_s['z_bin'], mask=mask)
        if masked:
            with pytest.raises(ValueError):
                precompute(table_l, table_s, rp_bins)


def test_overwrite(test_catalogs):
    # Check that calling precompute again removes old results.

    table_l, table_s = test_catalogs

    for n in [3, 4, 5]:
        rp_bins = np.logspace(-1, 0, n)
        table_l = precompute(table_l, table_s, rp_bins)
        for key in table_l.colnames:
            if key[:3] == 'sum':
                assert table_l[key].data.shape == (len(table_l), n - 1)


def test_coordinate_units(test_catalogs):
    # Check that the results do not depend on which units the angular
    # coordinates use.

    table_l, table_s = test_catalogs
    rp_bins = np.geomspace(0.1, 10, 11)
    n_pairs = number_of_pairs(precompute(table_l, table_s, rp_bins))
    table_s['ra'] = table_s['ra'].to(u.rad)
    assert np.all(
        n_pairs == number_of_pairs(precompute(table_l, table_s, rp_bins)))
    table_s['dec'] = table_s['dec'].to(u.deg).value
    assert np.all(
        n_pairs == number_of_pairs(precompute(table_l, table_s, rp_bins)))
    # Fold in an obvious error.
    table_s['ra'].unit = u.deg  # Unit was rad.
    assert not np.all(
        n_pairs == number_of_pairs(precompute(table_l, table_s, rp_bins)))
