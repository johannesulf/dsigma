import argparse
import os

import numpy as np
from astropy import units as u
from astropy.cosmology import units as cu
from astropy.cosmology import Planck15
from astropy.table import Table, vstack

from dsigma.precompute import precompute
from dsigma.jackknife import compress_jackknife_fields
from dsigma.jackknife import compute_jackknife_fields, jackknife_resampling
from dsigma.stacking import excess_surface_density

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Calculate the lensing signal around BOSS galaxies.')

    parser.add_argument('survey', help='the lensing survey')
    args = parser.parse_args()

    cosmology = Planck15
    rp_bins = np.logspace(-1, 1.6, 14) * u.Mpc
    z_bins = np.array([0.15, 0.31, 0.43, 0.54, 0.70])

    table_l = vstack([Table.read('galaxy_DR12v5_CMASSLOWZTOT_South.fits.gz'),
                      Table.read('galaxy_DR12v5_CMASSLOWZTOT_North.fits.gz')])
    table_r = vstack([Table.read('random0_DR12v5_CMASSLOWZTOT_South.fits.gz'),
                      Table.read('random0_DR12v5_CMASSLOWZTOT_North.fits.gz')])

    table_l['w_sys'] = table_l['WEIGHT_NOZ'] + table_l['WEIGHT_CP'] - 1
    table_r['w_sys'] = 1

    keys = dict(z='Z', ra='RA', dec='DEC', w_sys='w_sys')
    for table in [table_l, table_r]:
        for new_key, old_key in keys.items():
            table.rename_column(old_key, new_key)
        table.keep_columns(keys.keys())

    table_l = table_l[table_l['z'] >= np.amin(z_bins)]
    table_r = table_r[table_r['z'] >= np.amin(z_bins)][::5]

    if args.survey.lower() == 'decade':

        table_s = Table.read('decade_ngc.hdf5', path='catalog')
        table_n = Table.read('decade_ngc.hdf5', path='calibration')

        table_s['z_l_max'] = np.array(
            [0.0, 0.381, 0.619, 0.803])[table_s['z_bin']] - 0.1

        stacking_kwargs = dict(scalar_shear_response_correction=True,
                               matrix_shear_response_correction=True)

    elif args.survey.lower() == 'des':

        table_s = Table.read('des_y3.hdf5', path='catalog')
        table_n = Table.read('des_y3.hdf5', path='calibration')

        table_s['z_l_max'] = np.array(
            [0.0, 0.358, 0.631, 0.872])[table_s['z_bin']] - 0.1

        stacking_kwargs = dict(scalar_shear_response_correction=True,
                               matrix_shear_response_correction=True)

    elif args.survey.lower() == 'hsc':

        table_s = Table.read('hsc_y3.hdf5', path='catalog')
        table_n = Table.read('hsc_y3.hdf5', path='calibration')

        z_ave = np.array([np.average(table_n['z'], weights=table_n['n'][:, z_bin])
                          for z_bin in range(4)])
        table_s['z_l_max'] = z_ave[table_s['z_bin']] - 0.3

        stacking_kwargs = dict(scalar_shear_response_correction=True,
                               shear_responsivity_correction=True,
                               selection_bias_correction=True)

    elif args.survey.lower() == 'kids':

        table_s = Table.read('kids_legacy.hdf5', path='catalog')
        table_n = Table.read('kids_legacy.hdf5', path='calibration')

        table_s['z_l_max'] = np.array([0.1, 0.42, 0.58, 0.71, 0.90, 1.14])[
            table_s['z_bin']] - 0.1

        stacking_kwargs = dict(scalar_shear_response_correction=True)

    else:
        raise ValueError("Survey must be 'decade', 'des', 'hsc' or 'kids'.")

    precompute_kwargs = dict(
        table_n=table_n, n_jobs=os.cpu_count(), comoving=True,
        cosmology=cosmology, progress_bar=True)

    # Pre-compute the signal.
    precompute(table_l, table_s, rp_bins, **precompute_kwargs)
    precompute(table_r, table_s, rp_bins, **precompute_kwargs)

    # Drop all lenses and randoms that did not have any nearby source.
    table_l = table_l[np.sum(table_l['sum 1'], axis=1) > 0]
    table_r = table_r[np.sum(table_r['sum 1'], axis=1) > 0]

    centers = compute_jackknife_fields(
        table_l, 100, weights=np.sum(table_l['sum 1'], axis=1), seed=0)
    compute_jackknife_fields(table_r, centers)

    # Stack the signal.
    stacking_kwargs['random_subtraction'] = True

    for lens_bin, (z_min, z_max) in enumerate(zip(z_bins[:-1], z_bins[1:])):
        table_l_bin = compress_jackknife_fields(
            table_l[(z_min <= table_l['z']) & (table_l['z'] < z_max)])
        table_r_bin = compress_jackknife_fields(
            table_r[(z_min <= table_r['z']) & (table_r['z'] < z_max)])

        result = excess_surface_density(
            table_l_bin, table_r=table_r_bin, return_table=True,
            **stacking_kwargs)
        result['ds_err'] = np.sqrt(np.diag(jackknife_resampling(
            excess_surface_density, table_l_bin, table_r=table_r_bin,
            **stacking_kwargs)))

        for key in result.colnames:
            # Drop little h from units.
            if key[:2] == 'rp':
                result[key] = result[key].to(u.Mpc, cu.with_H0(Planck15.H0))
            if key[:2] == 'ds':
                result[key] = result[key].to(
                    u.Msun / u.pc**2, cu.with_H0(Planck15.H0))

        result.write(f'{args.survey.lower()}_{lens_bin}.ecsv', overwrite=True)
