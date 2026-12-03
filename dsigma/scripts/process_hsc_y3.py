"""Script to process HSC Y3 data."""

import lzma
import shutil
import tempfile

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack


def process_hsc_y3():
    """Process raw HSC Y3 data.

    The script assumes the following files to be present in the working
    directory.

    * ``GAMA09H.fits.xz``
    * ``GAMA15H.fits.xz``
    * ``HECTOMAP.fits.xz``
    * ``VVDS.fits.xz``
    * ``WIDE12H.fits.xz``
    * ``XMM.fits.xz``
    * ``nz.fits``

    It will produce the file ``hsc_y3.hdf5`` containing the processed source
    catalog and calibration :math:`n(z)`. To limit memory usage, the
    script temporarily unzips the source catalogs in the working directory,
    which requires about 1.1 GB of additional free disk space.

    """
    print("Reading in catalog data...")

    table_s = []

    keys = dict(  # noqa: C408
        ra='i_ra', dec='i_dec', z_bin='hsc_y3_zbin',
        e_1='i_hsmshaperegauss_e1', e_2='i_hsmshaperegauss_e2',
        w='i_hsmshaperegauss_derived_weight',
        m='i_hsmshaperegauss_derived_shear_bias_m',
        e_rms='i_hsmshaperegauss_derived_rms_e',
        R_2='i_hsmshaperegauss_resolution', mag_A='i_apertureflux_10_mag',
        b_mode_mask='b_mode_mask')

    for field in ['GAMA09H', 'GAMA15H', 'HECTOMAP', 'VVDS', 'WIDE12H', 'XMM']:
        with (lzma.open(f'{field}.fits.xz') as fstream_xz,
              tempfile.NamedTemporaryFile(dir='.') as fstream):
            shutil.copyfileobj(fstream_xz, fstream)
            fstream.flush()
            table_s.append(Table())
            with fits.open(fstream.name) as hdul:
                for key, value in keys.items():
                    table_s[-1][key] = hdul[1].data[value]
            # Remove regions with large B-modes.
            table_s[-1] = table_s[-1][table_s[-1]['b_mode_mask'] == 1]
            table_s[-1].remove_column('b_mode_mask')

    table_s = vstack(table_s)

    # HSC uses a different sign convention.
    table_s['e_2'] = -table_s['e_2']

    # Remove galaxies with bimodal P(z)'s.
    table_s = table_s[table_s['z_bin'] > 0]
    # Adjust redshift bin definition.
    table_s['z_bin'] = table_s['z_bin'].data.astype('int8') - 1

    print("Calculating selection bias...")
    d_R_2 = 0.01
    d_mag_A = 0.025
    # eq. (18) in 2304.00703
    table_s['m_sel'] = (
        0.01919 * (table_s['R_2'] < 0.3 + d_R_2) / d_R_2 -
        0.05854 * (table_s['mag_A'] > 25.5 - d_mag_A) / d_mag_A)
    table_s.remove_column('mag_A')

    print("Writing data...")
    table_s.write('hsc_y3.hdf5', path='catalog', overwrite=True)
    table_n = Table.read('nz.fits')
    # Create the columns expected by dsigma.
    table_n.rename_column('Z_MID', 'z')
    table_n['n'] = np.column_stack([table_n[f'BIN{i + 1}'] for i in range(4)])
    table_n.keep_columns(['z', 'n'])
    table_n.write('hsc_y3.hdf5', path='calibration', overwrite=True,
                  append=True)

    print("Done!")


if __name__ == "__main__":
    process_hsc_y3()
