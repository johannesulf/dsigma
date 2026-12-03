Precomputation
==============

We need to sum over all lens-source pairs when calculating the total galaxy-galaxy lensing signal and potential correction factors. That means we must look at each lens and sum over all sources that can form a pair with that lens. The precomputation part performs this summation over all sources for all objects in the lens catalog. It is computationally the most demanding task of ``dsigma``.

To run the precomputation, we must first make decisions regarding the radial binning, cosmology, and lens-source cuts. These choices are baked into the precomputed results and cannot be changed without rerunning the precomputation. The following example assumes Planck15 cosmology, radial bins going from :math:`0.1` to :math:`10 \, \mathrm{Mpc}/h` and we are using all lens-source pairs where :math:`z_l < z_s - 0.1`. ``dsigma`` supports running this expensive calculation on multiple CPU cores. Here we use four CPU cores.

.. note::
    On many modern Python installations, using more than one CPU core requires the call to :func:`dsigma.precompute.precompute` to be guarded by a ``if _name__ == "__main__":`` statement.

.. code-block:: python

    import numpy as np
    from astropy.cosmology import Planck15

    from dsigma.precompute import precompute

    rp_bins = np.logspace(-1, 1, 11)
    cosmology = Planck15
    table_s['z_l_max'] = table_s['z'] - 0.1

    # Perform the precomputation.
    precompute(table_l, table_s, rp_bins, cosmology=cosmology, comoving=True,
               progress_bar=True, n_jobs=4)

After the precomputation, we can stack the signal around each lens to obtain the total lensing signal. Cuts on the lens sample can be applied later, immediately before stacking. Consequently, after performing the precomputation, we can easily derive lensing signals for arbitrary sub-samples of the lens catalog.

Note that the radial bins in the precomputation can be specified using :mod:`astropy.units`. By default, units are assumed to be (comoving) physical distances in :math:`\mathrm{Mpc}/h`. However, the following are all valid options, including angular bins.

.. code-block:: python

    from astropy import units as u
    from astropy.cosmology import units as cu

    rp_bins = np.logspace(-1, 1, 11) * u.Mpc / cu.littleh
    rp_bins = np.logspace(-1, 1, 11) * u.Mpc  # no little-h correction
    rp_bins = np.logspace(-1, 1, 11) * u.arcmin  # angular bins

Finally, since the precomputation is the most computationally demanding phase, we may want to store those results to disk. In the above example, ``table_l`` is still an ``astropy`` table and supports a variety of file formats. Binary file formats such as HDF5 and parquet are particularly suitable. Note that HDF5 requires ``h5py`` and parquet ``pyarrow``.

.. code-block:: python

    table_l.write('precompute_results.hdf5', serialize_meta=True)
    table_l.write('precompute_results.parquet')

However, when reading the results, make sure to put the read command inside ``with u.add_enabled_units(cu):``. This ensures that all metadata can be read correctly.

.. code-block:: python

    from astropy import units as u
    from astropy.cosmology import units as cu
    from astropy.table import Table

    with u.add_enabled_units(cu):
        table_l = Table.read('precompute_results.hdf5')
