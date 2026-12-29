# Redshift distributions from binny

These benchmarks use the redshift distributions that [binny](https://github.com/binny-org/binny) 2.6.0 provides for a number of surveys.
Some are forecasts with a fitted form, and some are the distributions that the surveys released.

| Benchmark | Distributions | Kind | Tracers |
| --- | --- | --- | --- |
| `binny-lsst-y1` | LSST Year 1 | forecast | 5 clustering, 5 shear |
| `binny-lsst-y10` | LSST Year 10 | forecast | 10 clustering, 5 shear |
| `binny-roman-optimistic` | Roman HLS, optimistic | forecast | 10 clustering, 10 shear |
| `binny-roman-conservative` | Roman HLS, conservative | forecast | 10 clustering, 10 shear |
| `binny-roman-wide` | Roman wide survey | forecast | 10 clustering, 10 shear |
| `binny-euclid-wl` | Euclid weak lensing | forecast | 10 shear |
| `binny-euclid-spec` | Euclid spectroscopic sample | forecast | 4 clustering |
| `binny-euclid-dr3` | Euclid DR3-like | simulation | 13 clustering, 13 shear |
| `binny-des-y6` | DES Year 6 | released | 6 clustering, 4 shear |
| `binny-kids-450` | KiDS-450 | released | 4 shear |
| `binny-kids-kv450` | KiDS+VIKING-450 | released | 5 shear |
| `binny-kids-1000` | KiDS-1000 | released | 5 shear |
| `binny-kids-1000-vdb22` | KiDS-1000, calibration of van den Busch et al. (2022) | released | 5 shear |
| `binny-kids-legacy` | KiDS-Legacy | released | 6 shear |
| `binny-desi-ngc` | DESI DR1, North Galactic Cap | released | 6 clustering |
| `binny-desi-sgc` | DESI DR1, South Galactic Cap | released | 6 clustering |

binny provides the distributions, but not the analysis of each survey.
All benchmarks therefore have one common analysis, which is that of the N5K challenge: the same multipoles between 2 and 2000 without scale cuts, all spectra between all tracers, and a Gaussian covariance.
This makes the benchmarks conservative: an analysis with scale cuts and with the covariance of the survey is less sensitive to errors in the spectra.
The suite `desy6` is such a benchmark for DES Year 6.
A code that passes a benchmark here is therefore accurate enough for these kernels in the survey itself.
This does not cover terms that the kernels here do not have, such as redshift-space distortions, magnification or intrinsic alignments.

The following presets of binny are not included.
The terms for the redistribution of the tables of DES Year 1 and Year 3, HSC, SPHEREx and LSST DP2 are not established.
binny has no number densities for the bright galaxies of 4MOST, the Euclid DR1-like sources and the lenses of HSC Year 3.

## Inputs

**Forecasts.**
The distributions have a fitted form, which binny evaluates on our redshift grids.
The grids have a step of 0.001 in ln(1+z).
They end where binny ends its own grids for a tolerance of 1 in 10⁴ galaxies beyond the end.
This is at redshift 6.9 for LSST, 5.2 for Euclid and 11.8 for Roman.
The end of the grids says more about the tails of the fitted forms than about the surveys.
The bins of `binny-euclid-spec` have hard edges in redshift.
Their grid has a step of 0.002, and every edge lies midway between two samples.

**Released tables and simulations.**
The distributions of DES, KiDS and Euclid DR3-like are tables.
We read each table linearly between its redshifts, and as zero outside.
A table that does not start at redshift zero starts from a value of zero there.
The grids of the benchmarks contain the redshifts of the tables, and are refined to a step of at most 0.002 in ln(1+z).
The lenses and the sources of `binny-euclid-dr3` have the same 13 bins.

**DESI.**
binny computes the distributions of the six samples of each Galactic cap from the released densities.
The distributions start and end with a hard edge.
Their grid has a step of 0.002, and every edge lies midway between two samples.
The samples are `BGS_ANY`, `BGS_BRIGHT`, `BGS_BRIGHT-21.5`, `LRG`, `ELG_LOPnotqso` and `QSO`, in this order.
The three samples of bright galaxies overlap, which the covariance ignores.

The power spectrum and the background are computed by CAMB for the Planck 2018 cosmology, with the nonlinear power spectrum of its default halo model.
The clustering kernels are the redshift distributions per unit distance, with a galaxy bias of one.

## Covariance

The covariance is that of Gaussian fields.
The noise follows from the number densities and the ellipticity scatter per component, and the sky fraction from the area.

| Benchmark | Number densities | Ellipticity scatter | Area in deg² |
| --- | --- | --- | --- |
| LSST | total of the preset, shared between the bins by binny | preset, 0.26 | 14 000 and 18 000, from the publication |
| Roman | total of the preset, shared between the bins by binny | preset, 0.37 for both components | 2000 and 18 000, from the publication |
| Euclid forecasts | preset | preset, 0.30 for both components | 15 000, from the publication |
| Euclid DR3-like | preset, for each bin | that of the forecast | that of the forecast |
| DES Year 6 | lenses: counts over area; sources: published effective densities | published, for each bin | 4031 |
| KiDS | published effective densities | published, for each bin | 360, 341, 777 and 967 |
| DESI | weighted densities of the samples | | 3756 and 1984, the smallest of the samples |

binny has no areas for LSST, Roman and Euclid.
For `binny-kids-1000-vdb22`, it has no published statistics, and we use those of KiDS-1000.

## Reference spectra

The reference spectra are computed by direct quadrature.
Clustering kernels from tables, and those with hard edges, are interpolated linearly between their samples.
Their tracers are marked as not smooth.
This applies to the clustering tracers of `binny-euclid-spec`, `binny-euclid-dr3`, `binny-des-y6`, `binny-desi-ngc` and `binny-desi-sgc`.
All shear kernels are smooth, since they are integrals of the distributions, and they are cubic splines.

We estimate the numerical error from a second calculation with 1.5 times the number of points in every integral, at the multipoles 2, 203 and 2000.
The difference is given relative to the geometric mean of the two auto-spectra.
It was computed for nine benchmarks, with at least one of each kind.

- Shear and smooth clustering kernels: below 1 part in 10⁸ (`binny-kids-450`, `binny-kids-legacy`, `binny-euclid-wl`, `binny-lsst-y10`, `binny-roman-wide`).
- Clustering kernels from tables: 7 parts in 10⁸ at multipole 203 and up to 7 parts in 10⁶ at multipole 2000 (`binny-des-y6`, `binny-euclid-dr3`).
- Clustering kernels with hard edges: 2 parts in 10⁷ for `binny-euclid-spec`, and for `binny-desi-sgc` 8 parts in 10⁷ at multipole 203 and 6 parts in 10⁵ at multipole 2000.

In all cases, the change in the score from these differences is below 10⁻⁵.

## Computation

The tables are made by `make.py` in this folder, which requires `pybinny` and `camb`.
The file `requirements.txt` records the versions of all packages that were used to compute the tables and the reference spectra.
The spectra of each benchmark were computed with the following command, and then collected in `reference.npz`:

```sh
python -m angmark.reference lsst-y1.npz binny-lsst-y1
```

## Data and licences

The tables of this suite are derived from binny, which is distributed under the MIT licence.
The licence of binny does not cover the data of the surveys:

- The DESI DR1 data are licensed under CC BY 4.0. Data credit: Dark Energy Spectroscopic Instrument (DESI) Collaboration, https://data.desi.lbl.gov/doc/acknowledgments/
- The KiDS data products are licensed under CC BY 4.0, https://kids.strw.leidenuniv.nl/acknowledgements.php
- The Euclid DR3-like distributions are a simulation, not Euclid data, and are licensed under CC BY 4.0: Cardone, Pezzotta, Sciotti & Tutusaus, https://doi.org/10.5281/zenodo.10212464
- The DES Year 6 redshift distributions are from the DES Y6 data release, https://des.ncsa.illinois.edu/releases/y6a2, and are included here with the permission of the DES Collaboration.

The forecasts and our own part of the tables are distributed under the MIT licence of this repository.

## Citation

Šarčević, van der Wild & Polen (2026), binny: Flexible binning algorithms for cosmology, https://github.com/binny-org/binny

binny names these publications for the distributions:

- LSST: The LSST Dark Energy Science Collaboration (2018), https://arxiv.org/abs/1809.01669
- Roman: Wenzl et al. (2022), https://arxiv.org/abs/2112.07681
- Euclid forecasts: Euclid Collaboration: Blanchard et al. (2020), https://arxiv.org/abs/1910.09273
- Euclid DR3-like: https://arxiv.org/abs/2510.09118
- DES Year 6: https://arxiv.org/abs/2509.07943, https://arxiv.org/abs/2509.07964, https://arxiv.org/abs/2510.23566, https://arxiv.org/abs/2601.14484
- KiDS-450: Hildebrandt et al. (2017), https://arxiv.org/abs/1606.05338
- KiDS+VIKING-450: Hildebrandt et al. (2020), https://arxiv.org/abs/1812.06076
- KiDS-1000: Hildebrandt et al. (2021), https://arxiv.org/abs/2007.15635
- KiDS-1000, second calibration: van den Busch et al. (2022), https://arxiv.org/abs/2204.02396
- KiDS-Legacy: https://arxiv.org/abs/2503.19440, https://arxiv.org/abs/2503.19441
