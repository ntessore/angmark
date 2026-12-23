# Survey presets of binny

These benchmarks use the redshift distributions that [binny](https://github.com/binny-org/binny) provides for a number of surveys.
The distributions are the survey presets of binny 2.4.0, which follow the forecasts of each survey.
They are not the measured distributions of the surveys.

| Benchmark | Preset | Tracers |
| --- | --- | --- |
| `binny-des-y1` | DES Year 1 | 5 clustering, 4 shear |
| `binny-lsst-y1` | LSST Year 1 | 5 clustering, 5 shear |
| `binny-lsst-y10` | LSST Year 10 | 10 clustering, 5 shear |
| `binny-roman-optimistic` | Roman HLS, optimistic | 10 clustering, 10 shear |
| `binny-roman-conservative` | Roman HLS, conservative | 10 clustering, 10 shear |
| `binny-roman-wide` | Roman wide survey | 10 clustering, 10 shear |
| `binny-euclid-wl` | Euclid weak lensing | 10 shear |
| `binny-euclid-spec` | Euclid spectroscopic sample | 4 clustering |

The presets of binny with tabulated distributions (DESI, LSST DP2) are not included.

binny provides the distributions, but not the analysis choices of the surveys.
All benchmarks therefore use the choices of the N5K challenge: the same multipoles between 2 and 2000 without scale cuts, all spectra between all tracers, and a Gaussian covariance.

## Inputs

The presets are evaluated on our own redshift grids, which are finer and longer than the default grids of binny.
The grids end where less than 1 in 10⁴ galaxies of the underlying Smail distribution remain.
This is at redshift 12 for Roman, where the distributions have a long tail.

The bins of `binny-euclid-spec` have hard edges in redshift.
Their grid has a step of 0.002, and every edge lies midway between two samples.

The power spectrum and the background are computed by CAMB for the Planck 2018 cosmology, with the nonlinear power spectrum of its default halo model.
The clustering kernels are the redshift distributions per unit distance, with a galaxy bias of one.

The covariance is that of Gaussian fields.
The noise follows from the number densities and the ellipticity scatter of each preset, and the sky fraction from its area.
Each bin has the share of the number density that binny computes for it.
For the ellipticity scatter of DES Year 1, which binny does not provide, we use 0.27 per component (Troxel et al. 2018, https://arxiv.org/abs/1708.01538).

## Reference spectra

The reference spectra are computed by direct quadrature.
For `binny-euclid-spec`, the kernels are interpolated linearly between their samples, so that each hard edge is a ramp over one step of the grid.
The tracers of this benchmark are therefore marked as not smooth.
All other kernels are cubic splines.

The numerical error of the spectra is below 1 part in 10⁸, and about 2 parts in 10⁷ for `binny-euclid-spec`.
This is the difference to a calculation with 1.5 times the number of points in every integral.

A code that reads the kernels of `binny-euclid-spec` as cubic splines is expected to have a score of Δχ² = 0.09.

## Computation

The tables are made by `make.py` in this folder, which requires `pybinny==2.4.0` and `camb`.
The spectra were computed with the following commands:

```sh
python -m angmark.reference des.npz binny-des-y1
python -m angmark.reference lsst-y1.npz binny-lsst-y1
python -m angmark.reference lsst-y10.npz binny-lsst-y10
python -m angmark.reference roman.npz binny-roman-optimistic binny-roman-conservative binny-roman-wide
python -m angmark.reference euclid-wl.npz binny-euclid-wl
python -m angmark.reference euclid-spec.npz binny-euclid-spec
```

## Data

The tables are distributed under the MIT licence of this repository.
binny is distributed under the MIT licence.

## Citation

Šarčević, van der Wild & Polen (2026), binny: Flexible binning algorithms for cosmology, https://github.com/binny-org/binny

binny names these publications for its presets, and none for DES:

- LSST: The LSST Dark Energy Science Collaboration (2018), https://arxiv.org/abs/1809.01669
- Roman: Wenzl et al. (2022), https://arxiv.org/abs/2112.07681
- Euclid: Euclid Collaboration: Blanchard et al. (2020), https://arxiv.org/abs/1910.09273
