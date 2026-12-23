# DES Y6

This benchmark has the redshift distributions and the covariance of the Dark Energy Survey Year 6 data.
There is one benchmark for each combination of probes that DES analyses:

| Benchmark | Probes | Tracers | Data points |
| --- | --- | --- | --- |
| `desy6-1x2pt` | cosmic shear | 4 source bins | 282 |
| `desy6-2x2pt` | galaxy clustering and galaxy-galaxy lensing | 6 lens bins, 4 source bins | 378 |
| `desy6-3x2pt` | all of these | 6 lens bins, 4 source bins | 660 |

The reference spectra are not from DES, which uses the Limber approximation for shear and galaxy-galaxy lensing.
We have computed them by brute-force integration, without the Limber approximation at any multipole.
The numerical error of the spectra is about 1 part in 10⁷.
A separate calculation with FFTLog agrees to 7 parts in 10⁷.

## Inputs

The spectra are for the fiducial cosmology and the fiducial linear galaxy biases of the DES analysis.
The nonlinear matter power spectrum is computed with CAMB, using HMCode2020 with baryonic feedback.
There are no redshift-space distortions, magnification or intrinsic alignments, so this is not a model for the DES data.

## Covariance

The DES covariance is that of the binned correlation functions.
The errors of the spectra are therefore transformed to correlation functions, with the angular bins and the linear-bias scale cuts of DES.
The spectra are interpolated linearly between the multipoles, and errors above the last multipole do not enter the score.
The second lens bin is included, although DES excludes it from the main analysis.
The covariance is not modified for the marginalisation over nuisance parameters.

## Data

The redshift distributions and the covariance are from the file `3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits` of the DES Y6 data release, https://des.ncsa.illinois.edu/releases/y6a2.
Its SHA-256 checksum is `af563b28b5dc8a490e4ee0d9ebdebbe36fef06387f29ae27692205da6f6610e3`.
They are included here with the permission of the DES Collaboration.
The scale cuts and galaxy biases are from the CosmoSIS standard library, https://github.com/cosmosis-developers/cosmosis-standard-library, at commit `a51c641`.

## Computation

The tables in `data/` were created with the first command, and the spectra with the second, which takes about 3 minutes on 4 cores:

```sh
python -m angmark.benchmarks.desy6._make_data 3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits
python -m angmark.reference reference.npz desy6-3x2pt
```

## Citation

DES Collaboration (2026), https://arxiv.org/abs/2601.14559

Sanchez-Cid et al. (2026), https://arxiv.org/abs/2601.14859
