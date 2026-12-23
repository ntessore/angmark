# N5K challenge, recomputed spectra

These benchmarks are the same as `n5k`, except for the reference spectra.
The original spectra have two known errors, which are explained by `angmark info n5k`.
We have therefore run the brute-force calculation again, with accurate spherical Bessel functions and without the Limber approximation at any multipole.

The numerical error of the recomputed spectra is about 1 part in 10⁸.
A separate calculation with FFTLog agrees to 5 parts in 10⁷.

The kernels of the challenge start at redshift 0.0058.
We continue them to the origin, where the clustering kernels are zero and the lensing efficiency is one.

## Computation

The spectra were computed with the following command, which takes about 10 minutes on 4 cores:

```sh
python -m angmark.reference reference.npz n5kfix-full n5kfix-half n5kfix-quarter
```

The benchmarks for multipoles below 200 use the same spectra.

## Citation

Leonard et al. (2023), https://arxiv.org/abs/2212.04291
