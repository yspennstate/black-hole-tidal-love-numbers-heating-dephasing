# Exact Darboux Ladders for Relativistic Tidal Love Numbers, Reflective Compactness Scaling, Horizon Tidal Heating, and Inspiral Dephasing

**Zenodo Preprint:** DOI [10.5281/zenodo.25700710](https://doi.org/10.5281/zenodo.25700710) — [Zenodo Record 25700710](https://zenodo.org/record/25700710)

**Author:** Yitzchak Shmalo
**Affiliations:** Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem, Jerusalem, Israel; Axia (BRAG Research Partnership).

## Overview

This repository contains the LaTeX source, compiled PDF, $75$-digit `python-flint` ARB interval-arithmetic and double-precision DOP853 ODE verification script, machine-readable numerical outputs, and all $12$ vector PDF figures for the paper *Exact Darboux Ladders for Relativistic Tidal Love Numbers, Reflective Compactness Scaling, Horizon Tidal Heating, and Inspiral Dephasing*.

### Main Results (5 Theorems)

- **Theorem 2.1:** Exact first-order Darboux ladder factorization ($D_{\ell+1}^- D_\ell^+ = \mathcal{H}_\ell + (\ell+1)^2$) and terminating Regge--Wheeler static polynomials across all spins $s\in\{0,1,2\}$ in 4D ($k_\ell^{\mathrm{BH}}=0$), the exact $D$-dimensional tangent law $k_\ell^{(0,D)} = \frac{\Gamma(\hat{\ell}+1)^4}{2\pi\Gamma(2\hat{\ell}+1)\Gamma(2\hat{\ell}+2)}\tan(\pi\hat{\ell})$, and the exact rational half-integer RG beta function $\beta_{m+1/2}^{\mathrm{RG}} = ((2m+1)!!)^4 / (16^{m+1}(2m+1)!(2m+2)!)$.
- **Theorem 3.1:** Exact Wronskian second solutions for reflective exotic compact objects at $r_0 = 2M(1+\epsilon)$, unified Dirichlet logarithmic versus Neumann linear dichotomy with exact harmonic-number subleading constants ($H_2=3/2$, $H_4=25/12$, $2H_\ell$), exact negative Robin surface-mode resonance pole $\kappa_*(\epsilon)$, and exact Chandrasekhar Darboux map to the even-parity electric Zerilli-Dirichlet Love number $k_2^{\mathrm{E},\mathrm{Dir}}(\epsilon) \sim [20(7+3\ln\epsilon)]^{-1}$ and deformability $\Lambda_{\mathrm{ECO}}^{\mathrm{E},\mathrm{Dir}}(\epsilon) \sim 16/[15(7+3\ln\epsilon)]$.
- **Theorem 4.1:** Exact monomial Möbius Wronskian $W_{\mathrm{M}}(C) = -\frac{128}{5}C^{10}(1-2C)^3 < 0$ of the Hinderer--Damour--Nagar quadrupolar formula $k_2(C,y_R)$, universal bounded-$y_R$ horizon collapse $k_2 \sim \frac{1}{5}(1-2C)^2$, and exact general-relativistic junction relation $y_R^{\mathrm{ext}} = y_R^{\mathrm{int}} - 3$ for incompressible stars up to the Buchdahl ceiling $C < 4/9$.
- **Theorem 5.1:** Exact purely imaginary near-zone Kerr tidal response $\mathcal{F}_{\ell m}^{(s),\mathrm{Kerr}}(\omega)$ with superradiant sign reversal across $\omega = m\Omega_H$, and exact universal fluctuation--dissipation identity linking $\operatorname{Im}\mathcal{F}_{\ell m}^{(s),\mathrm{Kerr}}$ directly to low-frequency black-hole greybody factors $\Gamma_{\ell m s}^{\mathrm{low}}(\omega)$.
- **Theorem 6.1:** Exact stationary-phase approximation (SPA) double integrals for $5\mathrm{PN}$ tidal dephasing and $2.5\mathrm{PN}/4\mathrm{PN}$ horizon tidal heating, exact white-noise Cramér--Rao floor, and marginalized three-parameter Fisher bounds on GW170817, Einstein Telescope, and LISA EMRIs/SMBBHs.

## Repository Contents

- `tex/main.tex` — LaTeX manuscript source with linked table of notation.
- [`tex/main.pdf`](tex/main.pdf) — Compiled PDF manuscript.
- `tex/figures/fig01_*.pdf` through `fig12_*.pdf` — All 12 pure-black-text vector PDF figures.
- `code/verify_and_plot.py` — Self-contained verification and figure generation script (requires `numpy`, `scipy`, `matplotlib`, and `python-flint`).
- `data/verification_summary.json` — Machine-readable 75-digit ARB and DOP853 ODE verification summary.
- `data/verified_refs.json` — Crossref-verified metadata for all 52 external bibliographic references.

## Reproducing the Figures and Verification

```bash
python3 code/verify_and_plot.py --out-dir .
```

## Method

Built within the Math Brain research program (`https://github.com/yspennstate/math-brain-public`).
