# Hi, I'm Georgios 👋🏼

**Research software for stochastic simulation, stiff equations and probabilistic learning.**

I'm **Georgios Vourvachakis (Vakis)**, an independent researcher working on numerical methods for stochastic and stiff partial differential equations, probabilistic machine learning and generative modelling, almost surely in JAX. I build open, tested and citable research software, and my research interests are Sequential Monte Carlo, Bayesian inference for stochastic dynamical systems and numerical SDEs/SPDEs.

## Research software

### [exponax-spde](https://github.com/GVourvachakis/exponax-spde): stochastic PDEs in JAX

[![PyPI](https://img.shields.io/pypi/v/exponax-spde)](https://pypi.org/project/exponax-spde/)
[![Docs](https://img.shields.io/badge/docs-gvourvachakis.github.io%2Fexponax--spde-blue)](https://gvourvachakis.github.io/exponax-spde/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24628654-blue)](https://doi.org/10.5281/zenodo.24628654)
[![OpenSSF Best Practices](https://img.shields.io/cii/level/17335?label=best%20practices)](https://www.bestpractices.dev/projects/17335)

Author and maintainer. Stochastic steppers, ensembles and diagnostics built on [Exponax](https://github.com/Ceyron/exponax).

- **Schemes.** Exponential time differencing (ETDRK1–4) with the exact Ornstein–Uhlenbeck stochastic convolution, Itô Euler–Maruyama and Milstein schemes for multiplicative noise, and experimental higher-order stochastic Taylor corrections.
- **Noise.** White and trace-class Q-Wiener forcing (coloured, Matérn, directional, correlated across fields) on periodic and Neumann/Dirichlet domains.
- **Equations.** 20 stepper classes: Allen–Cahn, Cahn–Hilliard–Cook, Swift–Hohenberg, Kuramoto–Sivashinsky, Burgers, 2-D Navier–Stokes and Kolmogorov flow, Gray–Scott, Brusselator, Fisher–KPP, real and complex Ginzburg–Landau, Newell–Whitehead–Segel and the Oregonator.
- **Statistics.** Keyed ensemble rollouts, structure factors and weak Richardson extrapolation, with experimental multilevel Monte Carlo, adaptive stepping and finite-lattice Wick renormalisation.
- **Validation.** Exact pathwise and invariant-measure references and a Swift–Hohenberg → Ginzburg–Landau amplitude limit, with 1,102 recorded checks in a public evidence table.

Six PyPI releases (v0.2.0–v0.6.1) with Sigstore-signed artifacts and Zenodo archiving. A JOSS submission is planned for 2027.

### [moljax](https://github.com/gogipav14/moljax): stiff PDEs, Newton–Krylov solvers and preconditioning in JAX

Software co-author and maintainer, with [Dr. Gorgi Pavlov](https://www.linkedin.com/in/gorgi-pavlov/). The library paper is [*Comput. Phys. Commun.* **326**, 110205 (2026)](https://doi.org/10.1016/j.cpc.2026.110205). My work since August 2026, upstream and on [my fork](https://github.com/GVourvachakis/moljax):

- **Operator diagnostics.** The `moljax.conditioning` subpackage: matrix-free field-of-values (numerical range) and pseudospectral diagnostics for preconditioned Jacobians through JAX `jvp`/`vjp`, non-normality rate estimates and a test of whether a preconditioner is adequate on the states a solver visits.
- **Preconditioning studies.** Conditioning and GMRES convergence for porous-medium, Porous–Fisher, Brusselator and Schnakenberg problems, including stiffness- and reaction-aware preconditioners evaluated under pre-registered protocols.
- **Adaptive time stepping.** Corrected controller error orders and step limiters, and robust embedded exponential Runge–Kutta pairs for adaptive exponential time differencing, with work-precision studies.

A manuscript on this work is in preparation.

### [TimeCausalVQVAE](https://github.com/GVourvachakis/TimeCausalVQVAE): causal generative models for financial time series

Extends Time-Causal VAE baselines with causal VQ/RVQ tokenizers, autoregressive token priors and path-risk diagnostics for market generation. [Python package](https://pypi.org/project/time-causal-vae/).

### Swin-CViTONet: probabilistic neural operators for parametric PDEs (ongoing)

A continuous vision transformer with hierarchical Swin encoding and parameter conditioning, extended to probabilistic forecasts through multi-token mixture-density heads and conformal calibration.

## Background

MSc in Materials Science & Engineering (Computational Materials Science), University of Crete, 2026, with research at IACM and IESL, FORTH. Formulated axisymmetric, nonlinear Anisimov–Kapeliovich–Perel’man (AKP) two-temperature PDEs with temperature-dependent thermophysical/optical properties and ballistic transport, building IMEX-RK solvers and machine-learning surrogates for laser damage-threshold estimation. [Thesis](https://doi.org/10.5281/zenodo.21397082) · [Source](https://github.com/GVourvachakis/surrogate-damage-threshold-thesis)

## Tools

<p>
  <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/python/python-original.svg" alt="Python" title="Python" height="36" />&nbsp;&nbsp;
  <img src="https://raw.githubusercontent.com/jax-ml/jax/main/images/jax_logo_250px.png" alt="JAX" title="JAX" height="36" />&nbsp;&nbsp;
  <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/pytorch/pytorch-original.svg" alt="PyTorch" title="PyTorch" height="36" />&nbsp;&nbsp;
  <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/numpy/numpy-original.svg" alt="NumPy" title="NumPy" height="36" />&nbsp;&nbsp;
  <img src="https://raw.githubusercontent.com/scipy/scipy/main/doc/source/_static/logo.svg" alt="SciPy" title="SciPy" height="36" />
</p>

I'm particularly interested in sequential Monte Carlo methods for SPDE-driven state-space models, parameter inference for stochastic dynamics, score-based generative modelling and deep learning approaches in Finance (among others...).

## 🔮 About the Avatar
<details open>
<summary><b>🎨 Interpretation</b></summary>
<br>

A cubist representation of Microsoft Clippy observing a hierarchical U-Net encoder-decoder model compressing state spaces. Generated with [Nano Banana 2.1](https://gemini.google/overview/image-generation/).

- **Architecture Topology:** The upper quadrant traces hierarchical compression, a central trapezoidal bottleneck, and symmetric skip connections.
- **Stochastic Integration:** The lower quadrant simulates continuous time-series forecasting via rough SDE trajectories and path-wise confidence bands exhibiting gradual variance reduction (CIR-type volatility decay).
- **Spatial Mesh & Palette:** Rendered in the Seaborn `mako` color space over a subtle Voronoi and finite element discretization mesh.
</details>
