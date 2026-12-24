---
title: '`dsigma`: a user-friendly galaxy--galaxy lensing package'
tags:
  - Python
  - astronomy
  - cosmology
  - galaxies
  - gravitational lensing
  - dark matter
authors:
  - name: Johannes U. Lange
    orcid: 0000-0002-2450-1366
    surname: Lange
    affiliation: 1
    corresponding: true
  - name: Song Huang
    orcid: 0000-0003-1385-7591
    affiliation: 2
  - name: Alexie Leauthaud
    orcid: 0000-0002-3677-3617
    affiliation: 3
affiliations:
  - name: Department of Physics, American University, Washington, DC 20016, USA
    index: 1
  - name: Department of Astronomy, Tsinghua University, Beijing 100084, China
    index: 2
  - name: Department of Astronomy and Astrophysics, University of California, Santa Cruz, Santa Cruz, CA 95065, USA
    index: 3
date: 6 December 2026
bibliography: paper.bib
---

# Summary

Galaxy--galaxy lensing (GGL) describes the distortion of apparent galaxy images by the gravity of other foreground galaxies and is a primary probe of cosmology and galaxy formation. Over the past few years, datasets containing tens to hundreds of millions of galaxy images have been made available, allowing researchers to measure GGL with unprecedented precision. However, in practice, estimating the lensing amplitude is computationally challenging due to the large number of galaxies involved. Additionally, significant expertise in cosmology, geometry and gravitational lensing survey systematics is required to produce accurate measurements. `dsigma` alleviates this challenge, providing a user-friendly, efficient, and modular Python framework to measure galaxy--galaxy lensing around foreground galaxies with spectroscopic redshifts. With core functionality written in C and tight integration with `astropy`, `dsigma` allows researchers at any career stages to easily produce publication-ready galaxy--galaxy lensing measurements.

# Statement of need

Large spectroscopic galaxy surveys such as the Baryon Oscillation Spectroscopic Survey [BOSS, @Reid2016] and the Dark Energy Spectroscopic Instrument [DESI, @DESICollaboration2026] survey measure precise three-dimensional distances to million of galaxies. Gravitational lensing can be used to infer the distribution of mass around these foreground galaxies. In GGL, the mass around a set of foreground "lens" galaxies causes lensing distortions in the apparent shapes of background "source" galaxies. Mathematically, the average tangential shear, $\gamma_\mathrm{t} \ll 1$, of source shapes is related to the so-called excess surface density $\Delta\Sigma$ around lens galaxies via
\begin{equation}
\gamma_\mathrm{t} = \frac{\Delta\Sigma}{\Sigma_\mathrm{crit}},
\end{equation}
where $\Sigma_\mathrm{crit}$ is the critical surface density that depends on cosmological parameters as well as the redshifts of lenses and sources. In addition to spectroscopic galaxy surveys which provide "lenses", there are a number of publicly available "shape catalogs" that can be used as source galaxies, including from the Dark Energy Survey [DES, @Yamamoto2025], the Hyper Suprime-Cam [HSC, @Li2022] Subaru Strategic Program, the Kilo-Degree Survey [KiDS, @Wright2024], and the Dark Energy Camera All Data Everywhere [DECADE, @Anbajagane2025] project.

In principle, calculating the GGL amplitude $\Delta\Sigma$ primarily involves taking a simple weighted average of $e_\mathrm{t} \Sigma_\mathrm{crit}$, where $e_\mathrm{t}$ is the measured tangential ellipticity, over all suitable lens-source galaxy pairs. In practice, care needs to be taken to correctly calculate the relevant angular and cosmological quantities from the original catalogs. Additionally, one needs to take into account a variety of survey-specific correction factors to arrive at an unbiased estimate of the GGL amplitude. Finally, given that modern galaxy surveys can contain hundreds of millions of galaxies, even a simple average can quickly become computationally challenging. Thus, writing an accurate and efficient GGL pipeline from scratch is a significant effort and may prevent some researchers from making use of lensing data in their studies. `dsigma` solves this problem by providing an easy-to-use pipeline that can be interfaced with publicly available data sets to estimate $\Delta\Sigma$.

# State of the field

A number of packages exist for measuring gravitational lensing observables from existing shape catalogs, with `TreeCorr`^[<https://github.com/rmjarvis/treecorr>] [@Jarvis2004] being one of the most widely-used. However, there are a number of significant differences between `TreeCorr` (and similar packages) and `dsigma`. Most importantly, `TreeCorr` focuses on calculating angular correlation functions and is generally agnostic with respect to cosmology. As such, `TreeCorr` natively calculates $\gamma_\mathrm{t}$, typically as a function of the angle $\theta$, whereas `dsigma` is meant to compute $\Delta\Sigma$ as a function of the physical separation $r_\mathrm{p}$. Additionally, `TreeCorr` is a more general framework for calculating angular correlation functions. Unlike `dsigma`, `TreeCorr` does not directly compute relevant correction factors for the GGL amplitude out-of-the-box and, instead, leaves those to the user. Ultimately, while one could use `TreeCorr` to construct estimators for $\Delta\Sigma(r_\mathrm{p})$ with relevant correction factors, this would be a significant effort requiring deep expertise in weak lensing calculations, something `dsigma` is designed to alleviate.

Beyond codes calculating $\gamma_\mathrm{t}$, there are only a few open-source packages to explicitly compute $\Delta\Sigma(r_\mathrm{p})$, including `swot`^[<https://github.com/jcoupon/swot>] and `xshear`^[<https://github.com/esheldon/xshear>]. However, neither is actively developed nor designed to compute all relevant correction factors for leading weak lensing surveys. `CCLM`^[<https://github.com/LSSTDESC/CLMM>] [@Aguena2026] can also be used to compute $\Delta\Sigma(r_\mathrm{p})$ but is focused on cluster lensing, i.e., a small number of lenses, with the Legacy Survey of Space and Time (LSST). To our knowledge, `dsigma` is the only one-stop solution to compute $\Delta\Sigma(r_\mathrm{p})$ with several publicly available state-of-the-art lensing catalogs.

# Software design

The following core design principles drive the development of `dsigma`:

- **Ease of use**: The user-facing API is written in pure Python and makes extensive use of `astropy` [@AstropyCollaboration2013; @AstropyCollaboration2018; @AstropyCollaboration2022]. For example, galaxy catalogs and cosmologies are passed via `astropy` tables and cosmologies, respectively. Additionally, `dsigma` makes use of `astropy` units which helps newcomers avoid common pitfalls such as the use of "little h" [@Croton2013]. `dsigma` also comes with scripts that process publicly available lensing catalogs into a common format understood by `dsigma`. Ultimately, the goal is to allow users to create GGL amplitudes quickly without having to know all the details of the shape catalogs first.
- **Modularity**: `dsigma` can be used with several weak lensing catalogs, including DES, HSC, KiDS, and DECADE. While the estimator for the uncorrected lensing amplitude is universal, different lensing surveys use distinct correction factors to account for, e.g., shear or selection biases. As much as possible, `dsigma` unifies these correction factors through analogous estimators and makes them accessible through a modular API. This reduces code maintenance and also allows users to use `dsigma` with lensing catalogs it was not originally tested with.
- **Speed**: For modern galaxy surveys, the number of suitable lens-source pairs for GGL can reach trillions. To make this computation fast, the core computational loop of `dsigma` is written in C via `cython` [@Behnel2011] and can make use of multiprocessing. Additionally, expensive calculations such as trigonometric functions and cosmological distances are calculated for each lens and source galaxy instead of each lens-source pair since the latter often largely outnumber the former. Due to these optimizations, GGL amplitudes with state-of-the-art stage-III lensing surveys can be calculated in a matter of minutes, including random subtractions [@Singh2017].

# Research impact statement

Originally designed to support the core developers' research [@Lange2023; @Kwiecien2025; @Lange2026], `dsigma` has now been used by multiple other research groups [@Seppi2024; @Paviot2024; @Cheng2025; @Mpetha2025; @Siegel2026; @To2026; @Ahad2026; @Treiber2026]. Additionally, it is the default GGL pipeline used in the DESI collaboration [@Lange2024; @Rauhut2025; @Porredon2026; @Heydenreich2026]. Finally, the `dsigma` code has also been forked around one dozen times, often with additional modifications. Ultimately, we expect `dsigma` to continue being used by multiple research groups, including in combination with new data from the Euclid satellite, the Nancy Grace Roman Space Telescope, and the Vera C. Rubin Observatory.

# AI usage disclosure

Claude Sonnet 4.6 and 5.5 were used to search for potential bugs in the code, line edit and copyedit the documentation to improve flow and clarity, discuss code design choices, and help set up the automated PyPI releases via GitHub Actions. No significant part of the code itself was written by AI. However, as a result of bug searching and design discussions, minor AI suggestions, typically one or two lines of code, were included in the code. The authors carefully vetted all these contributions. No AI was involved in drafting this manuscript except for reviewing this AI disclosure statement and suggesting edits to its wording.

# Acknowledgments

We thank Rachel Mandelbaum and Jean Coupon for helping with some of the early design choices. Additionally, we thank Chris Blake for comparing the results of `dsigma` against his own independent pipeline. Finally, we are grateful to the DES, KiDS, HSC, and DECADE collaborations for making their data publicly available and providing excellent documentation. `dsigma` makes use of the `numpy` [@Harris2020], `scipy` [@Virtanen2020], and `scikit-learn` [@Pedregosa2011] packages.

# References
