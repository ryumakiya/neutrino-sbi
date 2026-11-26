# Re-check of key prior papers (2026-11-24)

What each paper says about the points that matter for this project. "Verified" means read in the
paper or docs. "Interpretation" is our own reasoning.

## Hahn et al. 2020, arXiv:1909.11107 (bispectrum I, halos)
- **B0 (verified):** pySpectrum; fourth-order interpolation with interlacing; Ngrid=360; Δk=3k_f;
  kmax=0.5; 1898 triangles. Shot noise (Eq. 3.4) is B_SN = (P0(k1)+P0(k2)+P0(k3))/n̄ + 1/n̄², and is
  subtracted. This is identical to our setup, and the public Bk_RS files match ours to 1e-6.
- **P0, P2 (verified):** the measurement method is not described anywhere (Sec. 1–5, Appendix A/B).
  The public Pk_RS files are reproduced by Pylians with CIC on a 1024³ grid, without shot-noise
  subtraction, to 1e-8. Whether these are the same P used in the paper is not confirmed.
- **Halos (verified):** FoF with b=0.2 on CDM+baryons, M>3.2e13, z=0. n̄=1.56e-4. Neutrinos are not
  included in halo masses. We confirmed this for the nwLH catalogs: the particle mass equals the
  CDM particle mass, and the minimum is 20 particles.
- **Initial conditions (verified):** 2LPT for massless neutrinos, Zel'dovich (ZA) for massive.
  The Mν derivative uses fiducial_ZA "since the Mν+... are generated from Zel'dovich ICs".
  No discussion of mixing ZA and 2LPT.
- **Simulation counts (verified):**
  - Covariance: 15000 fiducial (2LPT), with Hartlap.
  - Derivatives: 500 sims × 3 RSD directions = "1500". These are not independent simulations.
  - No paired-fixed simulations are used.
  - Convergence: σθ changes ≲1% for Ncov>12000, and ≲5% for Nderiv>1200.
- **Table 2 (kmax=0.5, b1 and Mmin marginalized):** σ(Mν) = 0.294 (P0+P2), 0.054 (B0),
  0.035 (P0+P2+B0) eV. The text quotes 0.2968 and 0.0572 instead; this is the paper's own
  inconsistency. Alternative Mν derivative stencils change σ(Mν) by up to 2.3× (Appendix B).

## Hahn & Villaescusa-Navarro 2021, arXiv:2012.02200 (bispectrum II, galaxies)
- HOD galaxies (Molino, 75000 mocks); same B0 settings; RSD along the z axis for covariance.
- At kmax=0.5: σ(Mν) = 0.334 (P0+P2), 0.073 (B0), 0.071 (P0+P2+B0) eV. These are for galaxies, so
  they are not our comparison point.
- Fisher forecasts can mis-estimate non-Gaussian posteriors (Sec. 5.2/6). Future work is
  "fully simulation-based".

## Quijote, arXiv:1909.05273 + docs
- **latin_hypercube_nwLH:**
  - Count: the paper (arXiv:1909.05273, v1 2019 / v2 2021) says 5000 for "LHνw"; the current docs and
    Min+2024 say 2000, and Globus (both collections) has only 0–1999. The reason for the difference
    is not known (not checked with the Quijote team).
  - 512³ CDM + 512³ neutrino particles; ZA initial conditions at z=127.
  - Ranges: Mν ∈ [0.01, 1] eV, w ∈ [−1.3, −0.7], and so on.
  - We verified the Cosmo_params.dat column order (Om, Ob, h, ns, s8, Mnu, w) from the value ranges.
- fiducial is 2LPT (15000); fiducial_ZA and Mnu_p/pp/ppp are ZA (500 each).

## SBI practice and related work
- **LtU-ILI (arXiv:2402.05137):**
  - Recommends deep ensembles; checks calibration with rank/PIT, TARP and C2ST.
  - Its Quijote example (2000 LH sims, Ωm/σ8/h, P_ℓ) uses NLE with 6 thin MAFs and VI sampling.
- **Hermans et al. 2022 (arXiv:2110.06581):**
  - All methods can be over-confident, especially with ~1000 simulations.
  - Use an expected-coverage test with HPD regions, together with an information measure.
  - Ensembles help but do not guarantee conservativeness.
  - Global coverage does not ensure local calibration.
- **Min et al. 2024 (arXiv:2404.09483, v3):**
  - Data (Sec. II): FoF halos from "LHνw simulations, a subset of 2000 simulations" (= our nwLH).
    z = 0.5 (not z = 0), RSD along the line of sight, halo number density fixed at 2×10⁻⁴.
    1710 usable cubes: 1500 for training, 210 for testing.
  - Result (Sec. IV, the paragraph after Fig. 7): "none of the five models perform well for
    predicting Ω_b, M_ν, and w, with the highest R² values only reaching 0.152, 0.037, and 0.196".
    The 0.037 is the best of five models (CNNs on the field, CNN+FC with statistics, and RF on
    statistics). Which model gives it is not stated in the text.
  - Same paragraph: "these parameters do not visibly imprint unique features in LSS in our
    simulation mocks and also degenerate with other parameters". The abstract also lists n_s as
    poorly predicted.
  - Our MLP compressor gives R² = 0.06 for Mν from P0, P2 (z = 0), which is consistent with this.
- **Thiele et al. 2023 (arXiv:2307.07555):**
  - Mν SBI on BOSS using its own simulations.
  - Uses MOPED compression, then NRE.
  - Splits training and validation *by cosmology* to avoid hidden over-fitting.
- **Wilson & Bean 2024, "Fisher's Mirage" (arXiv:2406.06067, v1):**
  - Abstract: noisy derivatives bias Fisher forecasts so that marginalized constraints are
    "significantly tighter than the noise-free limit". Mν is "more prone to noise" because
    higher-order forward-difference schemes are used. For Mν the predicted constraints "can be
    akin to those purely from a random instance of statistical noise even using (1Gpc/h)^3
    simulations with N_sims=500 realizations".
  - Sec. IV.1 (last paragraph): for the real-space halo P(k) (Quijote, N_sims=500, kmax=0.5 per
    Sec. III.2), marginalized σ(Mν) = {0.25, 0.62, 0.95} eV for derivative schemes {D3, D2a, D1a}.
    D3 is the Hahn-type 4-point stencil. For the particle P(k) the values are {0.82, 0.77, 0.76}.
    The spread comes from the derivative scheme at fixed N_sims, not from the number of simulations.
  - Sec. II: the effect is present for "both two and three-point observables ... power spectrum
    and bispectrum".
- **Coulton & Wandelt 2023 (arXiv:2305.08994):** the standard Fisher estimator overestimates
  information because of derivative noise; a compressed estimator is biased the other way, and
  combining the two is approximately unbiased. (Taken from a summary; not yet read verbatim.)

## Consequences for our design (interpretation)
1. **Test data:** training is on ZA simulations, so test and "observed" data should be ZA too
   (fiducial_ZA, Mnu_p/pp/ppp), not the 2LPT fiducial. Measure the ZA-vs-2LPT shift as a
   systematic.
2. **Prior boundary:** Mν = 0 (fiducial, fiducial_ZA) is outside the nwLH prior [0.01, 1]. Test
   calibration at Mnu_p (0.1 eV) and the other points inside the prior. Near the boundary,
   report upper limits and coverage in Mν bins.
3. **Compression:** a regression MLP is a poor compressor for Mν (it learns the posterior mean,
   which collapses to the prior mean). Compare against score/MOPED compression, built from the
   public fiducial covariance and the Mν derivatives, and against PCA. Use disjoint simulation
   splits for compressor and NLE.
4. **Comparison with Fisher:**
   - Hahn's Fisher has 6 cosmological parameters plus b1 and Mmin. It has no w, and it is local
     at Mν = 0.
   - Our SBI has 7 parameters including w, wide priors, and the boundary.
   - A fair comparison needs the same parameter set, kmax and initial-condition type, at a point
     inside the prior, plus a Fisher convergence and derivative-noise check.
5. **Validation:**
   - Use a 5-member ensemble.
   - Check SBC/TARP and expected coverage with HPD regions.
   - Check coverage in Mν bins.
   - Evaluate many test simulations.

## Discussion notes for the paper (2026-11-25)
Points raised with ryu to revisit when writing. Numbers are from abstracts unless noted.

### Hahn+2020 Planck prior (verified, Sec. 4.2 caveats paragraph)
- The prior is on {Ωm, Ωb, h, ns, σ8}, "adding the prior matrix to the Fisher matrix".
- The paper does not state which Planck release or chains were used, how the prior matrix was
  built, or whether Planck's Mν information enters.
- B0 alone is said to break the Mν–σ8 degeneracy because "the triangle shape dependent imprint of
  Mν on the bispectrum cannot be replicated by varying σ8" (Sec. 4.1, Figs. 4–5).

### Wilson & Bean 2024 on Hahn (verified, arXiv:2406.06067)
- Hahn is not named; cited by number only. The bibliography is truncated in the HTML, so the
  identification is by content.
- Sec. IV.6.1: "the 'degeneracy breaking' discussed in [70], where the D3 differentiation scheme
  is used for Mν in a Fisher forecast of the halo bispectrum monopole from the Quijote
  simulations". They "suspect" it is noise-dominated. [70] is almost certainly Hahn+2020.
- Sec. IV.5.2 rebuts [66]'s (Molino, i.e. Hahn & Villaescusa-Navarro 2021) convergence argument:
  <10% variation in σθ is what noise alone gives (~10.6%).
- D3 (Eq. 31) = [O(4Δ) − 12 O(2Δ) + 32 O(Δ) − 21 O0]/(12Δ). This is identical to Hahn's stencil
  for Δ = 0.1 eV.
- They did not compute the halo bispectrum. Their halo result is the real-space halo P:
  σ(Mν) = 0.25–0.95 eV depending on the derivative scheme. The galaxy B0 constraints are
  indistinguishable from pure noise. Their remedy is more simulations (~7×10⁴ for 10% noise with D3).

### Our local tests (runs/local_mnu_signal.json, runs/local_mnu_snr.json)
- **Linear score estimator at the fiducial point** (public sets; derivatives from sims 0–249,
  evaluated on 250–499). With Mν alone it responds weakly and non-linearly. With the LCDM
  parameters marginalized the response vanishes, while the scatter still matches the Fisher σ
  (≈0.04 eV). This is the symptom of a noise-built Fisher direction.
- **Noise-debiased paired S/N per (1 Gpc/h)³ box for B0, Mν = 0.1 vs 0 eV:** 1.45, against
  3.06 from the D3 Fisher. Values are 2.06 at 0.2 eV and 5.05 at 0.4 eV, so the response is weak
  near 0.
- **P has a non-monotonic S/N** (6.2 at 0.1 eV > 5.4 at 0.2 eV). Not yet understood: possibly
  shot noise in the public P (not subtracted) or the Mnu_p set.
- **Pending:** split-half cross Fisher (scripts/fisher_split_noise.py) for a noise-debiased
  baseline.

### Real-data context (abstracts only)
- DESI Collaboration (Forero-Sánchez, Novell-Masot, Gil-Marín, Verde et al., arXiv:2606.23936):
  DR1 LRG bispectrum full-shape + DR2 BAO.
  - DESI-only P gives Σmν consistent with 0; adding B gives 0.26 ± 0.18 eV (95% < 0.59 eV).
  - σ8 error reduced by 24% with B.
- Chudaykin, Ivanov & Philcox (arXiv:2511.20757), EFT reanalysis of DESI DR1 P+B:
  - CMB-independent Mν < 0.32 eV, "with the 30% improvement due to the bispectrum".
  - With the CMB in ΛCDM+Mν: < 0.059 eV, a 14% improvement from B.
- Novell-Masot et al. (arXiv:2503.09714): DESI DR1 P+B full shape, about 9–11% improvements on
  ShapeFit parameters; no Mν.
- **Takeaway (interpretation):** in real analyses B improves Σmν by ~20–30%, not the >5× implied
  by Hahn's Fisher. Higher-order bias, EFT nuisances and kmax cuts remove much of the information,
  and the forecast itself may be noise-tightened.

### Degeneracy breaking: qualitative view (interpretation)
- **b1–σ8:** well established. At tree level P ∝ b1²σ8², while B ∝ b1³σ8⁴ plus b2 terms with
  shape-dependent weights. The DESI σ8 gain confirms this in data.
- **Mν–σ8:** plausible in principle (scale-dependent suppression changes the shape dependence),
  but the effect is small. Our marginalized local test shows little usable response.
  "B helps" is likely correct; "B alone gives σ(Mν) ≈ 0.05 eV" likely overstated.
- **Positioning for our paper:** a correctly calibrated SBI constraint looser than Hahn's Fisher
  is not a failure. Compare against a noise-debiased Fisher baseline with the same parameter set.
  Do not frame the paper as a critique of a 2020 forecast paper; ryu prefers not to emphasize that.

## Newer Quijote suites relevant to Mν (checked 2026-11-25; docs news page, latest entry July 2024)
- **Quijote-MG (released Jan 2024, mg.html):** 4048 sims, MG-Gadget Hu–Sawicki f(R), 512³ CDM + 512³ ν,
  ZA ICs at z=127.
  - ML set: 2048 Sobol-sequence sims varying Ωm, Ωb, h, ns, σ8, **Mν ∈ [0.01, 1] eV** and
    f_R0 ∈ [−3e-4, 0]. w is fixed at −1.
  - Fisher set: 4 × 500 sims in f_R0.
  - Products: FoF and Rockstar halos, P(k), bispectrum.
  - Access "contact the authors". The Globus collection "Quijote-MG" (61b9e483-…) returns
    PermissionDenied for us.
  - The types table lists a probably identical "SB7" (2048 sims, Mν [0.01, 1], f_R0, ZA).
  - Potentially doubles the number of Mν-varying sims if combined with nwLH. NLE does not
    require prior-distributed θ: nwLH has f_R0 = 0, and MG has w = −1.
- **Sancho (Nov 2023):** 240k redshift-space HOD galaxy mocks, including the Mnu_p/pp/ppp
  cosmologies, with P_ℓ and B0. These are galaxies, not halos.
- **BSQ (Jan 2024):** 32768 sims (2LPT), varying Ωm, Ωb, h, ns, σ8 only, with **Mν = 0**.
  Halos plus real- and redshift-space P(k)/B(k). Could teach the ΛCDM dependence densely, but it
  has no Mν and uses different ICs.
- **HADES:** ~1000 older sims with varied Mν, on tape, available on request.
- Not found: any Mν latin hypercube beyond 2000 sims (nwLH), a high-resolution nwLH, or a post-2024
  neutrino release.

### Split-half derivative-noise check of the Hahn Fisher (runs/fisher_split_noise.json, 2026-11-25)
Setup: public Quijote files; 8 parameters (Om, Ob2, h, ns, s8, Mnu, Mmin, b1); covariance from 15000
fiducial (z axis, Hartlap); derivatives from 500 sims × 3 RSD axes, or from the halves 0–249 / 250–499.

| σ(Mν) marginalized [eV] | std (500) | half a (250) | half b (250) | cross a×b (noise-debiased) | Hahn Table 2 |
|---|---|---|---|---|---|
| P0+P2     | 0.299  | 0.210 | 0.216 | not positive definite | 0.294 |
| B0        | 0.0567 | 0.041 | 0.040 | **0.62**              | 0.054 (abstract 0.0572) |
| P0+P2+B0  | 0.0557 | 0.040 | 0.039 | **0.89**              | 0.035 |

Findings:
- **Reproduction:** our standard Fisher reproduces Hahn for P0+P2 (0.299 vs 0.294) and B0
  (0.0567 vs 0.0572 in the abstract).
- **Joint P0+P2+B0 does not reproduce:** 0.056 vs 0.035. Possible causes: Hahn's P binning or
  cross-covariance. Not resolved.
- **Classic noise-tightening:** halving the derivative sims *tightens* σ (0.057 → 0.041).
- **Cross Fisher:** noise in the two derivative estimates is independent, so the noise term
  averages out. Marginalized σ(Mν) from B0 is then ~0.6 eV, about 11× the standard value; the
  unmarginalized value barely changes (0.033 → 0.040). So the *marginalized* B0 constraint
  (degeneracy breaking) is what is noise-built. This matches our score-estimator test, where the
  marginalized estimator showed no response.
- **Caveat:** the cross estimate is itself noisy, and inverting it is biased. Repeat with many
  random half-splits or a jackknife before quoting a number.

## Who else noticed derivative noise / disagreement with Hahn's B0 forecast (checked 2026-11-25)
- **Coulton et al. 2023, "Quijote-PNG: The information content of the halo power spectrum and
  bispectrum" (arXiv:2206.15450, ApJ).** Read verbatim.
  - Sec. VI: "our derivatives are not converged, leading to biased forecasts when using the
    standard way to compute the Fisher matrix".
  - App. A: Fisher information is biased high, so constraints are biased low, and the bias
    decreases monotonically with the number of simulations.
  - Remedies: Gaussian-process smoothing of the derivatives, and a compressed Fisher (conservative)
    used as a bound.
  - Sec. VIII: without mitigation, constraints "would be biased too small by a factor of >2".
  - **Appendix C re-examines Hahn+2020:** "with the number of simulations used in Hahn et al. [90]
    the bispectrum derivatives are not converged". With GP-smoothed derivatives, and not fitting
    b1 and Ωb, "the halo-bispectrum constraints are dramatically degraded ... the halo bispectrum
    has slightly more constraining power than the power spectrum on the sum of the masses of the
    neutrinos (with constraints 1.3x smaller compared to 5x smaller found in Hahn et al.)".
    Fig. 12: "the bispectrum measurements alone have minimal constraining power on neutrino mass".
  - → Our split-half result is consistent with this and is **not new**. Cite Coulton+2023 App. C as
    the first statement.
- **Coulton & Wandelt 2023 (arXiv:2305.08994).** Read verbatim.
  - The bias of the standard Fisher scales as (d/N)ζ (data dimension d, derivative sims N).
  - Compressed Fisher is biased low by about the same amount.
  - The geometric-mean combination is approximately unbiased.
  - Practical recipe: 50/50 split, shuffle and average.
  - No Mν, no Hahn.
- **Wilson & Bean 2024 (arXiv:2406.06067):** see above. Suspects that the "degeneracy breaking" in
  [70] (= Hahn+2020) is noise-dominated.
- **Analytic or EFT forecasts** do not comment on Hahn's number, but find modest B gains for Mν:
  - Chudaykin & Ivanov 2019 (arXiv:1907.06666): Euclid, MCMC with redshift-space 1-loop P plus
    tree-level B and theoretical error. σ(Mν) = 38 meV (P with AP) → 28 meV (+B), about −26%.
    Fisher calculus is criticized in general.
  - Kamalinejad & Slepian 2025 (arXiv:2508.06759): real-space 1-loop P plus tree-level B fitted to
    Quijote; B reduces σ(Mν) by ~20% (B kmax 0.08 baseline). Hahn is cited only in a list.
  - Kamalinejad & Slepian 2020/2025 (arXiv:2011.00899): neutrino kernels in B shift the biases by
    about 1σ for DESI Y5; σ8 is fixed because b1 and σ8 are degenerate in B.
  - Real data (DESI DR1 P+B): ~20–30% improvement (see above).
- **Takeaway for positioning:** the derivative-noise problem of Hahn's B0 Mν forecast is already
  known (Coulton+2023 App. C, Wilson & Bean 2024). Analytic forecasts and data give a ~20–30% B
  gain. Our contribution should be the calibrated SBI constraint and its comparison with a
  noise-robust Fisher (e.g. Coulton–Wandelt combined estimator), not the critique itself.

## Naonori S. Sugiyama — bispectrum papers (abstract-level survey, 2026-11-25)
Source: arXiv author search "Sugiyama, N S" plus abstract pages. Full texts not read.
- **1803.02132** (MNRAS 2019, Sugiyama, Saito, Beutler, Seo): TripoSH decomposition of the
  redshift-space bispectrum into multipoles B_L (zero total angular momentum).
  - FFT estimator plus a window-correction expression.
  - L>0 is induced only by RSD/AP.
  - **BOSS DR12: 14σ detection of the anisotropic bispectrum (L=2).**
- **1908.06234** (MNRAS 2020): perturbation-theory covariance of P and B monopole/quadrupole in
  redshift space, including non-Gaussian 5- and 6-point terms (first time), tested on Patchy.
  Discrepancies are notable in the P–B cross-covariance.
- **2010.06179** (MNRAS 2021): joint anisotropic 2PCF+3PCF (monopole+quadrupole) on large scales
  (>80 Mpc/h), with redshift-space BAO damping in B. Hubble-parameter constraints improve by
  30% / 20% (pre/post reconstruction).
- **2302.06808** (MNRAS 2023): BOSS DR12 anisotropic 3PCF constraints on DHOST modified gravity
  (35× and 20× better than isotropic). Data–Patchy mock discrepancies in the 3PCF.
  Code: HITOMI (github.com/naonori/hitomi).
- **2305.01142** (MNRAS 2023): LSS consistency-relation test with the 3PCF quadrupole,
  E_s = −0.92 (+3.13, −3.26).
- **2010.04567** (PRD 2021, Shirasaki, Sugiyama et al.): post-reconstruction bispectrum for f_NL.
  4000 N-body sims for the covariance, which approaches Gaussian for k<0.2.
- **2403.18262, 2602.20431, 2508.17331:** IR-resummed one-loop bispectrum models (pre/post
  reconstruction, unified Lagrangian PT), in real space for B.
- **2304.03643 (Triumvirate, JOSS 2023, Wang, Beutler, Sugiyama):** a public Python/C++ code for
  TripoSH bispectrum/3PCF multipoles.
- Statistical-anisotropy and BipoSH works (1704.02868, 1612.02645, 1907.10591); 2108.02382
  (second-order velocity kernels, DHOST).
- **No neutrino-mass, Quijote or SBI paper by him found.**

**Implications for us (interpretation):**
1. We use only the B **monopole**. Sugiyama's work shows the RSD-induced **quadrupole B_2** is
   measurable (14σ in BOSS) and carries RSD/AP information. This could help separate growth (fσ8)
   from b1 and σ8, which is relevant to the Mν–σ8 degeneracy. PolyBin3D (lmax=2) or Triumvirate
   can measure B_2 for nwLH and the near-fiducial sets on our GPU pipeline. The public Quijote
   Bk_RS files are monopole only.
2. His PT covariance (1908.06234) is a possible independent check of the B covariance, but our
   kmax=0.5 lies outside the validated PT regime (k≲0.2–0.3).
3. Window corrections are irrelevant for periodic boxes. Conventions (normalization, binning)
   differ between TripoSH estimators and pySpectrum, so compare carefully if mixing them.

## Bispectrum quadrupole: how much does it add? (full-text read 2026-11-25)
- **Sugiyama, Saito, Beutler & Seo 2019 (arXiv:1803.02132):**
  - TripoSH multipoles B_{l1l2L}. B000 is the usual monopole. B110 and B220 are the l=1,2
    Legendre coefficients of the LOS-averaged B. B202 is the main RSD quadrupole.
  - Relation to Scoccimarro's B_LM (pySpectrum's convention for the monopole) is an integral
    (Eq. 25), not an identity.
  - S/N (amplitude fits, BOSS DR12): B202 is a 14σ detection for kmax>0.15, B112 about 6σ,
    B404 <3.5σ.
  - P0+B000 recovers ~95% / 75% of the Gaussian amplitude S/N at kmax = 0.1 / 0.2 (P0 alone ~80% / 60%).
  - No parameter forecast, and no monopole-vs-quadrupole constraint comparison.
- **Sugiyama et al. 2020 (arXiv:1908.06234):**
  - PT covariance of P0, P2, B000, B202, …, accurate to ~10% vs Patchy at kmax=0.2.
  - Non-Gaussian terms dominate B: at kmax=0.2 the full-covariance S/N of B000 is ~50 vs ~200 Gaussian.
  - Strong P0–B000 and P2–B202 cross-correlation (~0.7).
  - Shot noise should be subtracted.
  - No Fisher forecast ("left for future work").
- **Gualdi & Verde 2020 (arXiv:2003.12075):** analytic tree-level model + Patchy-calibrated
  covariance, kmax = 0.09.
  - Adding B(20) to P(0,2)+B(00) improves b1, σ8 and f by 13 / 12 / 11%.
  - With B(20)+B(02): 28 / 27 / 26%.
  - Saturates at about 30% on average after B(04); B(22) adds nothing.
- **Gagrani & Samushia 2017 (arXiv:1610.03488):** the first three even multipoles carry all but
  ≲10% of the full-bispectrum information (k<0.2, analytic).
- **Yankelevich & Porciani 2019 (arXiv:1807.07076):** monopole-only loses ~30% (conclusions say
  ~50%) compared with full orientation dependence (Euclid, kmax=0.15).
- **Ivanov et al. 2023 (arXiv:2302.04414), BOSS DR12, EFT tree-level B up to kmax=0.08:**
  ℓ=2,4 detected at ≈5σ in 3 of 4 chunks. Higher multipoles improve 1D posteriors only by
  "5%−10%" (σ8 by ~1% on data).
- **Rizzo et al. 2022 (arXiv:2204.13628), Minerva halos:** B2 "greatly reduces the large
  degeneracy between b1 and f". B4 adds nothing. Tree level is valid only to kmax ≈ 0.06 for B0+B2.
- **None** of these uses Quijote or constrains Mν.

**Interpretation for us:**
- B2 adds roughly 10–30% on (b1, σ8, f) at low kmax, mainly by breaking the b1–f degeneracy;
  B4 adds little.
- Mν acts partly through growth/σ8, so B2 might help the Mν–σ8 degeneracy somewhat. But our
  bottleneck is the number of simulations near the fiducial point, not the statistic.
- B2 can be measured with PolyBin3D (lmax=2) in the existing GPU pipeline. Quijote does not
  publish B2, so derivative sets and the covariance would also need measuring.

### What is in Hahn's "Planck prior"? (our test, 2026-11-26)
- Hahn's text gives no b1 prior and no external data other than Planck (no cosmic shear, no BAO);
  the construction of the prior is not described.
- With our standard 8-parameter Fisher (which reproduces Hahn without a prior), we tried three priors:

| Prior | σ(Mν) P0+P2 | σ(Mν) B0 | σ(b1) P0+P2 |
|---|---|---|---|
| none | 0.299 | 0.057 | 0.045 |
| Planck 5×5, Mν marginalized (ours) | 0.219 | 0.056 | 0.010 |
| Planck 5×5 conditional on Mν | 0.196 | 0.055 | 0.010 |
| **Planck 6×6 incl. Planck's own Mν information** | **0.062** | **0.038** | 0.008 |
| Hahn Table 2 "+Planck" | 0.077 | 0.043 | 0.016 |

- **The Planck σ8 prior already breaks the b1–σ8 degeneracy of P:** σ(b1) goes 0.045 → 0.010, and
  Hahn's goes 0.048 → 0.016.
- **Hahn's numbers are reproduced only if the prior includes Planck's own Mν constraint.**
  Planck alone gives σ(Mν) = 0.077 eV in this chain, identical to Hahn's "P+Planck" 0.077. So
  Hahn's P+Planck is essentially Planck alone.
- **We exclude Planck's Mν information on purpose (5×5, Mν marginalized),** so that the halo
  statistics carry the Mν information, as needed for method comparisons.
