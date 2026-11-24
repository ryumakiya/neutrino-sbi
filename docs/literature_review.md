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
