# Paper figures

Each figure has one script here; it only reads saved results under `runs/` and writes
`figures/<name>.pdf`, `.png`, and a small `.csv` with every number drawn, so values can be checked
without opening the plot. The header comment of each script lists its input files, what is drawn, and where
the numbers come from (and which commit / worklog entry produced them). Shared look (fonts, colours, column
widths) and the file loaders are in `style.py`.

Regenerate all: `scripts/figures/make_all.sh`  (or `python <script>` from this directory).

| script | output | content | status (11/29 00:30) |
|---|---|---|---|
| fig01_sbc_tarp.py | fig01_sbc_tarp | SBC rank histograms (7 params), TARP, HPD coverage on 200 held-out nwLH sims, no Planck | P+B; B and P are added automatically when their runs finish |
| fig03_sigma_mnu.py | fig03_sigma_mnu | sigma(Mnu) per true Mnu, setup B: NLE (box plots), 3 Gaussian-likelihood variants, Fisher (combined estimator only, 12/07) | complete |
| fig04_coverage.py | fig04_coverage | 68% / 95% coverage per true Mnu (Table 4 as a figure), NLE and Gaussian variants | complete |
| fig05_cov_mnu.py | fig05_cov_mnu | covariance of t vs Mnu: variance along the Mnu direction, Mahalanobis distance | complete |
| fig07_nle_vs_gauss.py [variant] | fig07_nle_vs_gauss_{interp,fid} | per-realization sigma and mean, NLE vs Gaussian | complete |
| fig08_compressors.py | fig08_compressors | P+B: MLP vs MOPED (+ 500/1000 nwLH, VMIM, IMNN as their runs finish) | MLP, MOPED complete; others partial |
| figA1_fisher_noise.py | figA1_fisher_noise | Fisher sigma(Mnu) with the combined (noise-robust) estimator only (12/07) | complete |
| figB1_samplers.py | figB1_samplers | long-chain sampler comparison (Metropolis / stretch / DE): Mnu quantiles, lower tail | complete (quantiles only; samples were not saved) |

Colours: fixed categorical order from the validated default palette of the dataviz guide (blue, orange, aqua, yellow,
...); every series also has its own marker or line style. Widths: one column 3.31 in, two columns 6.97 in (change
`COL`, `TWO` in style.py for the journal).

## Caption drafts and caveats

Captions are drafts for the paper (English); 注意点 are notes for us (Japanese).

**fig01_sbc_tarp** — Calibration of the NLE posterior on 200 held-out latin-hypercube (nwLH) simulations, without the
Planck prior and with all seven parameters free. Top: SBC rank histograms of the true value among the posterior draws
(10 bins); the grey band is the 95% range expected for uniform ranks. Bottom left: TARP expected coverage against
credibility level for the joint posterior. Bottom middle and right: coverage of the highest-posterior-density regions,
joint (7D) and for $M_\nu$ alone. Posteriors from emcee with mixed differential-evolution and stretch moves, each chain
run until $N/\tau \ge 50$.
- 注意点:nwLH の範囲全体(Mν は 0.01〜1 eV)での試験で、本番の設定 B(Planck あり、Mν ≤ 0.4 eV)とは範囲が違う。Mν の順位は最上位の区間が多い(真の Mν が 0.75 eV を超えると、事後分布が低い側に寄る)。Planck なしでは、Mν の事後分布の幅は事前分布とほぼ同じ。本番(stretch)とはサンプラーが違う(stretch だと取り残されたウォーカーが出たため。worklog 11/28 04:30)。

**fig03_sigma_mnu** — Posterior width $\sigma(M_\nu)$ for the 100 test realizations of each fiducial-like set (true
$M_\nu$ = 0, 0.1, 0.2, 0.4 eV), with the setup-B prior (Planck 2018 including its $M_\nu$ information), for P, B and
P+B. Box plots: NLE (box 25–75%, whiskers 5–95%). Points with bars: Gaussian likelihood on the same compressed
summaries with a fixed covariance from the 2LPT fiducial simulations, a fixed covariance from the ZA fiducial set, and
a covariance interpolated in $M_\nu$ (median and 16–84%). Horizontal lines: Fisher forecasts with the same prior,
standard estimator (500 derivative simulations) and the noise-robust combined estimator.
- 注意点:Fisher は基準点(Mν = 0)での値で、Mν ≥ 0 の境界を考えないガウス近似。Fisher は 6 つの宇宙論パラメータ(ハローの nuisance は固定)。

**fig04_coverage** — Empirical coverage of the 68% and 95% equal-tailed $M_\nu$ intervals over 100 test realizations
per true $M_\nu$, setup B, for NLE and the three Gaussian-likelihood variants. The grey band is the nominal level
$\pm 1$ binomial standard deviation for 100 realizations.
- 注意点:設定 B では、Mν の事前分布の中心を各セットの真値に置いている(Fisher と同じ約束)。そのため被覆率は、構造的に名目の値より高めに出る。キャプションに必ず書くこと。0 eV は境界上にあるので、被覆率の試験から外した。

**fig05_cov_mnu** — Dependence of the covariance of the compressed summaries on $M_\nu$. Left: variance along the
direction that carries the $M_\nu$ information, $C^{-1}\partial\mu/\partial M_\nu$, divided by its value for the
fiducial covariance used in the fixed-covariance Gaussian likelihood. Right: mean Mahalanobis distance of the
summaries with the fiducial covariance (7 if the covariance were correct). Realizations 300–499 of each set (not used
in training); bars show the approximate sampling error.
- 注意点:0 eV での比(B で 1.15)には、初期条件の違い(2LPT と ZA)と、200 本から求めたことによる約 10% のばらつきも入っている。

**fig07_nle_vs_gauss_{interp,fid}** — Realization-by-realization comparison of the NLE posterior with the Gaussian
likelihood ($M_\nu$-interpolated covariance, or fixed fiducial covariance): posterior standard deviation (top) and
mean (bottom) of $M_\nu$, setup B. Both use the same compressed summaries and the same sampler seeds; colour gives
the true $M_\nu$.
- 注意点:csv の最後の行に、パネルごとの σ の比の中央値と、平均の差の二乗平均がある(P+B、補間版:1.009、0.008 eV)。

**fig08_compressors** — P+B, setup B: $\sigma(M_\nu)$ (median and 16–84%) and 68% coverage for NLE with different
compressors (MLP regression, MOPED; VMIM and IMNN when available) and with the MLP pipeline retrained on fewer
latin-hypercube simulations (1000, 500).
- 注意点:系列は計算が終わり次第、自動で加わる(作り直しは make_all.sh)。500 本と 1000 本は Mν > 0 の 3 セットだけ。11/29 時点では MLP と MOPED が完了、500 本は 0.1 eV のみ。

**figA1_fisher_noise** — Marginalised Fisher $\sigma(M_\nu)$ for P, B and P+B with different estimators: standard with
all 500 derivative simulations, standard with half of them, the compressed estimator, and their geometric mean
(combined), for 20 random half-splits (median and 16–84%). Rows: eight parameters with the halo nuisance parameters
marginalised, and six cosmological parameters. Columns: no prior and the setup-B Planck prior.
- 注意点:縦軸は対数。事前分布なしの 8 パラメータでは、圧縮型の推定が 1 eV を超えるほど大きく、ばらつきも大きい。

**figB1_samplers** — Long-chain comparison of samplers for two test realizations (P+B, setup B, true $M_\nu$ = 0.1 eV):
Metropolis (Gaussian proposal tuned to ~27% acceptance), emcee stretch and emcee differential-evolution moves, all with
$N/\tau > 500$. Left: marginal $M_\nu$ posterior. Right: the lower tail near the $M_\nu = 0$ edge; bars mark the 2.5%
point with its Monte Carlo error from 10 consecutive blocks of the chain. DE gives a 3–4% smaller posterior width; the
difference sits mainly in the upper tail (97.5% point), while its 2.5% point agrees with Metropolis within the errors.
- 注意点:最初の長い鎖では「DE は下側の裾を取りこぼす」と見えたが、サンプルを保存して回し直すと、差は主に上側の裾だった(下側の 2.5% 点は DE とメトロポリスが誤差の範囲で一致)。メトロポリスの 2.5% 点は 1 回目(0.0098)と 2 回目(0.0112)で、ブロック法の誤差(0.0004)より大きく違うので、ブロック法の誤差は過小かもしれない。

### Corner plots (fig_corner.py)

Full 6-parameter posteriors (Ωm, Ωb, h, ns, σ8, Mν; w = −1) of one test realization (300, z axis) from the NLE and from
the Gaussian likelihood on the same compressed summaries, with constant (fiducial 2LPT) covariance and with the
Mν-interpolated covariance; 68% and 95% contours; grey lines = truth.
Main: `corner_pkbk_Mnu_ppp_Bshift_r300` — P+B, true Mν = 0.4 eV, Planck 6-parameter prior (incl. Mν) with its mean
shifted from the truth by a draw from the Planck covariance (same draw for all three likelihoods; "+").
Supporting: `corner_pkbk_Mnu_ppp_B4_r300` — Planck prior only on Ωm, Ωb, h, ns (centred on the truth); σ8 and Mν flat
in the training box (Mν ∈ [0, 1] eV). B-only versions: `corner_bk_*`. All cases (0.1 / 0.4 eV, realizations 300–302,
also the reference priors B centred, A, none) in figures/corner/ (not in git; regenerate). Table: corner_summary.csv
(posterior mean / std per likelihood, width ratio Gaussian/NLE, mean difference / σ_NLE).
Caveat: the interpolated covariance depends on Mν only (clamped to [0, 0.4] eV); with σ8 free (B4 / no prior) the
covariance dependence on the other parameters is not included.
