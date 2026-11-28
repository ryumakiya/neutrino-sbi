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
| fig03_sigma_mnu.py | fig03_sigma_mnu | sigma(Mnu) per true Mnu, setup B: NLE (box plots), 3 Gaussian-likelihood variants, Fisher (standard / combined) | complete |
| fig04_coverage.py | fig04_coverage | 68% / 95% coverage per true Mnu (Table 4 as a figure), NLE and Gaussian variants | complete |
| fig05_cov_mnu.py | fig05_cov_mnu | covariance of t vs Mnu: variance along the Mnu direction, Mahalanobis distance | complete |
| fig07_nle_vs_gauss.py [variant] | fig07_nle_vs_gauss_{interp,fid} | per-realization sigma and mean, NLE vs Gaussian | complete |
| fig08_compressors.py | fig08_compressors | P+B: MLP vs MOPED (+ 500/1000 nwLH, VMIM, IMNN as their runs finish) | MLP, MOPED complete; others partial |
| figA1_fisher_noise.py | figA1_fisher_noise | Fisher sigma(Mnu) by estimator (standard 500 / 250, compressed, combined) | complete |
| figB1_samplers.py | figB1_samplers | long-chain sampler comparison (Metropolis / stretch / DE): Mnu quantiles, lower tail | complete (quantiles only; samples were not saved) |

Colours: fixed categorical order from the validated default palette of the dataviz guide (blue, orange, aqua, yellow,
...); every series also has its own marker or line style. Widths: one column 3.31 in, two columns 6.97 in (change
`COL`, `TWO` in style.py for the journal).
