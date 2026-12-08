# 次の段の手順(自動では始めない)

自動キュー(`scripts/auto_queue.sh`、ログ `runs/auto_queue.log`)は、形の学習 第 2 弾と箱分割の下調べまでを行い、
結果を `docs/worklog.md` に追記して commit・push する。本番の NLE の学習し直しと比較のやり直しは、
**形の学習 第 2 弾で主判定(2LPT 3,000 個)と副判定(ZA 4 点)の両方に合格する構成が出て、かつ検出力の確認
(正規分布と現行 NLE が主判定で不合格)を満たした場合にだけ**、人の判断で始める。

## 判定結果の確認

- `runs/shape2/<stat>/summary.md`(表)、`runs/shape2/<stat>/result.json`(詳細)、`figures/shape2_<stat>.json`
- 合格した構成名は result.json の `passing`、検出力の確認は `power_ok`

## 合格した構成で本番の尤度を作る手順(案)

1. 形の模型を、試験と同じ構成のまま、学習データだけ本番用にして学習し直す(試験用の実現 400–499 は使わない)。
   段階 1(平均と共分散のパラメータ依存)と段階 2(形)を `scripts/pilot_shape2.py` から関数として切り出した
   `scripts/train_shape_nle.py` を作る(未作成)。尤度は p(t|θ) = p_shape(L(θ)⁻¹(t − μ(θ)) | Mν) / |L(θ)|。
2. MCMC 用の対数尤度を `scripts/resample_nle.py` に `--likelihood shape_nle --model runs/shape_nle/<stat>.pt`
   として追加する(未作成)。事前分布・サンプラー・延長の設定は従来どおり。
3. 比較のやり直し(P+B と B を優先、GPU で 2 本並行):
   - 事前分布全体での較正: `python scripts/sbc_tarp_nle.py <tag> --nwalk 32 --nstep 8000 --ntest 200 --ndraw 1000 --moves mix`(約 12 時間 / 統計量)
   - 固定真値の被覆率(試験は実現 400–499、z 方向 100 本): `python scripts/resample_nle.py <tag> --prior B --shift-prior --suffix _shift --moves stretch --sets Mnu_p Mnu_pp Mnu_ppp --ntest 100 --nwalk 32 --nstep 6000 --min-n-over-tau 50 --save-flat`(約 20 時間 / 統計量)
     ※ 試験用の実現を 400–499 にするため、`resample_nle.py` の `summaries()` の範囲を引数で変えられるようにする(未対応)
   - ガウス尤度(同じ平均・共分散、一定共分散、Mν 補間): `gauss_like_resample.py` を同じ試験用の実現で(数時間)
   - シミュレーションの形を入れた尤度(答え合わせ): `gauss_like_resample.py --cov interp --shape kde`(共分散と形は学習用の実現から作り直す)
4. 合格基準 C(事後分布の段階): 新しい尤度の幅と被覆率が、答え合わせの尤度と統計誤差の範囲で一致すること。

## 合格する構成が出なかった場合

- 結果を報告して止める。考えられる次の手: 学習データを増やす(箱分割の下調べの結果を参照。小箱 8 個で実効的に何倍に
  なるかと、測り直しの所要時間は `runs/subbox/summary.md`)、2LPT の fiducial 15,000 本を形の学習に加える
  (初期条件の違いの扱いを決める必要あり)、圧縮の次元や方法を変える。
