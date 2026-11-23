# 作業日誌

日付と時刻は日本時間(JST)。

## 2026-11-23

### やったこと
- **21:10 リポジトリ作成**
  - ryumakiya/neutrino-sbi を非公開で作成した。
  - 初期構成として README、src/neutrino_sbi/ の空モジュール5つ、environment.yml、.gitignore を置き、push した(24fdec0)。
- **21:12 環境確認**
  - GPU は NVIDIA GeForce RTX 2080 Ti、メモリ 11 GB、ドライバ 595.99。
  - conda 環境は base と cosmoflow。cosmoflow(py3.8, torch 2.4.1, CUDA可)では Pylians3 を import できる。base ではできない。
  - ディスク上の Quijote データは /mnt/d_drive/quijote_data(692 GB)。中身は fiducial 200 実現の ICs と z=0 スナップショット、density_momentum_fields_grid128。
  - ハローカタログ、nwLH、Mnu 系のデータは無かった。
- **21:17〜21:20 Globus 設定**
  - Globus Connect Personal の ryu-ubuntu(cd46a5fa-e737-11f1-9460-02ffe3faed53)が接続済みであることを確認した。共有されているのは /mnt/d_drive で、書き込み可。
  - globus-cli 3.44.0 を ~/.venvs/globus に入れた。ログインはユーザーが実施。
  - ハローは Quijote_simulations2(e0eae0aa-5bca-11ea-9683-0e56c063f437)にある。Quijote_simulations には Halos が無い。
  - 古いエンドポイント Ryu-Ubuntu(45096148-…)は、ユーザーの許可を得て削除した。
- **21:23 テスト転送**
  - Halos/FoF/fiducial/0/groups_004 を転送した。34 MB、成功。
  - readfof で読めることを確認した。ハロー数 406,660、最小質量 1.31e13 Msun/h。
- **21:25 実測サイズ**(z=0、粒子 ID なし)
  - fiducial は1本 34 MB、nwLH は1本 27 MB。
  - 各セットのフォルダ数:fiducial 15500、Mnu_*/fiducial_ZA 各 1000(どちらも paired-fixed を含む)、nwLH 2000。
- **21:28 本転送投入**
  - z=0(groups_004)を 19,000 本、合計約 630 GB。保存先は /mnt/d_drive/quijote_data/Halos/FoF/<set>/<i>/groups_004/。
  - タスクID:
    - 6353a590-e739-11f1-b939-02ffe3faed53 — nwLH 2000本、fiducial_ZA/Mnu_p/pp/ppp 各500本(standard)
    - 661cf5ec-e739-11f1-bdcf-02ffe3faed53 — fiducial 0–4999
    - 68ee6ed9-e739-11f1-ad60-0affc602d875 — fiducial 5000–9999
    - 6badae49-e739-11f1-bc06-02ffe3faed53 — fiducial 10000–14999
  - 速度は全体で約 12.5 MB/s(17〜20本/分)。完了見込みは 11/24 の昼前後。
  - 22:14 の時点で fiducial 513 本、nwLH 195 本が届いている。
  - 使ったスクリプトは scripts/make_globus_batch.sh と scripts/submit_transfer.sh(74a69ca)。
- **21:45〜 解析コードの土台**(4fc31f9)
  - conda 環境 neutrino-sbi を作成した。python 3.10、torch 2.5.1(CUDA可)、sbi 0.27、emcee。Pylians3 もこの環境に入れた。
  - src/neutrino_sbi/ の中身は、既存ライブラリを呼ぶ薄いラッパーだけにした。
    - io:readfof、RSL.pos_redshift_space
    - statistics:MAS_library と Pk_library.Pk で P0,P2。pySpectrum Bk_periodic で B0。
    - compression:score/MOPED 圧縮(Hartlap 補正付き)と、Hahn+2019 の4点 Mν 微分 (−21,32,−12,1)/(12·0.1)。
    - nle:sbi NLE(MAF)と、nwLH の範囲の prior。
    - validation:sbi の SBC/TARP、Mν≈0 付近の coverage、Fisher(0.057 eV)との比。
- **22:05 P0,P2 の動作確認**
  - 対象は fiducial 20本、z=0、M>3.2e13、RSD は z 軸。
  - nbar=1.56e-4 (h/Mpc)³ で、Hahn+2019 と一致した。
  - P0/P2 の値:
    - k=0.05:4.2e4 / 1.6e4
    - k=0.1:2.1e4 / 8.1e3
    - k=0.2:7.5e3 / 3.6e3
    - k=0.5:1.4e3 / 1.1e3
  - 1本あたり約2秒。スクリプトは scripts/check_pk_fiducial.py。
- **22:10 Globus 上の計算済み統計量を調べた**
  - ハロー P(k):Pk/halos_Mmin_3.2e13/<set>/Pk_<i>_z=0.txt、1本 44 KB。
  - ハロー B(k):Bk/old/Mmin_3.2e13/<set>/Bk_<i>_z=0.txt、1本 600 KB、合計 82 GB。おそらく Hahn+2019 のもの。
  - 対象セットは fiducial, fiducial_ZA, Mnu_p/pp/ppp と、各種の微分用セット。
  - nwLH のハロー P/B は無い。Bk/latin_hypercube_nwLH にあるのは物質場(Bk_m, Bk_c)。

### 判断とその理由
- **fiducial は 15000 本すべて取る。** 共分散の推定精度を確保するため(ユーザーの判断)。3つのタスクに分けて投入したので、速度が落ちたら最後の1本を止めて 10000 本で打ち切れる。
- **統計量のコードは自作しない。** Pylians3、pySpectrum、sbi といった検証済みのライブラリを使う(ユーザーの方針)。B0 は Hahn+2019 と定義をそろえるため pySpectrum を第一候補にした。
- **転送は z=0 の FoF だけにした。** 粒子 ID 付きの FoF_id は容量が桁違いに大きく、今回の解析には要らないため。
- **共分散と Fisher は計算済みデータで足りる見込み。** fiducial と Mnu 系は Globus 上の計算済み P/B で済む可能性が高い。一方、nwLH(NLE の学習用)は計算済みデータが無いので自分たちで測る必要がある。

### 未解決/次にやること
- **pySpectrum のビルド**が、Claude Code の安全確認の仕組み(auto mode)に止められている。ユーザーにターミナルでの実行か、コマンドの許可を依頼中。clone は ~/src/pySpectrum に済み、FFTW などの依存ライブラリも導入済み。
- **計算済みデータとの照合。** 計算済み P(k) 10本と B(k) 1本のサンプルを取得待ち(タスク 20de6b79-…、本転送の後ろに並んでいる)。届いたら私の測定と数値を突き合わせる。
- **B0 の確認。** pySpectrum が入ったら fiducial で B0 を測り、計算済み B(k) と Hahn+2019 の図と比べる。
- **nwLH 2000本で P0,P2,B0 を一括測定するスクリプト**を書く。z=0 では H=100 km/s/(Mpc/h) なので、RSD の変換は宇宙論によらない。

### 追記(22:20〜)
- **一括測定スクリプトを追加:scripts/measure_stats.py**
  - 3つの視線方向(x,y,z)それぞれで P0,P2 を測る。`--bk` を付けると B0 も測る。
  - 結果は /mnt/d_drive/quijote_data/stats/<set>/<i>.npz に保存する。
  - 測定済みのものと、まだ届いていないものは飛ばす。
  - nwLH の届いた分で一括測定を開始した。
- **nwLH のパラメータファイルを転送キューに投入**
  - Snapshots/latin_hypercube_nwLH/<i>/Cosmo_params.dat の 2000 本。
  - 保存先はハローと同じフォルダ。
  - タスクID 3a724bde-e740-11f1-9d1d-0affc602d875。
- **22:30 measure_stats.py を修正**
  - Globus が書き込み途中のカタログを読むと readfof が ValueError で止まっていた。今は、その実現を飛ばして続けるようにしてある。飛ばしたものは次に再実行したときに測られる。
  - nwLH の一括測定はやり直して実行中。
