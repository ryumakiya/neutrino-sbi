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
- **22:25 pySpectrum を導入**(ビルドはユーザーが実施)
  - import できることを確認した。
- **22:25〜22:33 fiducial/0 の B0 を測定**
  - 条件:RSD は z 軸、Ngrid=360、step=3、Ncut=3、Nmax=40。
  - 三角形の数は全体で 6350。k ≤ 0.5 に限ると **1898** で、Hahn+2019 の 1898 と一致した。
  - B0 の値の例(シャイノイズ差し引き後):
    - (3,3,3)k_f:1.8e9
    - (6,6,6)k_f:3.3e9
    - (18,9,9)k_f:2.6e9
  - 計算時間は1本あたり約 8 分。nthreads を指定しても効かず、実質1スレッドで動いている。
- **22:35 nwLH の B0 一括測定を開始:scripts/measure_bk.py**
  - CPU は4コアなので、4プロセスを並列に動かしている。
  - 結果は stats/latin_hypercube_nwLH/bk_ax2/<i>.npz に保存する。
  - 見込みは、1軸(z)だけで 2000本 × 8分 ÷ 4 ≈ 67 時間(約3日)。
  - このスクリプトは、まだ届いていない実現を飛ばす。転送が終わったら再実行して、残りを埋める。

### 判断とその理由(追記)
- **nwLH の B0 はまず z 軸の1方向だけにした。** 3方向全部だと約8日かかるため。x, y 軸は、必要なら後で足す(データ拡張や平均化に使える)。
- **fiducial / Mnu 系の B0 は Globus の計算済みデータ(Bk/old/Mmin_3.2e13)を使う予定。** 15000本を自分で測ると、4並列でも約 500 時間かかるため。ただし、使う前に自分の測定と一致するかを照合する(照合用サンプルは取得待ち)。
- **22:34 メモリ不足(OOM)が起きた**
  - カーネルの OOM killer が、claude-desktop と B0 測定の python プロセス(anon-rss 8.3 GB)を強制終了した。tmux の claude-rc もそのとき落ちた。
  - 原因は B0 を4並列にしたこと。pySpectrum の1プロセスは、ピーク時に約 8 GB 使う(定常時は約 4 GB)。4並列に P0,P2 測定と常駐アプリが加わり、総メモリ 31 GB を超えた。
  - 対処として、B0 の並列数を **2** に減らして再開した。ピークは 2 × 8 GB ≈ 16 GB に収まる。
  - 再起動の前に B0 は1本も終わっていなかったので、結果は失われていない。
  - 2並列の見込みは、nwLH 2000本 × 8分 ÷ 2 ≈ 133 時間(約5.5日)。GPU 版コード(PolyBin3D)で速くできるかを調べる。
- **22:45 時点の進み具合**
  - P0,P2:nwLH 137本を測定済み。
  - 転送:合計 1168本が届いている(fiducial 846、nwLH 322)。nwLH の Cosmo_params と照合用サンプルは、まだ順番待ち。
- **視線方向はユーザーと合意した。** 箱は等方なので、どの軸を視線にしても統計的に同じ。nwLH は z 軸だけで進める。
- **22:50 pySpectrum が遅い原因と、メモリ使用量を調べた**
  - 遅い原因:実行時間のほとんどは、三角形1つごとに行う `np.einsum`(360³ 要素の積の和)。これが Nmax=40 だと 6350 回あり、numpy の1スレッドで回っている。FFT は 40 回しかないので、`nthreads`(pyfftw のスレッド数)を指定しても効かない。
  - メモリ:`deltaKshellX` という配列は (Nmax+1)×360³ の float64 で、Nmax=40 だと約 15 GB になる。前回の OOM はこれが原因だった。
  - GPU:使用率は 0%(pySpectrum は CPU 専用)。
- **22:55 Nmax=26 に変更した**
  - 一番長い辺が 78 k_f = 0.49 h/Mpc になる。k≤0.5 の 1898 三角形を、Nmax=40 のときと**完全に一致する値**(最大相対差 0)で得られる。
  - 1本あたり 133 秒(約3.6倍速い)、ピークメモリ 11.9 GB。
  - pySpectrum には Nmax=26 用の三角形数テーブルが付いていない。自前で計算させると 73 GB の配列を確保しようとするため、付属の Nmax=40 のテーブルを切り出して作った(scripts/make_pyspectrum_counts.py)。
  - 切り出しが正しいことは確認した。Nmax=40 から切り出した Nmax=10 分は、付属の Nmax=10 テーブルと完全一致した。Nmax=50 から切り出した Nmax=40 分も、付属の Nmax=40 テーブルと 7e-16 の差で一致した。
  - 作業中に付属の Nmax=10 テーブルを一度上書きしてしまったが、clone(~/src/pySpectrum)からコピーして戻し、cmp で元と同一であることを確認した。
- **nwLH の B0 を1並列で再開した**
  - 2並列だとピークが 24 GB になり、OOM の危険があるため。
  - 見込みは 2000本 × 133秒 ≈ 74 時間(約3日)。
- **23:15 測定をループ実行に切り替えた:scripts/run_measurements_loop.sh**
  - 経緯:空のカタログ(転送前のもの)を読むと IndexError で止まる問題がもう一つ見つかった。IndexError も飛ばす対象に加えた。
  - ループは、P0,P2(3軸)の一括測定と B0(z 軸)の一括測定を順に回す。終わったら 10 分待って、また最初から回す。2000 本がそろったら止まる。
  - 進み具合は logs/nwLH_progress.log に記録される。
  - 注意:このPC側の環境が再起動するとループも止まる。その場合は再実行が必要。
- **23:25〜00:10 PolyBin3D(JAX/GPU)と pySpectrum を比べた**(scripts/compare_polybin.py)
  - 準備:
    - PolyBin3D は PyPI に無いため、clone からビルドした(ユーザーが実施)。
    - JAX 0.10 では PolyBin3D が使っている `jax.lib.xla_bridge` が削除されていて動かない。そこで JAX を 0.6.2 に下げた。
    - 環境は polybin(neutrino-sbi とは別)。
  - Ngrid=360 の場合:
    - GPU のメモリが足りなかった。26 個のシェルの場(26×360³ float64 = 9.7 GB)を一度に GPU に載せようとするが、カードは 11 GB しかない。
    - この試行では、ホスト側のメモリも 16.7 GB 使った。
  - Ngrid=256 の場合:
    - pySpectrum の場を Fourier 空間で切り詰めたものを使った。k≤0.5 なら |n_i|≤79 なので、k1+k2+k3 の折り返し(エイリアス)は起きず(3×79=237<256)、360 グリッドのときと数学的に同じ値になる。
    - 結果:
      - 三角形の数は 1864(pySpectrum は 1898)。
      - 一致した三角形どうしの相対差は、全体の振幅をそろえたあとで中央値 −6e-17、16–84% が ±9e-9、最大 1.1e-6。float32 の精度の範囲で一致している。
      - 足りない 34 個は、つぶれた三角形(k3 = k1 − k2)と考えている。PolyBin3D はビン中心で三角形条件を判定するので、浮動小数点の丸めでこれらが除外されたのだろう。原因はまだ確認していない。
    - 時間:正規化(Fisher)の計算が 116 秒(データによらず1回だけ)、B0 は1本あたり **174 秒**。pySpectrum を CPU 1コアで動かすと 133 秒なので、GPU の方が遅い。
    - ホスト側のメモリは 8.2 GB。

### 判断とその理由(追記)
- **B0 は pySpectrum(CPU、Nmax=26)のまま進めることを提案する。** 理由は3つ。
  - PolyBin3D は数値が同じで、速さに利点が無い。
  - pySpectrum なら Hahn+2019 と同じ 1898 三角形を、同じ定義でそのまま得られる。
  - GPU のメモリ(11 GB)の制約で、PolyBin3D は 360 グリッドをそのまま扱えない。
  - 最終的に決めるのはユーザー。

## 2026-11-24

- **00:10〜00:20 PolyBin3D(GPU)が遅かった理由を調べた**(ユーザーの依頼)
  - コードを読んで分かったこと:`assemble_b3` は `@jax.jit` が付いた関数で、中で三角形ごとの Python の for ループ(1864 回)を回している。JIT を付けると、このループは XLA の計算グラフとして1864回分すべて展開される。
  - 計測(同じプロセスで2回呼んだ):
    - 1回目は **191.6 秒**。ほとんどが JIT のコンパイル時間。
    - 2回目は **8.5 秒**。
  - 参考に、GPU で三角形1つ分の和(256³、float64)だけを測ると 3.8 ms だった。1864 個なら 7.1 秒で、2回目の 8.5 秒とほぼ合う。float32 なら 1.9 ms で、さらに約半分になる。RTX 2080 Ti は float64 の演算が遅い(float32 の 1/32)が、この計算はメモリ帯域で律速されているので、差は約2倍にとどまる。
  - **前の判断を訂正する。** 「GPU の方が遅い」と書いたのは、1プロセスで1本しか計算せず、毎回コンパイルしていたためだった。1プロセスで多くの実現を続けて処理すれば、1本あたり約 8.5 秒になる。これは pySpectrum(133 秒)の約 **15 倍速い**。
  - ただし、切り替えるならまだ確認が必要なことがある:
    - (1) 足りない 34 個の三角形の扱い
    - (2) pySpectrum との絶対的な規格化(定数倍の差)の対応
    - (3) グリッドへの割り当て方。pySpectrum の割り当て(4次の補間+インターレース)を使うか、PolyBin3D 側で TSC を使うか
    - (4) コンパイルのキャッシュ(JAX の persistent cache)
- **00:15 ユーザーの判断:GPU(PolyBin3D)の件は保留する。** B0 は pySpectrum(CPU、Nmax=26)のまま続ける。
- **07:30 経過**
  - 転送:合計 11,393 本 / 19,000 本。
    - fiducial 7679、nwLH 1714、fiducial_ZA 500、Mnu_p/pp/ppp 各 500。微分用セットはそろった。
    - 速度は約 1300 本/時で、残りは6時間前後の見込み。
    - fid_10000–14999、nwLH の Cosmo_params、照合用サンプルは、Globus の同時実行の枠が空くのを待っていて、まだ 0 本。
  - B0:nwLH 191 本が済んだ。ペースは約 21 本/時(1本約 170 秒。P0,P2 の測定と並行して動いているため少し遅い)。残り 1809 本で、約 85 時間かかる見込み。
  - P0,P2:511 本で止まっていた。原因は、ループが B0 の1周(届いている全部、何時間もかかる)を終えるまで P0,P2 の測定に戻らない作りだったこと。P0,P2 用の独立したループ(scripts/run_pk_loop.sh)を別に立ち上げた。
- **17:30 経過**
  - **転送がすべて完了した。** fiducial 15000、nwLH 2000、fiducial_ZA と Mnu_p/pp/ppp 各 500、nwLH の Cosmo_params 2000、照合用サンプル 12。失敗は 0。
    - fid_0_4999 の転送数が 4999/5000 なのは、fiducial/0 をテスト転送で取得済みだったため。
    - D ドライブは 1.3T 使用、残り 571G。
  - P0,P2(nwLH、3軸):2000/2000 本すべて完了。
  - B0(nwLH、z 軸):435/2000 本。OOM もエラーも起きていない。
- **17:35 計算済みデータとの照合(fiducial/0)**
  - Globus の計算済みハロー P(k)(Pk/halos_Mmin_3.2e13)は**実空間**のもので、CIC、シャイノイズは差し引いていない。私の Pylians の測定と、k≤0.3 で 1e-4 以内、k=0.5 で 0.35% 以内で一致した。
  - Globus の計算済みハロー B(k)(Bk/old/Mmin_3.2e13)も**実空間**のもので、pySpectrum の Nmax=40 の出力と同じ形式(6350 三角形)。私の pySpectrum(実空間、Nmax=26)の 1898 三角形と、相対差は 16–84% で ±2e-6 だった。最大 0.7% の差が出たのは B≈0 付近の三角形で、ファイルの有効数字が6桁しかないため。
  - → **io, statistics の実装が、公式の計算済みデータと数値レベルで一致することを確認した。**
  - ただし、計算済みデータは実空間しかない。Hahn+2019 と同じ赤方偏移空間の解析をするには、fiducial と微分用の P0,P2,B0 も自分たちで測る必要がある。B0 を pySpectrum の1並列で測ると、17000 本 × 約 170 秒 ≈ 800 時間かかる。方針をユーザーと相談する。
  - 照合のために B0 ループの実行中プロセスを1回止めた。ループは 10 分後に自動で再開する(途中だった1本は測り直しになる)。
