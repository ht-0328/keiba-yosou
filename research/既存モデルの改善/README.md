# 既存モデルの改善

既存の4つの予想（全頭の3着以内・穴馬の3着以内・人気馬の4着以下・レースの荒れ具合）を、計画
（`plans/既存モデルの修正計画.md`）に沿って直し、**直す前（現行）・直した後（変更版）・オッズだけの基準**を、同じ期間・同じ時点で比べる研究。
そのあと、直した予想を組み合わせた馬券の買い方を、過去のレースで確かめる。
あとから作った重賞の予想（`src/yosou/stakes_tendency_top3`）も、同じ仕組みで、作り直した専用モデルをオッズだけと手本を重賞だけに使ったときの両方と比べる（区切りは1年ずつ。入口⑨）。
2026-10-02 に手本の新しい材料で作り直したときは引退になった（`docs/02-結果の読み方.md` の 6-2）。2026-10-15 に K を「その重賞の過去の開催で、自分と同じ条件だった馬の成績」に作り直して同じ基準で確かめたが、結果は引退のまま（6-3）。

- 予想そのものの直しは `src/yosou/`（予想のパッケージ）にある。この研究は、直した予想を**期間ごとに学習し直して比べる**道具と、**組み合わせた買い方の検証**を持つ。
- 数値（JV-Data 由来の成績・回収率）は Git 対象外の `reports/既存モデルの改善/` に出す。この README と `docs/` には数値を書かない。

## この文書で使う言葉の意味

この研究の文書とコードに出てくる言葉のうち、分かりにくいものの意味をまとめた。

| 言葉 | 意味 | この研究では（例） |
|---|---|---|
| 基準（オッズから作った基準の確率） | 単勝オッズだけから出した、目的変数が 1 になる確率。モデルはこれを出発点にして、近走や適性による上げ下げだけを学ぶ | オッズから見た3着以内率 0.40 の馬を、条件が合うので 0.48 と見積もる |
| オッズから見た3着以内率 | 単勝オッズの逆数をレース内で合計 1 にそろえた勝率から、Harville の式で出した3着以内に入る確率。レースで合計 3 | `src/yosou/shared/feature/odds/` |
| 区切り | 過去で学習して次の半年を予想する検証の1回分。学習・検証・テストの期間を持つ。重賞の予想だけは1年ずつ | 「2025年後半」= 学習は 2017年1月〜2024年12月、検証は 2025年1〜6月、テストは 2025年7〜12月。重賞の「2025年」= 学習は 2012年1月〜2023年12月、検証は 2024年、テストは 2025年 |
| 検証期間 | テスト期間の直前の半年。木を足すのを止める判断と、確率の調整・買う線・危険の線を決めるのに使う | |
| テスト期間 | 評価する半年。ここの結果は、どの線を決めるのにも使わない | 7つの区切りのテスト期間を合わせると 2023年1月〜2026年9月 |
| 作り方 | 比べるモデルの作り方（使う特徴量の列・基準を使うか・学習データを分けるか） | 現行・オッズだけ・変更版。重賞は 既定・既定から重賞の傾向を外す・オッズだけ |
| 軸の3着以内の確率 | 消を除いて、全頭の予想の3着以内の確率がいちばん高い馬（軸）の、その確率。レースの堅さの見分けに使う | 0.85 なら、予想が迷わず1頭を選べている堅いレース |
| 勝負するレースの選び方 | 買う券種のあるレースから、実際に勝負するレースを選ぶ決まり（1開催日のレース数・軸の確率の帯・並べ方・重賞の数え方） | 1日3レースまで（重賞は別枠）＋軸の確率 0.7 以上 |
| 区分 | 学習データを分けて別のモデルで学ぶときの、分け方の単位 | 穴馬の中穴・大穴、人気馬の 1番人気・2〜3番人気・4〜5番人気 |
| 危険度 | 人気馬の「4着以下になる確率 − オッズから見た4着以下の確率」。同じオッズの馬より、どれだけ負けやすいか | |
| 期待値 | 「当たる確率 × 見込みの払戻の倍率」。1 で元返し | 複勝的中の確率 0.25 × 見込みの倍率 4.6 = 1.15 |
| 見込みの倍率 | 複勝・ワイドで実際に受け取る払戻の倍率の見積もり（最低オッズ × 帯ごとの倍率） | |

## フォルダ構成

| 場所 | 中身 |
|---|---|
| `build_tables.py` | 入口①: 4つの予想の学習データを、予想のパッケージの `dataset_builder` で全期間（2017年〜）ぶん作って保存する（重賞の作り直したあとの表は入口⑨で作る。直す前の重賞の表は保存したものを読むだけ）。人気馬の予想の当日のモデルの材料の表（`favorites_race_day`）は、`--only` で名前を書いたときだけ作る |
| `walk_forward.py` | 入口②: 区切りごとに学習し、検証とテストの予測を残す（作り方ごと） |
| `upset_calc.py` | 入口③: 荒れ具合を、馬ごとの着順の確率と券種ごとの確定オッズから計算で出す |
| `compare.py` | 入口④: 現行・オッズだけ・変更版を比べる表を出す（`--only form_experiments` で、材料の実験を変更版と比べた採否の表。重賞は既定・傾向を外す・オッズだけ） |
| `backtest.py` | 入口⑤: 直した予想から馬の期待値と役割を決め、券種で期待値を積んで買う買い方を、過去のレースで確かめる。勝負するレースの選び方（1日3レースまで・軸の確率の帯 など）ごとにも比べる |
| `build_experiments.py` | 入口⑥: 材料を1つずつ足す実験の表を作る（能力指数・当日の馬場傾向 など） |
| `stakes_rebuild.py` | 入口⑨: 重賞の予想を作り直したあとの確かめ。学習データの表（重賞だけ × 2・全レース × 2。本番の一覧）を作り（`tables`）、作り直し・K を外したもの・手本を重賞だけに使ったとき・オッズだけを、1年ずつの7つの区切りで学ぶ（`run`）。比べ方の表と採否は `compare.py --only stakes_tendency_top3` |
| `calibration.py` | 入口⑦: 穴馬の予想の確率のずれを、7つの区切り × 3つの時点で確かめ、較正（Platt scaling・isotonic regression）と比べる（issue #31） |
| `h2h_check.py` | 入口⑧: 対戦レーティング（全頭の予想のまとまり O）を、今の本番と同じ材料に足して、木曜・前日・当日の3つの時点で7つの区切りで比べる（`tables` → `run` → `summary` の3段） |
| `pace_check.py` | 入口⑩: 予想「展開から着順を予想」の前半・後半の展開の予想の結果（全頭の予想のまとまり P）を、今の本番と同じ材料に足して、木曜・前日・当日の3つの時点で7つの区切りで比べる（`fill` → `tables` → `run` → `summary` の4段。今の予想の予測は入口⑧のものを使う） |
| `win_check.py` | 入口⑪: 全頭の予想の1着のモデル（目的変数「1着」。設計書 15 の 14）を、今の本番と同じ材料の表（⑧・⑩が作ったもの）で木曜・前日・当日の時点ごとに7つの区切りで学ぶ（`run` → `summary` の2段）。◎（単勝の期待値が1位）と期待度を付けた単勝の成績は、道具「印の成績」（`tools/印の成績/mark_stats.py --win`）で出す |
| `distance_check.py` | 入口⑫: 距離の変更の傾向（全頭の予想のまとまり R。前走との距離の差と、同じコース・同じ重賞で自分と同じ距離の変更だった馬の市場に対する成績。設計書 15 の 16）を、今の本番と同じ材料の表に足して、木曜・前日・当日の時点ごと・3着以内と1着のモデルごとに7つの区切りで今の本番と比べる（`tables` → `run` → `summary` の3段。R は予想のパッケージの `DistanceChangeRecordsLoader` で読む） |
| `development_score_check.py` | 入口⑬: 展開スコア（全頭の予想のまとまり S。脚質 × ペースの有利・不利を市場の見立てとの差で数えたもの。設計書「買うレースと買い目を決める」05・全頭の予想の設計書 15 の 17）を、⑩ の表（P の列を持つ）と当日の1着は研究「回収率100超の施策」の勝ち切る材料入りの表に足して、木曜・前日・当日 × 3着以内・1着のモデルごとに7つの区切りで今の本番と比べる（`tables` → `run` → `summary` の3段。S は予想のパッケージの `yosou.development_score` で、表 G をレースの年ごとにその年より前のレースだけで作って付ける） |
| `material_check.py` | 入口⑭: 新しい材料（予想のまとまり）を、⑬ の表（今の本番の列を全部持つ）に足して、木曜・前日・当日 × 3着以内・1着のモデルごとに7つの区切りで今の本番と比べる（`tables` → `run` → `summary` の3段。`--material` で材料を選ぶ。`--list` で一覧）。⑬ と同じ流れを、材料を差し替えられる形にしたもので、比べる相手（今の本番の6つのモデルの列と予測）は `analysis/material_check/current_production.py` にだけ書く。材料: 能力スコア（T。設計書「買うレースと買い目を決める」04）、トラックバイアスの補正（U。同じく 06 の 1。前日・当日だけ）、馬体重の表の割引（V。同じく 06 の 2。当日だけ）、前走の不利（X。同じく 08 の 3。回顧の馬の回顧ノートから） |
| `graded_race_check.py` | 入口⑮: 重賞に特化して3着以内と1着を予想する（設計書「重賞に特化して3着以内と1着を予想」）の確かめ。W（重賞の格と実績）を元DB から読み、⑬ の当日の表（3着以内）と勝ち切る材料入りの表（1着）に W と K（⑨ の重賞だけの表の列）を付ける表を作り（`tables`）、重賞の行に重みを付けた作り方（この予想・手本・重み 1/10・K や W を外す・オッズだけ）を1年ずつの7つの区切りで学ぶ（`run`）。テストの年の重賞の行だけのログ損失を比べる（`summary`） |
| `analysis/` | 部品（下の表） |
| `docs/` | 進め方（`01-進め方.md`）と結果の読み方（`02-結果の読み方.md`） |
| `tests/` | 部品のテスト（合成データだけ） |

`analysis/` の中:

| フォルダ | 仕事 |
|---|---|
| `tables/` | 学習データを作って保存・読み込み |
| `windows/` | 7つの区切り（重賞の予想は1年ずつの7つ） |
| `variants/` | 比べる作り方 |
| `walk_forward/` | 区切りごとに学習して予測を残す |
| `scores/` | 評価指標（ログ損失・人気別 AUC・回収率の推定幅 など） |
| `comparison/` | 予想ごとの比べ方の表 |
| `combined/` | 3つの予想を組み合わせて、レースの中の勝率を出す |
| `race_probability/` | 勝率から着順の並びの確率を出す（Stern の補正つき Harville の式） |
| `market/` | 券種ごとの確定オッズを、レースごとに引ける形にする |
| `upset/` | 荒れ具合を計算で出す |
| `horse_roles/` | 馬ごとの期待値と役割（消・軸・◎、人気か穴か） |
| `ticket_combos/` | 券種ごとの買い目の候補の作り方と、点数の上限・賭け金の決め方 |
| `betting/` | 買い方の検証（確率の補正・賭け金・券種で期待値を積む・勝負するレースを検証期間で決める・勝負するレースの選び方を比べる） |
| `experiments/`・`repository/` | 材料を1つずつ足す実験（と、そのための元DB の読み出し） |
| `calibration/` | 確率のずれを測る材料の表と、較正の方法の比べ方 |
| `stakes_rebuild/` | 重賞の予想の作り直しの確かめ（表・作り方・重賞の行の取り出し・採用の基準・比べ方の表） |
| `head_to_head/` | 対戦レーティングを足した比べ（元の表に7列を足す・時点ごとの作り方・区切りごとの採否） |
| `pace_forecast/` | 展開の予想の結果を足した比べ（展開の年ごとの予測を読む・抜けた年を作り足す・元の表に 20列を足す・時点ごとの作り方） |
| `distance_change/` | 距離の変更の傾向を足した比べ（R を足す元の表と足した表・元の表に 7列を足す・時点と目的変数ごとの作り方と比べる相手） |
| `material_check/` | 材料を差し替えて足す比べ（今の本番の6つのモデルの列と予測・材料の一覧・元の表に材料を足す部品の形と材料ごとの部品・材料を足した表・時点と目的変数ごとの作り方と比べる相手） |
| `graded_race/` | 重賞に特化した予想の確かめ（W を読む SQL・W と K を付ける・重賞の行に重みを付けた作り方の一覧） |
| `win_model/` | 1着のモデルの確かめ（時点ごとの作り方・1着の予測に答えと勝率を付けて読む・オッズから見た勝率そのままとの比べ） |

## 動かし方

リポジトリ直下で、上から順に実行する。元DB を開くのは ①・③・⑤・⑥ だけ。

```powershell
uv run python research/既存モデルの改善/build_tables.py                                   # ① 学習データ（数分）
uv run python research/既存モデルの改善/walk_forward.py --model form_aptitude_top3        # ② 全頭（40分ほど）
uv run python tools/印の成績/mark_stats.py --form form_aptitude_top3/improved                # ②のあと: その予測に今週の予想と同じ印を付けた成績（道具「印の成績」）
uv run python research/既存モデルの改善/walk_forward.py --model longshots_in_top3         # ② 穴馬
uv run python research/既存モデルの改善/walk_forward.py --model longshots_in_top3 --variants improved --timing 木曜  # ② 時点を替える（既定は当日。予測は improved-thursday.pkl）
uv run python research/既存モデルの改善/walk_forward.py --model favorites_out_of_top3     # ② 人気馬
uv run python research/既存モデルの改善/build_tables.py --only favorites_race_day         # ① 人気馬の当日のモデルの材料の表（馬の力の材料を足すので長い。元DB を開く）
uv run python research/既存モデルの改善/walk_forward.py --model favorites_race_day        # ② 人気馬（今の本番の当日のモデルの作り。予測は favorites_race_day/race_day.pkl）
uv run python research/既存モデルの改善/walk_forward.py --model upset_level               # ② 荒れ具合（現行の作り方）
uv run python research/既存モデルの改善/upset_calc.py                                     # ③ 荒れ具合（計算）
uv run python research/既存モデルの改善/compare.py                                        # ④ 比べ方の表
uv run python research/既存モデルの改善/backtest.py                                       # ⑤ 組み合わせた買い方（勝負するレースの選び方の比べ方も出す）
uv run python research/既存モデルの改善/backtest.py --selection current                   # ⑤ 結果.md の勝負するレースの選び方を替える（既定は cap3 = 1日3レースまで）
uv run python research/既存モデルの改善/build_experiments.py                              # ⑥ 材料の実験の表
uv run python research/既存モデルの改善/walk_forward.py --model form_experiments          # ⑥ 材料の実験（2時間ほど）
uv run python research/既存モデルの改善/compare.py --only form_experiments                # ⑥ 材料の実験の採否の表
uv run python research/既存モデルの改善/stakes_rebuild.py tables                         # ⑨ 重賞の作り直しの表（元DB を開く。15分ほど）
uv run python research/既存モデルの改善/stakes_rebuild.py run                            # ⑨ 重賞の作り直し（1時間ほど。P コアに絞る。済んだ作り方は飛ばす）
uv run python research/既存モデルの改善/compare.py --only stakes_tendency_top3           # ⑨ 重賞の作り直しの採否の表
uv run python research/既存モデルの改善/calibration.py                                   # ⑦ 穴馬の確率のずれ（先に ② の穴馬を --timing 木曜・前日 でも回す）
uv run python research/既存モデルの改善/h2h_check.py tables                              # ⑧ 対戦レーティングを足した表（元DB を開く。数分）
uv run python research/既存モデルの改善/h2h_check.py run                                 # ⑧ 時点ごとに今の予想と足した作り方を学習（1つ 30〜60分。済んだものは飛ばす）
uv run python research/既存モデルの改善/h2h_check.py summary                             # ⑧ 時点ごとの採否と、◎と1番人気の表
uv run python research/既存モデルの改善/pace_check.py fill                              # ⑩ 展開の予想の年ごとの予測の抜け（2026年の木曜など）を作り足す（学習する。数十分）
uv run python research/既存モデルの改善/pace_check.py tables                            # ⑩ ⑧ の表に展開の予想の結果を足した表（元DB は開かない）
uv run python research/既存モデルの改善/pace_check.py run                               # ⑩ 時点ごとに足した作り方を学習（今の予想は ⑧ の予測を使う。済んだものは飛ばす）
uv run python research/既存モデルの改善/pace_check.py summary                           # ⑩ 時点ごとの採否と、◎と1番人気の表
uv run python research/既存モデルの改善/win_check.py run                                # ⑪ 1着のモデルを時点ごとに7つの区切りで学習（1つ 10〜30分。済んだものは飛ばす）
uv run python research/既存モデルの改善/win_check.py summary                            # ⑪ 1着のモデルの確率の誤差を、オッズから見た勝率と比べた表
uv run python research/既存モデルの改善/distance_check.py tables                         # ⑫ 距離の変更の傾向を足した表（元DB を開く。10分ほど）
uv run python research/既存モデルの改善/distance_check.py run                            # ⑫ 時点と目的変数ごとに7つの区切りで学習（1つ 10〜20分。済んだものは飛ばす）
uv run python research/既存モデルの改善/distance_check.py summary                        # ⑫ 今の本番と比べた採否の表
uv run python research/既存モデルの改善/development_score_check.py tables                # ⑬ ⑩ の表（と当日の1着の Q 入りの表）に展開スコアを足した表（元DB を開く。2分ほど）
uv run python research/既存モデルの改善/development_score_check.py run                   # ⑬ 時点と目的変数ごとに足した作り方を学習（1つ 12分ほど。済んだものは飛ばす）
uv run python research/既存モデルの改善/development_score_check.py summary               # ⑬ 時点ごとの採否と、◎と1番人気の表
uv run python research/既存モデルの改善/material_check.py tables --material 能力スコア     # ⑭ ⑬ の表に材料を足した表（材料によっては元DB を開く）
uv run python research/既存モデルの改善/material_check.py run --material 能力スコア        # ⑭ 時点と目的変数ごとに足した作り方を学習（1つ 10〜30分。済んだものは飛ばす）
uv run python research/既存モデルの改善/material_check.py summary --material 能力スコア    # ⑭ 時点ごとの採否と、◎と1番人気の表
uv run python research/既存モデルの改善/graded_race_check.py tables                      # ⑮ W を元DB から読み、当日の表に W と K を付ける表（元DB を開く。2分ほど）
uv run python research/既存モデルの改善/graded_race_check.py run                         # ⑮ 重賞の行に重みを付けた作り方を7つの区切りで学ぶ（1つ 30〜40分。済んだものは飛ばす）
uv run python research/既存モデルの改善/graded_race_check.py summary                     # ⑮ テストの年の重賞の行だけのログ損失
uv run python tools/印の成績/mark_stats.py                                                 # ⑪のあと: ◎（単勝の期待値が1位）と期待度を付けた印の成績（既定が前日の1着の予測）
uv run python -m pytest -q research/既存モデルの改善                                       # 部品のテスト
```

出るもの（どれも `reports/既存モデルの改善/`）: `tables/`（学習データ）、`predictions/`（予測）、`compare/<予想>.md`（比べ方の表）、
`backtest/結果.md`（買い方の検証の表）と買い目の CSV、`backtest/勝負するレースの選び方.md`（選び方ごとの比べ方）。⑦ だけは、穴馬の予想の報告の置き場所
`reports/穴馬が3着以内に入るかを予想/calibration-walk-forward.md` に出す（本番のモデルの `calibration` コマンドの結果と並べて読むため）。
⑧ の元の表は、研究「一番人気を疑う」の移したあとの確かめ（`port_check.py tables`）が予想のパッケージの組み立て関数で作った今の本番と同じ学習データで、
`reports/一番人気を疑う/移したあとの確かめ/tables/` にあればそれを読み、無ければ同じ組み立て関数でここに作る。「今の予想」の作り方はその確かめと同じ表・同じ列・同じ設定なので、
同じ予測になる（同じ作り方を同じ表で回し直すと予測は一致する）。その予測を `predictions/h2h_*/current-<時点>.pkl` に写してあれば、`run` は足した作り方だけを学習する。
結果は `compare/対戦レーティング-<日付>.md`。

## 注意

- **オッズは確定オッズで検証している。** 実際に買う時点では締め切り前のオッズしか分からないので、ここの成績は実運用より楽観側にぶれる。
  締め切り前の全券種オッズの保存は、計画の「別途」の項目（jvdata-store の取得）で、この研究の範囲の外。
- 確率の線・買い方・危険の線は、区切りごとに検証期間だけで決めている。テスト期間の結果を見て線を選び直してはいない。
