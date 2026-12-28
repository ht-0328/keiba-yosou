# 研究: 地方の予想の作り直し

地方競馬（平地）の予想と買い方を、今の道具（`tools/地方の直前の買い目/`）とは別に、作り方から組み直して比べる研究。
今の通知・自動購入・中央・ばんえいには手を入れない。数値の結果はすべて `reports/地方の予想の作り直し/`（Git 対象外）に出る。

## 何を作ったか

| 段 | 中身 | スクリプト |
|---|---|---|
| 材料 | 事実表の写しから、オッズを使わない材料（指数・近走・適性・人・展開・当日の傾向） | `analysis/a01_features.py` |
| 能力の予想 | オッズを使わずに 1着・2着以内・3着以内・順位を当てる（年ごとに時間の順を守る） | `analysis/a03_ability.py`・`a07_ability_eval.py` |
| 買う時刻のオッズ | 時系列オッズの断片から、発走の K 分前の断面（その前の動きも） | `analysis/a05_snapshots.py`・`a08_deck.py` |
| 買う時刻の予想 | 発走前のオッズ＋能力の予想から、着順の確率と、締め切りまでのオッズの動き | `analysis/a09_stage2.py`・`a10_stage2_eval.py` |
| 上限の見積もり | 確定オッズが分かっていたとしたら単勝でどこまで勝てるか | `analysis/a11_teacher.py` |
| 組の確率と候補 | 着順の依存関係を入れた組の確率、払戻の見込み、期待値 | `analysis/combo.py`・`a12_candidates.py`・`a13_ev_bands.py` |
| 印 | ◎ の決め方と、役割で決める印（◎○▲△☆注消）の成績 | `analysis/a14_marks.py` |
| 買うレースの割合 | 購入率 1〜100%・点数 1〜20 の成績 | `analysis/a15_rate_grid.py` |
| 買い方 | A 安定・B バランス・C 高収益・D 穴・E 切り替え と、比べる基準 | `analysis/a16_strategies.py` |
| 競馬場ごとのモデル | 地区ごとに別のモデルを作るのと、まとめた1つのモデルとの比べ | `analysis/a17_venue_models.py` |
| 材料の効き方 | 材料の組を抜いたとき・その組だけにしたときの当たり具合 | `analysis/a18_feature_groups.py` |
| 頭打ちの原因 | 単勝の利益がどこで消えるか（控除・オッズの下がり・上限） | `analysis/a20_ceiling.py` |
| 学び方の比べ | 市場の確率を出発点に、レースの中の勝ち馬をじかに当てる学習 | `analysis/a21_softmax.py` |
| 組の確率の作り方 | 馬ごとの 1着・2着・3着の確率に合わせた表と、今の作り方の比べ | `analysis/a23_position_model.py` |
| 形の違う買い方 | 全部買う・賭け金を変える・消を外したボックス・混戦のボックス など | `analysis/a24_strategies2.py` |
| 条件の総当たり | 条件の1つずつと2つ組の成績が、次の期間に続くか | `analysis/a25_segments.py` |
| 組の券種の上限 | 全部の組の確定オッズを知っていたとしたら、組の券種でどこまで取れるか | `analysis/a26_final_odds.py`・`a27_combo_ceiling.py`・`a29_combo_blend.py` |
| 目的変数の比べ | 「勝ったときのオッズの動き」と「払戻をじかに当てる」 | `analysis/a28_value_model.py` |
| 単勝・複勝の上限 | 確定の市場を出発点に材料を全部足したとき・複勝で同じことをしたとき | `analysis/a30_teacher_full.py`・`a31_place_ceiling.py` |
| 学びを移す | 確定オッズで学んだ予想を、買う時刻では「締め切りの見立て」に差し替えて使う | `analysis/a32_transfer.py` |
| 複勝の買う価値 | 複勝のオッズの動き・来たときの払戻・払戻をじかに当てる | `analysis/a33_place_value.py` |
| 上限の予想の作り方 | 乱数の種を変えた平均・木の形・近い年を重くする・市場からのずれを縮める、の比べ（形は 2022〜2023 年で選ぶ） | `analysis/a36_teacher_variants.py` |
| 上限を条件ごとに | 上限の予想を、半年ごと・競馬場ごと・オッズの帯ごと・頭数ごとに数える | `analysis/a37_ceiling_segments.py` |
| 券種をまたぐ情報 | 馬単・3連単の確定オッズから読む勝つ確率と単勝オッズのずれで、単勝を買う形の上限 | `analysis/a38_cross_pool.py` |
| 能力の予想の種類 | 順位学習・競馬場別補正・XGBoost・CatBoost の能力の予想を足すと、上限が上がるか | `analysis/a39_ability_sets.py` |
| 買う時刻の情報の足し合わせ | 学びを移した予想に、2段目・買う時刻の市場・直前の動きを、月ごとに学ぶ少ない重みで足す | `analysis/a40_stack.py` |
| 誤差を入れて学ぶ | 学ぶ側の確定オッズに、締め切りの読みと同じ大きさの誤差を入れて学ぶ | `analysis/a41_noisy_teacher.py` |
| 学びを移した予想の買い方 | 購入率の線を作る期間で決めて、次の期間と最後の評価の期間で数える | `analysis/a34_transfer_plans.py` |
| 精算 | 返還・同着・上位の払戻を除いた回収率・日ごとの再抽出 | `analysis/settle.py` |
| 発走前の全券種のオッズ | NV-Link が残した元ファイルから、買う時刻に見えていた断面を抜き出す | `analysis/raw_odds.py`・`a42_raw_snapshots.py`・`a45_probe_provider.py`（どこまで遡れるかの試し） |
| 券種をまたいだ市場の見方 | 券種ごとのオッズから馬ごとの強さを読み、勝つ確率・連対率・3着以内率に足す（確定と発走前を分けて数える） | `analysis/pools.py`・`a43_final_pools.py`・`a44_live_pools.py`・`a47_cross_pool_plan.py`・`a50_pool_ceiling.py`・`a51_long_ceiling.py`・`a55_top2_top3_pools.py` |
| 馬連で学びを移す | 馬連と単勝の両方から見た市場を出発点に学び、発走前の馬連に当てる | `analysis/a48_quinella_transfer.py` |
| 見ていない年の確かめ | 2022〜2023 年の買う時刻の表を作り、形も線も変えずに1回だけ数える | `analysis/a52_early_decks.py`・`a53_unseen_years.py` |
| 新しい材料 | 高知の騎手コメント（サイトに断られたので収集は途中で終わり。砂の厚さは集めていない）、まだ作っていなかった 6 組 | `analysis/a46_kochi_pages.py`・`a49_kochi_comments.py`・`a54_new_materials.py` |
| 並行記録 | 通知に手を入れずに、新しい方式の印と買い目を1日ぶん記録して精算する（馬券は買わない） | `analysis/shadow.py` |
| 現行の調査 | 現行の決まりの再現と、通知の記録の照合 | `analysis/a02_current_diag.py`・`a06_notify_audit.py` |
| 元DB からの取り出し | 発走時刻・全券種の払戻・返還（元DB の写しから） | `analysis/a04_extract.py` |
| 通知のじゃまをしない見張り | 通知が「待ち」の間だけ計算を動かす | `analysis/gate.py` |

## 守った決まり

- **時間の順**: 能力の予想は「その年より前の年」だけで学ぶ。買う時刻の予想は「その月より前」だけで学ぶ。
- **期間の区切り**（`analysis/common.py`。始める前に決めて動かさない）: 作る期間 → 選ぶ期間 → 最後の評価の期間（1回だけ見る） → だれも見ていない期間。
  買い方の線・形は作る期間で決め、選ぶ期間で確かめ、最後の評価の期間の成績では動かさない。
- **買う時刻に見えないものを材料にしない**: 確定オッズ・確定の人気・着順・払戻は、答え合わせと精算にだけ使う。過去走の人気・オッズは確定の値（そのレースより前に確定している）。
- **顔ぶれ**: 買う時刻にオッズのあった馬を全部入れる。そのあとで取消・除外になった馬を含む買い目は返還にする。
- **払戻**: 確定の払戻（元DB の払戻の表）で精算する。組の券種を買う形では、払戻の見込みを市場の見立てから作る（馬単・ワイド・3連複・3連単は、発走前のオッズの過去分が無い）。
- **採否**: 回収率だけで決めない。払戻の上位 1・5・10 件を除いた回収率、年・四半期・競馬場ごとの成績、95% の幅を一緒に見る。

## 動かし方

通知（`tools/発走前の通知/notify.py`）が動いている時間は、元DB を開かない。計算を流すなら `gate.py` を先に起動する（優先度を下げるだけでは、通知の速報の取り込みが遅くなった）。

```
uv run python "research/地方の予想の作り直し/analysis/gate.py"                     # 見張り（通知が動いている日だけ）
uv run python "research/地方の予想の作り直し/analysis/a01_features.py"             # 材料
uv run python "research/地方の予想の作り直し/analysis/a03_ability.py" lgb_win       # 能力の予想（種類ごと）
uv run python "research/地方の予想の作り直し/analysis/a04_extract.py" <元DBの写し>  # 発走時刻・払戻・返還（通知が止まっている時間に）
uv run python "research/地方の予想の作り直し/analysis/a05_snapshots.py"            # 買う時刻のオッズ
uv run python "research/地方の予想の作り直し/analysis/a08_deck.py" 12              # 買う時刻の表
uv run python "research/地方の予想の作り直し/analysis/a09_stage2.py" 12 1          # 買う時刻の予想
uv run python "research/地方の予想の作り直し/analysis/a16_strategies.py" 12        # 買い方の比べ（作る期間・選ぶ期間）
uv run python "research/地方の予想の作り直し/analysis/a16_strategies.py" 12 --final  # 最後の評価（1回だけ。見た時刻を data/final-access.log に残す）
uv run python -m pytest -q "research/地方の予想の作り直し/tests"                   # 精算・組の確率・断面の選び方・並行記録の部品のテスト
```

## 並行記録（本番と並べて、記録だけする）

通知・自動購入には手を入れない。通知が残した材料（その日の時系列オッズ・進み具合ログの発走時刻・翌朝の事実表の写し）と、保存したモデルから、新しい方式の印と買い目を1日ぶん作って精算する。買い目は、発走 12 分前までに発表されたオッズだけで決まる。

```
uv run python "research/地方の予想の作り直し/analysis/a03_ability.py" lgb_win lgb_top3 lgb_top2 --final 2026-12-27   # その日より前の全部で学んだモデルを保存する
uv run python "research/地方の予想の作り直し/analysis/a09_stage2.py" 12 --final 2026-12-27                           # 同じく、買う時刻の予想のモデル
uv run python "research/地方の予想の作り直し/analysis/shadow.py" 2026-12-27                                         # その日の分を記録する（翌朝以後に流す）
uv run python "research/地方の予想の作り直し/analysis/shadow.py" --summary                                          # 未精算の分を精算し直して、成績の表を作り直す
```

- 記録は `reports/地方の予想の作り直し/並行記録/<日>.json`、累計は同じ場所の `成績.md`。
- その日が学びに入っているモデルしか無いときは記録しない（学びに使った日で成績を数えないため）。
- 単勝と複勝は事実表の払戻で精算する。馬単・ワイドは、`a04_extract.py` で払戻の表を作り直したあとに `--summary` で精算される。
- 通知が動いている日は `gate.py` を先に起動するか、通知が終わってから流す。

結果の読み方と結論は `docs/結果のまとめ.md`（数値は `reports/地方の予想の作り直し/` の各文書）。
