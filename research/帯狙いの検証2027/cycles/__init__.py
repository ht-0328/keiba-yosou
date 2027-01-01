"""研究「帯狙いの検証2027」の続きの仮説（docs/04 の台帳）を1つずつ確かめる入口と、その部品。

買い目を決める入力は、発走前に見えたものだけにする（発走前のオッズ・発走前のオッズで作り直した予想・オッズを使わない材料）。確定オッズは精算と診断、過去のレースでの学習にだけ使う。
入口は ``h<台帳の番号>_*.py``（台帳は docs/04、次にすることは docs/05）。

| ファイル | 仕事 |
|---|---|
| ``decision_set.py`` | ``DecisionSet``: 発走前の入力で作った組の表（確定の板・払戻つき）と、馬ごとの発走前の値 |
| ``decision_loader.py`` | ``DecisionLoader``: 保存済みの表から ``DecisionSet`` を作ってとっておく（元DB は読まない） |
| ``production_model_horses.py`` | ``ProductionModelHorses``: 本番のモデルを発走前のオッズで当てた予測（馬ごと） |
| ``relearned_model_horses.py`` | ``RelearnedModelHorses``: 発走前に全部の材料が見えるモデルの予測（馬ごと） |
| ``horse_rows.py`` | ``horse_rows``: ``DecisionSet`` から馬の単位の表を作る |
| ``board_pairs.py`` | ``BoardPairs``・``load_board_pairs``: 発走10分前の3連単の板と確定の板を、組ごとに並べる |
| ``race_day_table.py`` | ``race_day_horses``・``complete_races``: 学習用の表から、確定の単勝の市場と着順の馬の単位の表を作る |
| ``combo_parts.py`` | 組の表からレースを取り出す・当たった組の対数の確率を出す小さな関数 |
| ``conditional_logit.py`` | ``ConditionalLogit``: レースの中で1つが当たる条件付きロジットの当てはめ |
| ``day_bootstrap.py`` | ``day_mean_interval``・``day_ratio_interval``: 開催日を単位に引き直した幅と片側の p 値 |
| ``harville_top3.py`` | ``harville_top3``: 1着の確率から3着以内の確率を出す |
| ``residual_trainer.py`` | ``ResidualTrainer``・``stopping_point``: 市場の確率を出発点に、市場の読み違いだけを学ぶ木のモデル（止めどきをあとから決める学び方も） |
| ``full_speed.py`` | ``full_speed``: 重い計算の入口で、省電力の絞りを外す |
| ``board_buying.py`` | ``settle_races`` など: 板の組に点数を付け、高い順に1レースの上限まで買って見込みと実際を数える |
| ``common_table.py`` | ``common_table``: 長い表と短い表を、両方にある材料だけでつないだ学習用の表 |
| ``signal_families.py`` | ``family_columns``: 材料を、出どころの違う5つの系統（指数・近走・人血統・調教・展開）に分ける |
| ``walk_forward_multipliers.py`` | 入口（H19〜H23 の下ごしらえ）: 全部の材料と系統ごとの倍率を、年ごとに学び直して付ける |
| ``forward_weights.py`` | ``forward_fit``: 年ごとに、その年より前のレースで重みを決めて、その年に当てる |
| ``race_signals.py`` | ``scored_horses``・``race_table``: レースごとの見込みの上積みと実際の上積み |
| ``race_conditions.py`` | ``race_conditions``: オッズを使わないレースの条件（発走前に分かるもの） |
| ``tier_table.py`` | ``tier_masks``・``tier_rows``: レースを点数の高い順に絞った段ごとの表 |
| ``combo_scores.py`` | ``attach_scores``: 馬ごとの点数を、3連単の組の 1〜3着の馬にそろえる |
| ``stacked_score.py`` | ``stack_forward``・``StackedScore``: 系統ごとの倍率を、年ごとの重みで重ねて、馬ごとの確率と点数にする |
| ``stacked_horses.py`` | ``stacked_horses``・``variant_horses``: 重ねた点数を付けた馬の単位の表（着順・人気・条件・期間の名前つき） |
| ``horse_bets.py`` | ``win_row``・``place_row``: 選んだ馬の単勝・複勝を 100円ずつ買った成績と、同じオッズの帯の馬との比べ |
| ``stage_rows.py`` | ``stage_frame``・``winner_gain``: 着順の段（1着・2着・3着）ごとに、その段で選ばれる馬を当てる問題の行 |
| ``ticket_boards.py`` | ``load_board``: 馬連・ワイド・3連複の確定の板を、3連単と同じ形で読む |
| ``frozen_family_models.py`` | ``freeze_year``・``predict_year``: 系統のモデル（1着用・3着以内用）を年ごとに学んで保存し、あとから新しい行に当てる |
| ``catboost_residual_trainer.py`` | ``CatBoostResidualTrainer``: 市場の読み違いを学ぶモデルを、別の木のライブラリ（CatBoost）で作る |
| ``research_period.py`` | ``RESEARCH_LAST_DAY``・``FIX_DAY``・``check_research_dates``・``check_before_fix``: 研究に使ってよい日と封をした期間の決まり。破る行があれば止める |
| ``research_data_audit.py`` | 入口: 研究がとっておいた表に、固定した日より後の行が無いかを点検する |
| ``forward_fingerprint.py`` | 入口: 固定した値（モデルと重み）の指紋（SHA-256）を書く・今のファイルと突き合わせる |
| ``forward_freeze.py`` | 入口: 2027年の仮想運用と封をした期間の評価に使う値（モデル・重み・線）を固定して保存する |
"""
