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
| ``residual_trainer.py`` | ``ResidualTrainer``: 市場の確率を出発点に、市場の読み違いだけを学ぶ木のモデル |
| ``full_speed.py`` | ``full_speed``: 重い計算の入口で、省電力の絞りを外す |
"""
