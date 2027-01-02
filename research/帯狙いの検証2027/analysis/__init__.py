"""研究「帯狙いの検証2027」の部品。

| ファイル | 仕事 |
|---|---|
| ``paths.py`` | 読む保存済みの表と、結果を書く場所（定数だけ） |
| ``obi_rules.py`` | 帯の線・予算・期間・買い方の定数と、帯に要る金額の式 ``obi_stake`` |
| ``combo_year.py`` | ``ComboYear``: 1年ぶんの3連単の全部の組（使う列だけの配列） |
| ``combo_year_cache.py`` | ``ComboYearCache``: 組の表（parquet）を小さい形（npz）にとっておいて読む |
| ``blend_fitter.py`` | ``BlendFitter``: 合わせた確率の重みを1年ぶんから推定する。``blend_probability``: 重みから組の確率を作る |
| ``blend_weights.py`` | ``BlendWeights``: 評価する年に使う重み（前の3年の平均） |
| ``race_table.py`` | ``RaceTable``: レース単位の表（印・◎ の期待値・荒れ具合の予想・馬単の払戻） |
| ``race_bets.py`` | ``RaceBets``: 1レースの買い目（3連単の組と金額、ほかの券の投資と払戻） |
| ``efficiency_picker.py`` | ``EfficiencyPicker``: 帯の効率の順に、帯に要る金額で1レースの上限まで買う（市・予・合・合2） |
| ``flat_big_picker.py`` | ``FlatBigPicker``: 既存の帯狙いの一律（律）を写す |
| ``old_obi_picker.py`` | ``OldObiPicker``: 既存の帯狙いの全部帯（甲）を写す |
| ``mark_picker.py`` | ``MarkPicker``: 今の通知の ◎ の買い目の形を写す（現・注） |
| ``race_result.py`` | ``settle``: 1レースの買い目を確定の払戻で精算する |
| ``candidate_builder.py`` | ``CandidateBuilder``: 1年の全レースに、比べる買い方を全部当てて精算する |
| ``day_budget.py`` | ``within_day_budget``: 1日の上限の中で、レース番号の順に買う |
| ``result_summary.py`` | ``ResultSummary``: 買ったレースの並びから、成績を1行にまとめる |
| ``comparison_report.py`` | ``ComparisonReport``: 線を決める期間で線を決め、年ごと・期間ごとの成績を並べる |
| ``calibration_cells.py`` | ``CalibrationCells``: 組の確率が当たりと合うかを、オッズの帯 × 期待値の帯ごとに数える |
| ``fact_tables.py`` | ``FactTables``: 百万馬券の条件・選別・上位3頭の拾い方・人気薄と危険な人気馬 |
| ``top_combo_hits.py`` | ``TopComboHits``: 組の確率の上位 N組に当たりが入った割合 |
| ``position_accuracy.py`` | ``PositionAccuracy``: 3連単の着順（1着・2着・3着）ごとの予想の当たり方 |
| ``miss_classifier.py`` | ``MissClassifier``: 帯に届きえたレースの取りこぼしを、選外・上位3頭の不足・組み合わせ漏れ・着順違い・配分不足に分ける |
| ``pre_race_combos.py`` | ``PreRaceCombos``: 発走10分前の板と当時の予想から、発走前の期間の組の表を作る |
| ``virtual_replay.py`` | ``VirtualReplay``: 発走前の期間に、仮想運用と同じ決まりを当てて精算する |
| ``notice_tickets.py`` | ``NoticeTickets``: 通知の記録の3連単の買い目を、当たりの組と比べて分類する |
"""
