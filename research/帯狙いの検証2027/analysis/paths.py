"""この研究が読む保存済みの表と、結果を書く場所（定数だけ）。元DB は読まない。"""

from __future__ import annotations

from pathlib import Path

#: リポジトリの ``reports/``（Git 対象外）。
REPORTS = Path(__file__).resolve().parents[3] / "reports"
#: この研究の結果を書く場所（指示書の決まりで、ここにだけ書く）。
OUT = REPORTS / "帯狙い" / "2027検証"
#: 年ごとの組の表を、使う列だけの小さい形でとっておく場所。
CACHE = OUT / "cache"
#: 3連単の全部の組（確定オッズ・払戻・市場の確率・予想の Harville・印と人気）。年ごと。
COMBOS = REPORTS / "複勝以外の回収率100超" / "組の期待値" / "combos"
#: 馬ごとの予想と印（学習に使っていない期間の予測。確定オッズ）。
HORSES = REPORTS / "複勝以外の回収率100超" / "組の期待値" / "marked-2015から.parquet"
#: 馬単の払戻（当たりの組だけ）。
EXACTA_PAYOUT = REPORTS / "複勝以外の回収率100超" / "組の期待値" / "tickets-2015" / "exacta_payout.parquet"
#: 荒れ具合の予想（学習に使っていない期間。1レース × 4券種）。
UPSET = REPORTS / "全レース全券種の買い方" / "配当率" / "upset_walk_forward.parquet"
#: レース単位の条件と払戻（平地の全レース）。
RACE_TABLES = REPORTS / "百万馬券を当てる" / "tables" / "upset_level"
#: 発走10分前の板と、2026年12月までの確定の板・払戻。
LATE = REPORTS / "展開シミュレーション" / "回収率200"
#: 当時の通知が保存した予想（1レース1ファイル）と、通知の記録。
FORECASTS = REPORTS / "今週の予想"
NOTICES = REPORTS / "発走前の通知" / "通知の記録" / "中央"

#: 組の表がある年（2026年は 9月まで）。
FIRST_YEAR, LAST_YEAR = 2015, 2026
