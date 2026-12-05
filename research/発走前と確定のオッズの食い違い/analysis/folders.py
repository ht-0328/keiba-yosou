"""この研究が読む・書く場所。"""

from __future__ import annotations

from pathlib import Path

#: keiba-yosou のリポジトリ直下。
PROJECT = Path(__file__).resolve().parents[3]
#: 結果を書く場所（Git 対象外）。
OUT = PROJECT / "reports" / "発走前と確定のオッズの食い違い"
#: 比べる対象のレースの一覧。
TARGETS = OUT / "対象のレース.json"
#: オッズの状態ごとに予想し直した結果の置き場所（``<OUT>/予想/<状態の名前>/<開催日>/<rid>.json``）。
FORECASTS = OUT / "予想"
#: 元DB の写しを置く場所。
COPIES = OUT / "写し"
#: 予想し直すプロセスごとの、スピード指数の写しの置き場所（本番の写しを、同時に動くプロセスで書き合わないため）。
FIGURE_CACHES = OUT / "スピード指数の写し"
#: 予想し直すプロセスごとの、回顧の DB の写しの置き場所（本番の回顧の DB を、同時に動くプロセスで開き合わないため）。
REVIEW_COPIES = OUT / "回顧の写し"
#: 比べた結果の文書。
REPORT = OUT / "比べ.md"
