"""南関東の選んだ形（ここだけに書く。strategy・evaluate・evaluate_final が読む）。"""

from __future__ import annotations

import strategy

MAIN, LATE = 14, 12                                # 買う時刻（発走の何分前に発表されたオッズを使うか）。主と、次
FORM = "all+south"                                 # 先生の形: 全場の共通（種 1〜3）と南関東4場の共通（種 1〜3）の平均
RULE = strategy.Rule()                             # 枠連 期待値 1.2 以上を 5 点まで ＋ 単勝 期待値 1.10 以上の1頭（どちらも当たる確率 1% 以上）。1点 100 円
