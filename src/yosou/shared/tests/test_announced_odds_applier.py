"""AnnouncedOddsApplier（予測に使う単勝オッズを出走の行に反映する）のテスト。値は架空。"""

from __future__ import annotations

import pandas as pd

from ..dataset.announced_odds_applier import AnnouncedOddsApplier


def test_渡された馬はその値にし_渡されなかった馬に元の値を残さない() -> None:
    # 終わったレースの出走の行には確定オッズが入っている。締め切り前のオッズを 1番だけ渡す
    entries = pd.DataFrame({"horse_no": [1, 2, 3], "win_odds": [5.0, 9.0, 20.0]}, index=[10, 11, 12])
    applied = AnnouncedOddsApplier().apply(entries, {1: 4.0})
    assert applied["win_odds"].iloc[0] == 4.0 and applied["win_odds"].iloc[1:].isna().all()
    assert list(applied.index) == [10, 11, 12] and list(entries["win_odds"]) == [5.0, 9.0, 20.0]      # 元の表は変えない


def test_何も渡されなければ_出走の行の値のまま() -> None:
    entries = pd.DataFrame({"horse_no": [1, 2], "win_odds": [5.0, 9.0]})
    assert AnnouncedOddsApplier().apply(entries, None) is entries and AnnouncedOddsApplier().apply(entries, {}) is entries
