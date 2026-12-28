"""学びを移す予想の部品（学び直す区切り・市場の材料の差し替え・購入率の線）を、架空の値で確かめる。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from 地方の予想の作り直し.analysis import a32_transfer as transfer
from 地方の予想の作り直し.analysis import a34_transfer_plans as transfer_plans


def test_学び直す区切りは_年ごとなら1月1日_四半期ごとなら四半期の初日():
    rows = pd.DataFrame({"race_date": ["2024-07-03", "2024-12-30", "2025-02-01", "2026-03-31"]})
    assert transfer.blocks(rows, False) == [("2024-01-01", "2025-01-01"), ("2025-01-01", "2026-01-01"), ("2026-01-01", "2099-01-01")]
    assert transfer.blocks(rows, True) == [("2024-07-01", "2024-10-01"), ("2024-10-01", "2025-01-01"), ("2025-01-01", "2026-01-01"), ("2026-01-01", "2099-01-01")]


def test_区切りの初日より前だけで学ぶので_当てる日は必ず初日以後():
    rows = pd.DataFrame({"race_date": ["2025-05-10", "2025-08-20"]})
    for first, end in transfer.blocks(rows, True):
        inside = rows[(rows["race_date"] >= first) & (rows["race_date"] < end)]
        assert (inside["race_date"] >= first).all()


def test_市場の材料は_買う時刻のオッズか_締め切りの見立てから作る():
    table = pd.DataFrame({"race_id": ["a", "a", "a"], "win": [2.0, 4.0, 4.0], "drift_full": [0.0, np.log(0.5), 0.0]})
    now = transfer.with_market(table, "now")
    assert now["m_prob"].tolist() == pytest.approx([0.5, 0.25, 0.25])
    assert now["m_rank"].tolist() == [1.0, 2.0, 3.0]
    close = transfer.with_market(table, "close")          # 2頭目のオッズが半分（2.0 倍）に下がる見立て
    assert close["m_prob"].tolist() == pytest.approx([0.4, 0.4, 0.2])
    assert close["m_top1"].iloc[0] == pytest.approx(0.4)
    assert close["m_entropy"].iloc[0] == pytest.approx(-(0.4 * np.log(0.4) * 2 + 0.2 * np.log(0.2)))


def test_オッズの動きの見立てが無い馬は_締め切りの市場に入れない():
    table = pd.DataFrame({"race_id": ["a", "a", "a"], "win": [2.0, 2.0, 5.0], "drift_full": [0.0, 0.0, np.nan]})
    close = transfer.with_market(table, "close")
    assert close["m_prob"].iloc[:2].tolist() == pytest.approx([0.5, 0.5])
    assert np.isnan(close["m_prob"].iloc[2])


def test_購入率の線は_作る期間のレースを期待値の高い順に並べた境目():
    build = pd.DataFrame({"race_id": list("aabbccddee"), "pw_tr": [0.5, 0.01, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
                          "ev_tr": [1.0, 9.0, 1.5, 1.2, 1.1, 0.9, 1.3, 1.0, 0.8, 0.7]})
    assert transfer_plans.line_for(build, "tr", 0.4) == pytest.approx(1.3)          # 5 レースの 40% = 2 レース。勝つ確率が下限に届かない馬（期待値 9.0）は数えない
    assert transfer_plans.line_for(build, "tr", 0.2) == pytest.approx(1.5)
