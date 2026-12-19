"""重賞専用モデルの学習・予測の時点と点数制限。すべて架空。"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 重賞の買い方.analysis.graded_portfolio import baseline, choose, summary, supplement
from 重賞の買い方.analysis.graded_strength import FEATURES, features, predict
from 重賞の買い方.specialist import fit_before
from 重賞の買い方.specialist_forecast import entries


def _races():
    return pd.DataFrame(
        [
            {
                "race_id": f"{year}010105010101",
                "horse_id": str(n),
                "horse_no": n,
                "grade_code": "A",
                "ran": True,
                "race_date": f"{year}-01-01",
                "field_size": 5,
                "surface": "芝",
                "venue": "東京",
                "distance_m": 1600,
                "win_odds": n + 1.0,
                "finish": (n + year) % 5 + 1,
                "style": "先行" if n < 3 else "差し",
                "last3f_rank": n,
            }
            for year in range(2017, 2022)
            for n in range(1, 6)
        ]
    )


def _data(races):
    targets = races.assign(day=pd.to_datetime(races.race_date), grade=races.grade_code)
    with duckdb.connect(":memory:") as con:
        con.register("facts", races)
        return features(con, targets)


def test_当日の結果も将来の結果も学習と予測に混ざらない():
    races = _races()
    x = _data(races)
    races.loc[races.race_date >= "2020-01-01", ["finish", "last3f_rank", "style"]] = [5, 5, "逃げ"]
    changed = _data(races)
    models = fit_before(x, 2020)
    assert models == fit_before(changed, 2020)
    day = x.day.dt.year == 2020
    pd.testing.assert_frame_equal(x.loc[day, list(FEATURES)], changed.loc[day, list(FEATURES)])
    scored = predict(x[day], models)
    assert np.allclose(scored.starts, 3)
    assert scored.win.sum() == pytest.approx(1.0)
    assert scored.place.sum() == pytest.approx(3.0)
    assert scored.rivals.max() > 0


def test_買い目は組の期待値順に上限までで_届かなくても1点():
    pool = pd.DataFrame(
        {
            "race_id": ["20240101a"] * 3 + ["20240102b"],
            "kind": "馬連",
            "combo": ["0102", "0103", "0104", "0102"],
            "p2": [0.1, 0.12, 0.15, 0.09],
            "odds": 10.0,
            "floor": 0.01,
            "paid": [0, 0, 1000, 0],
        }
    )
    bets = choose(pool, 2, ("馬連",), 2)
    assert list(bets.combo) == ["0104", "0103", "0102"]
    assert summary(bets)["回収率"] == pytest.approx(1000 / 300)
    assert choose(pool.assign(paid=0), 2, ("馬連",), 2).combo.equals(bets.combo)


def test_現行案は通常の組がなければ専用の3連複1点():
    pool = pd.DataFrame(
        {
            "race_id": ["a", "a", "b", "b"],
            "kind": ["3連単", "3連複", "3連複", "3連複"],
            "combo": ["010203", "010203", "010204", "010205"],
            "p0": [0.11, 0.07, 0.08, 0.07],
            "floor": 0.005,
            "odds": 10.0,
            "fallback_score": [0.0, 1.0, 1.0, 1.1],
        }
    )
    got = baseline(pool)
    assert list(got.combo) == ["010203", "010205"] and list(got.stake) == [100, 200]


def test_学習期間中と発走後の予想では比較用の買い目を作らない():
    forecast = {
        "header": {"日付": "2026-01-05", "発走": "15:30", "クラス": "G1", "競馬場": "中山"},
        "timing": "当日",
        "made_at": "2026-01-05T15:31:00",
    }
    with pytest.raises(ValueError, match="学習最終日"):
        entries(forecast, "2026-01-05")
    with pytest.raises(ValueError, match="発走後"):
        entries(forecast, "2026-01-01")


def test_補完は通常の組がないレースだけで5券種を通して1点():
    pool = pd.DataFrame(
        {
            "race_id": ["a", "a", "b", "b", "c"],
            "kind": ["3連単", "単勝", "馬連", "3連複", "単勝"],
            "combo": ["010203", "02", "0102", "010205", "04"],
            "p0": [0.11, 0.07, 0.08, 0.07, 0.1],
            "p2": [0.15, 0.18, 0.14, 0.11, 0.05],
            "floor": 0.005,
            "odds": 10.0,
        }
    )
    bets = supplement(pool)
    assert list(bets.combo) == ["010203", "0102", "04"]
    assert list(bets.extra) == [False, True, True]
    assert list(bets.stake) == [100, 100, 100]
