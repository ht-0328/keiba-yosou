"""券種どうしの食い違い・マイニング予想・除外情報・レースの区分・確定オッズの見立ての部品（H50〜H63）のテスト。架空の値だけを使う。"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from 帯狙いの検証2027.analysis.combo_year import ComboYear
from 帯狙いの検証2027.cycles import exclusion_materials as exclusion
from 帯狙いの検証2027.cycles import mining_materials as mining
from 帯狙いの検証2027.cycles.combo_pool_gaps import dense_board, pool_gaps
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import STAGE_COLUMNS, build_stage_scores
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS
from 帯狙いの検証2027.cycles.h51_cross_pool_gap import implied_shares
from 帯狙いの検証2027.cycles.h52_forecast_value_filter import gap_row, with_values
from 帯狙いの検証2027.cycles.race_cells import CELLS, race_cells
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS
from 帯狙いの検証2027.cycles.trifecta_final_forecast import STAKES, TrifectaFinalForecast

_WIN = np.array([0.5, 0.3, 0.2])


def _three_horses() -> tuple[np.ndarray, np.ndarray]:
    """1〜3番の3頭立ての3連単の全部の組（6組）の馬番と、Harville の式で出した確率。"""
    numbers = np.array(list(itertools.permutations([1, 2, 3])))
    first, second = _WIN[numbers[:, 0] - 1], _WIN[numbers[:, 1] - 1]
    return numbers, first * second / (1.0 - first)


def test_3連単の板を足し合わせると_馬ごとの1着と3着以内の確率になる() -> None:
    numbers, chance = _three_horses()
    empty = np.zeros((6, 3), dtype=np.uint8)
    combos = ComboYear(2026, np.array([202601040101]), np.array([0, 6]), np.array(["2026-01-04"], dtype="datetime64[D]"), 1.0 / chance, np.zeros(6), chance, chance, np.zeros(6),
                       numbers.astype(np.uint8), empty, empty)
    table = implied_shares(combos).set_index("no")
    assert table.loc[[1, 2, 3], "board1"].tolist() == pytest.approx(_WIN.tolist())
    assert table["board3"].tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-5)


def test_板の差は_同じ出来事に付いた2つの確率の比の対数になる() -> None:
    numbers, chance = _three_horses()
    race = np.zeros(6, dtype=np.int64)
    boards = {"単勝": dense_board(np.zeros(3, dtype=np.int64), np.array([[1], [2], [3]]), np.array([0.6, 0.3, 0.1]), 1, ordered=True),
              "馬連": dense_board(race, numbers[:, :2], chance, 1),          # 3連単の板をそのまま足した馬連の板（差は 0）
              "3連複": dense_board(np.zeros(1, dtype=np.int64), np.array([[3, 1, 2]]), np.array([1.0]), 1)}
    gaps = pool_gaps(race, numbers, chance, boards, 1)
    assert gaps["単勝"] == pytest.approx(np.log(np.array([0.6, 0.3, 0.1])[numbers[:, 0] - 1] / _WIN[numbers[:, 0] - 1]))
    assert gaps["馬連"] == pytest.approx(np.zeros(6), abs=1e-12)
    assert gaps["3連複"] == pytest.approx(np.zeros(6), abs=1e-12)


def test_ほかの券種の板に無い組の差は_欠損値になる() -> None:
    numbers, chance = _three_horses()
    race = np.zeros(6, dtype=np.int64)
    gaps = pool_gaps(race, numbers, chance, {"馬単": dense_board(np.zeros(1, dtype=np.int64), np.array([[1, 2]]), np.array([0.4]), 1, ordered=True)}, 1)
    at = (numbers[:, 0] == 1) & (numbers[:, 1] == 2)
    assert np.isfinite(gaps["馬単"][at]).all() and np.isnan(gaps["馬単"][~at]).all()


def test_マイニング予想の時計は秒に直り_順位と差はレースの中で付く() -> None:
    horses = pd.DataFrame({"race_id": ["A"] * 4, "date": pd.Timestamp("2026-01-04"), "no": [1, 2, 3, 4]})
    source = pd.DataFrame({"race_id": ["A"] * 3, "horse_no": [3, 1, 2], "dm_time": [13945, 14010, 0], "dm_plus": [50, 100, 0], "dm_minus": [30, 20, 0], "tm_score": [700, 800, 650]})
    made = mining.mining_materials(horses, source)
    assert made["no"].tolist() == [1, 2, 3, 4]
    assert made["マイニング_タイムの順位"].tolist()[:1] == [2.0] and made["マイニング_タイムの順位"].tolist()[2] == 1.0
    assert made.loc[0, "マイニング_タイムの最良との差"] == pytest.approx(0.65)          # 1分40秒10 と 1分39秒45 の差
    assert np.isnan(made.loc[1, "マイニング_タイムの順位"])          # 時計の予想が 0 の馬は、予想なし
    assert made.loc[0, "マイニング_対戦の順位"] == 1.0
    assert made.loc[3, mining.COLUMNS].isna().all()          # 予想の行が無い馬


def test_マイニング予想の材料は_研究に使ってよい日より後のレースがあれば止まる() -> None:
    horses = pd.DataFrame({"race_id": ["A"], "date": [pd.Timestamp("2027-01-04")], "no": [1]})
    source = pd.DataFrame({"race_id": ["A"], "horse_no": [1], "dm_time": [13945], "dm_plus": [50], "dm_minus": [30], "tm_score": [700]})
    with pytest.raises(ValueError, match="研究に使ってよい最後の日"):
        mining.mining_materials(horses, source)


def test_レースの区分は_先に決めた境目で分かれる() -> None:
    races = pd.DataFrame({"race_id": ["A", "B", "C"], "date": pd.to_datetime(["2026-12-05", "2026-03-01", "2026-08-31"]), "class_order": [0.0, 6.0, 3.0], "出走頭数": [11, 12, 16],
                          "距離": [1300, 1400, 2100], "芝ダ": ["芝", "ダート", "芝"], "馬場状態": ["良", "重", "不良"], "top_q": [0.2499, 0.25, 0.5]})
    cells = race_cells(races)
    assert cells["クラス"].tolist() == ["新馬", "オープン・重賞", "1勝クラス"]
    assert cells["頭数"].tolist() == ["11頭以下", "12〜15頭", "16頭以上"]
    assert cells["距離"].tolist() == ["1300m以下", "1400〜1600m", "2100m以上"]
    assert cells["季節"].tolist() == ["12〜2月", "3〜5月", "6〜8月"]
    assert cells["1番人気の確率"].tolist() == ["0.25未満", "0.25〜0.35", "0.5以上"]
    assert all(set(cells[name]) <= set(names) for name, names in CELLS.items())


def _exclusion_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """馬 X は 1/4 と 2/1 に走り、1/11 は取消。馬 Y は 2/1 が初めての出走。"""
    horses = pd.DataFrame({"race_id": ["R3", "R3"], "date": pd.Timestamp("2026-02-01"), "no": [1, 2]})
    runs = pd.DataFrame({"race_id": ["R1", "R2", "R3", "R3"], "race_date": ["2026-01-04", "2026-01-11", "2026-02-01", "2026-02-01"], "horse_no": [5, 6, 1, 2], "horse_id": ["X", "X", "X", "Y"],
                         "ran": [True, False, True, True]})
    votes = pd.DataFrame({"race_id": ["V0", "V1", "V2", "R3", "V3", "V4", "V5", "V6"], "race_date": ["2026-01-04", "2026-01-10", "2026-01-31", "2026-02-01", "2026-02-07", "2025-11-20", "2026-01-25", "2026-01-18"],
                          "horse_id": ["X", "X", "X", "X", "X", "Y", "Y", "X"], "entry_kind": ["2", "2", "5", "2", "2", "2", "2", "1"]})
    return horses, runs, votes


def test_除外の回数は_前走より後で今回までの_別のレースの除外だけを数える() -> None:
    made = exclusion.exclusion_materials(*_exclusion_tables()).set_index("no")
    # X: 前走（走ったレース）は 1/4。1/4 の除外は前走と同じ日なので数えない。1/10・1/31 は数える。今回のレース自身・今回より後・投票しただけ（区分1）は数えない。
    assert made.loc[1, exclusion.SINCE_LAST] == 2.0
    assert made.loc[1, exclusion.THIS_WEEK] == 1.0
    # Y: 初出走なので、今回より前の 60日間だけを見る（11/20 は 73日前なので入らず、1/25 の 1回。ちょうど 7日前は同じ週に入る）。
    assert made.loc[2, exclusion.SINCE_LAST] == 1.0
    assert made.loc[2, exclusion.THIS_WEEK] == 1.0


def test_除外の材料に_そのレースより後の除外と結果は入らない() -> None:
    horses, runs, votes = _exclusion_tables()
    whole = exclusion.exclusion_materials(horses, runs, votes)
    later = votes[votes["race_date"] <= "2026-02-01"]
    assert whole.equals(exclusion.exclusion_materials(horses, runs, later))


def _final_sample(seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """板のオッズと、確定 = 1.2 × 板^0.95 × 小さい揺れ。返すのは（材料, 板, 確定, 確定の市場の確率）。"""
    rng = np.random.default_rng(seed)
    board = np.exp(rng.uniform(np.log(50.0), np.log(3000.0), 6000))
    final = 1.2 * board**0.95 * np.exp(rng.normal(0.0, 0.1, len(board)))
    return np.column_stack([np.ones(len(board)), np.log(board)]), board, final, 0.725 / final


def test_確定のオッズの見立ては_隠した式を見つける() -> None:
    materials, board, final, chance = _final_sample()
    made = TrifectaFinalForecast.fit(materials, board, final, chance, np.ones(len(board), dtype=bool))
    assert made.weights == pytest.approx([np.log(1.2), 0.95], abs=0.03)
    assert np.abs(np.log(made.odds(materials, board) / final)).mean() < 0.1


def test_式を使わない見立ては_板のオッズのままになる() -> None:
    materials, board, final, chance = _final_sample()
    made = TrifectaFinalForecast.fit(materials, board, final, chance, np.ones(len(board), dtype=bool), use_formula=False)
    assert made.weights is None and np.array_equal(made.odds(materials, board), board)


def test_届く確率は_金額が多いほど高く_いちばん割の良い金額は総当たりと同じになる() -> None:
    materials, board, final, chance = _final_sample()
    made = TrifectaFinalForecast.fit(materials, board, final, chance, np.ones(len(board), dtype=bool))
    forecast = np.array([180.0, 320.0, 900.0])
    reach = np.array([made.reach(forecast, np.full(3, stake)) for stake in STAKES])
    assert (np.diff(reach, axis=0) >= -1e-12).all() and reach.min() >= 0.0 and reach.max() <= 1.0
    stake, ratio = made.best_stake(forecast)
    assert ratio == pytest.approx((reach / STAKES[:, None]).max(axis=0))
    assert stake.tolist() == STAKES[(reach / STAKES[:, None]).argmax(axis=0)].tolist()


def test_期待値は_10分前が1以上の馬だけを残し_見立ての期待値を並べる() -> None:
    frame = pd.DataFrame({"確率": [0.5, 0.2, 0.1], "win10": [2.2, 4.0, 12.0], "ratio": [0.9, 1.5, 0.8]})
    made = with_values(frame)
    assert made["10分前の期待値"].tolist() == pytest.approx([1.1, 1.2])
    assert made["見立ての期待値"].tolist() == pytest.approx([0.99, 0.96])


def test_残した馬と外した馬の差は_それぞれの回収率の差になる() -> None:
    picked = pd.DataFrame({"won": [True, False, False, True], "final_odds": [3.0, 5.0, 4.0, 2.0], "date": pd.to_datetime(["2026-01-04", "2026-01-04", "2026-01-05", "2026-01-05"])})
    row = gap_row(picked, np.array([True, True, False, False]))
    assert (row["残した馬"], row["外した馬"]) == (2, 2)
    assert row["差"] == pytest.approx(3.0 / 2 - 2.0 / 2)


def _stage_inputs() -> pd.DataFrame:
    """2020〜2026年の、6頭立て・年 30レース（2026年は10月から先の 5レースも）。勝ち負けは g_ の先頭の列と t_ の先頭の列で決まる。"""
    rng, rows = np.random.default_rng(11), []
    days = [pd.Timestamp(f"{year}-03-01") + pd.Timedelta(days=7 * (race // 3)) for year in range(2020, 2027) for race in range(30)] + [pd.Timestamp("2026-10-04")] * 5
    for at, day in enumerate(days):
        market = rng.dirichlet(np.full(6, 2.0))
        scores = rng.normal(0.0, 0.5, (6, len(G_COLUMNS) + len(T_COLUMNS)))
        rank = np.argsort(np.argsort(-(np.log(market) + scores[:, 0] + scores[:, len(G_COLUMNS)] + rng.gumbel(size=6)))) + 1
        rows += [{"race_id": f"R{at:04d}", "date": day, "no": slot + 1, "q_final": market[slot], "rank": float(rank[slot]), **dict(zip([*G_COLUMNS, *T_COLUMNS], scores[slot]))} for slot in range(6)]
    return pd.DataFrame(rows).assign(year=lambda part: part["date"].dt.year)


def test_段の点数は_段ごとに重ねる列を差し替えられ_ほかの段は変わらない() -> None:
    frame = _stage_inputs()
    whole = build_stage_scores(frame.copy())
    swapped = build_stage_scores(frame.copy(), only={"s2": [T_COLUMNS[0]]})
    assert whole["date"].min().year == 2021          # 2020年は重みを決めるのにだけ使う
    assert np.array_equal(whole["s1"].to_numpy(), swapped["s1"].to_numpy()) and np.array_equal(whole["s3"].to_numpy(), swapped["s3"].to_numpy())
    # 2着の段は、渡した1列だけの重ね合わせになる（年の中では、その列の定数倍）
    one_year = swapped[swapped["date"].dt.year == 2023].merge(frame[["race_id", "no", T_COLUMNS[0]]], on=["race_id", "no"])
    ratio = (one_year["s2"] / one_year[T_COLUMNS[0]]).to_numpy()
    assert ratio == pytest.approx(np.full(len(ratio), ratio[0]))
    assert list(whole.columns) == ["race_id", "date", "no", *STAGE_COLUMNS]
