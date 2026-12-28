"""南関東: 回収率 112% は、運と「たくさんの形から選んだこと」だけでどこまで説明できるか。当たりを作り直した世界を何度も引いて数える。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s08_best_of_many.py" 14 [世界の数]

- 世界「市場どおり」: 確定オッズの見込みのとおりに当たる（予想に力が無い）。
- 世界「混ぜたとおり」: s07 の混ぜた確率のとおりに当たる（予想の力を、買った組の偏りも含めて測り直したもの）。
- 形: 券種（単勝・枠連・両方）× 確率の下限 × 期待値の線 × 1レースの点数。どの形も1点の額は同じ。購入率が 20% に届かない形は数えない。
- 選び方は3つ: 2つの期間を通していちばん良い形・作るでいちばん良い形（選ぶで数える）・採った形。
単勝と枠連の当たりは、別々に引く（同じレースの2つのつながりは入れない）。
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import s06_expected_vs_real as facts  # noqa: E402
import s07_true_power as power  # noqa: E402

LINES, FLOORS, POINTS = (1.0, 1.05, 1.10, 1.15, 1.20, 1.30, 1.40), (0.01, 0.03, 0.05, 0.08, 0.10), (1, 2, 3, 5, 99)
LEAST_RATE = 0.20


def draw(table: pd.DataFrame, column: str, worlds: int, dice: np.random.Generator) -> np.ndarray:
    """世界 × 組 の「当たったときの確定オッズ、外れは 0」。レースごとに当たりを1つ引く。"""
    race = pd.factorize(table["race_id"])[0]
    chance = table[column].to_numpy(float)
    total = np.concatenate([[0.0], np.cumsum(chance)])
    first = np.flatnonzero(np.r_[True, race[1:] != race[:-1]])
    last = np.r_[first[1:], len(race)]
    out, odds = np.zeros((worlds, len(table)), dtype=np.float32), table["final"].to_numpy(np.float32)
    for world in range(worlds):
        spot = total[first] + dice.random(len(first)) * (total[last] - total[first])
        won = np.clip(np.searchsorted(total, spot, side="right") - 1, first, last - 1)
        out[world, won] = odds[won]
    return out


def forms(pool: pd.DataFrame, races: int) -> dict[str, np.ndarray]:
    """形の名前 → 買う組（pool の行の真偽）。``pool`` は期待値の高い順の番号 rank を条件ごとに付け直して使う。"""
    out = {}
    order = pool.sort_values(["race_id", "ticket", "ev"], ascending=[True, True, False]).index
    single = {}
    for ticket, floor, points in itertools.product(facts.MARKET, FLOORS, POINTS):
        some = pool.loc[order]
        some = some[(some["ticket"] == ticket) & (some["p"] >= floor)]
        single[ticket, floor, points] = pool.index.isin(some.index[some.groupby("race_id").cumcount() < points])
    lines = {line: (pool["ev"] >= line).to_numpy() for line in LINES}
    for ticket, floor, line, points in itertools.product(facts.MARKET, FLOORS, LINES, POINTS):
        out[f"{ticket} 確率{floor:.0%} 線{line:.2f} {points}点"] = single[ticket, floor, points] & lines[line]
    for floor, line, points, own in itertools.product(FLOORS, LINES, POINTS, (1.0, 1.10, 1.20)):
        out[f"両方 確率{floor:.0%} 枠{line:.2f} {points}点・単{own:.2f} 1点"] = (single["枠連", floor, points] & lines[line]) | (single["単勝", floor, 1] & (pool["ev"] >= own).to_numpy())
    return {name: use for name, use in out.items() if pool.loc[use, "race_id"].nunique() >= LEAST_RATE * races}


CHOSEN = "両方 確率1% 枠1.20 5点・単1.10 1点"


def rates(back: np.ndarray, use: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """世界 × 形 の回収率（``rows`` の組だけ）。"""
    member = (use & rows).astype(np.float32)
    return back @ member.T / member.sum(axis=1)


def report(name: str, back: np.ndarray, use: np.ndarray, names: list[str], early: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    at, both = names.index(CHOSEN), np.ones(len(early), dtype=bool)
    whole, made, picked = rates(back, use, both), rates(back, use, early), rates(back, use, ~early)
    best = whole.max(axis=1)
    winner = made.argmax(axis=1)
    after = picked[np.arange(len(picked)), winner]
    line = lambda values: f"平均 {values.mean():.1%}・95% は {np.quantile(values, 0.025):.1%}〜{np.quantile(values, 0.975):.1%}"  # noqa: E731
    print(f"【{name}】採った形: {line(whole[:, at])}｜全部の形のうち通しでいちばん良い形: {line(best)}｜作るで1位の形の、作る: {line(made.max(axis=1))} → 選ぶ: {line(after)}", flush=True)
    return whole[:, at], best


def main() -> None:
    common.lower_priority()
    offset, worlds = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 400
    dice, tables = np.random.default_rng(12), []
    given = facts.options(offset)
    for ticket in facts.MARKET:
        table = power.board(offset, ticket)
        table["mix"], _ = power.mixed(table)
        table = table.drop(columns=["ticket"]).merge(given[given["ticket"] == ticket].drop(columns="ticket"), on=["race_id", "a", "b"], how="left").assign(ticket=ticket)
        tables.append(table)
    races = len(replay.races())
    drawn = {column: [draw(table, column, worlds, dice) for table in tables] for column in ("q", "mix")}
    whole = pd.concat(tables, ignore_index=True)
    keep = ((whole["ev"] >= 1.0) & (whole["p"] >= 0.01)).to_numpy()
    pool = whole[keep].reset_index(drop=True)
    found = forms(pool, races)
    names, use, early = list(found), np.array(list(found.values())), (pool["race_id"].str[:8] < "20250701").to_numpy()
    real = (pool["won"] * pool["final"]).to_numpy(np.float32)[None, :]
    actual = rates(real, use, np.ones(len(pool), dtype=bool))[0]
    at = names.index(CHOSEN)
    print(f"K={offset}: 形 {len(names)}・候補の組 {len(pool):,}・世界 {worlds}｜実際 採った形 {actual[at]:.1%}（{(actual > actual[at]).mean():.0%} の形はこれより上）・いちばん良い形 {actual.max():.1%}（{names[int(actual.argmax())]}）・全部の形の平均 {actual.mean():.1%}", flush=True)
    for title, column in (("市場どおり", "q"), ("混ぜたとおり", "mix")):
        back = np.concatenate(drawn[column], axis=1)[:, keep]
        mine, best = report(title, back, use, names, early)
        print(f"    採った形が実際の {actual[at]:.1%} 以上になる世界 {(mine >= actual[at]).mean():.1%}・どれか1つの形が {actual[at]:.1%} 以上になる世界 {(best >= actual[at]).mean():.1%}・いちばん良い形の上振れ（平均との差） {(best - mine.mean()).mean():+.1%}", flush=True)


if __name__ == "__main__":
    main()
