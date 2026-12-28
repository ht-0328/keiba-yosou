"""単勝・複勝・枠連・馬連の売れ方を合わせると、勝つ確率と3着以内の確率が良くなるかを確かめる（続きの研究の 1）。

    python c16_signals.py

- 券種ごとに馬の強さを読み（pools/pool_features.py）、log の足し算で勝つ確率にする。足し算の重みは、当てる年より前の南関東と交流重賞の確定オッズと着順で決める（交流重賞は 3 倍に重く見る）。
- 3着以内（7 頭以下は2着以内）は、合わせた勝つ確率から出した値と、複勝の売れ方から読んだ値の足し算。同じ年までで決める。
- 判定の決まりは docs/交流重賞の続きの研究-先に決めたこと.md。出力は graded/13-売れ方を合わせる.md と data/signals-<時刻>.parquet。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import g_common as g
import g_models as m
from g_common import base, common

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pools"))

import pool_deck  # noqa: E402
import pool_features as pf  # noqa: E402
import odds  # noqa: E402
from c08_board import params_for  # noqa: E402

STAGES = {"単勝だけ": (0,), "複勝・枠連も": (0, 1, 2), "馬連も": (0, 1, 2, 3)}
SOURCES = ("単勝", "複勝", "枠連", "馬連")
MOMENTS = ("14", "12", "確定")
YEARS = range(2020, 2027)
FOCUS, PULL, CHUNK = 3.0, 10.0, 1000
PERIODS = (("作る", "2020-01-01", "2024-07-01"), ("選ぶ", "2024-07-01", g.RESEARCH_END))


def grids(ids: np.ndarray, win: pd.DataFrame, low: pd.DataFrame, bracket: pd.DataFrame, quinella: pd.DataFrame) -> dict[str, np.ndarray]:
    """縦長の4つの表（列は race_id・a・b・odds）を、レースごとの表にする。"""
    pair = ("a", "b")
    return {"win": pool_deck.grid(ids, win, "odds", columns=("a",)), "low": pool_deck.grid(ids, low, "odds", columns=("a",)),
            "bracket": pool_deck.grid(ids, bracket, "odds", pool_deck.FRAMES, pair), "quinella": pool_deck.grid(ids, quinella, "odds", columns=pair)}


def rows_of(ids: np.ndarray, seen: dict[str, np.ndarray]) -> pd.DataFrame:
    """馬ごとの行: log の強さ（単勝）と、ほかの券種との差、複勝の売れ方から読んだ3着以内の確率、答え（won・placed）。"""
    entries = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame", "finish"], filters=[("race_id", "in", list(ids))])
    frames = np.nan_to_num(pool_deck.grid(ids, entries, "frame")).astype(int)
    finish = np.nan_to_num(pool_deck.grid(ids, entries, "finish")).astype(int)
    here = (seen["win"] > 0) & (frames > 0)
    win, low = [np.where(here & (seen[name] > 0), seen[name], np.nan) for name in ("win", "low")]
    board = pf.board(win, low, low, seen["bracket"], seen["quinella"], np.where(here, frames, 0))
    race, horse = np.nonzero(here)
    start = pf.log_at(board.strengths["単勝"], (race, horse))
    out = pd.DataFrame({"race_id": ids[race], "row": race, "horse_no": horse + 1, "paid": board.paid[race], "quinella": board.has_quinella()[race], "win": win[race, horse], "low": low[race, horse]})
    for at, name in enumerate(SOURCES):
        out[f"x{at}"] = start if at == 0 else np.clip(pf.log_at(board.strengths[name], (race, horse)) - start, -2.0, 2.0)
    out["place_strength"] = board.strengths["複勝"][race, horse]
    out["finish"] = finish[race, horse]
    out["won"], out["placed"] = (out["finish"] == 1).astype(float), out["finish"].between(1, out["paid"]).astype(float)
    return out


def final_rows() -> pd.DataFrame:
    """学ぶ側: 南関東と交流重賞の確定オッズ（2019 年〜研究の終わり。使うときに年で切る）。"""
    path = g.DATA / "signals-final.parquet"
    if not g.stale(path, base.DATA / "final-馬連.parquet", Path(__file__)):
        return pd.read_parquet(path)
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    races = races[races["target"].isin([base.SOUTH, base.GRADED]) & (races["date"] >= "2019-01-01") & (races["date"] < g.RESEARCH_END)]
    tables = [pd.read_parquet(base.DATA / f"final-{ticket}.parquet") for ticket in ("単勝", "複勝", "枠連", "馬連")]
    ids = np.array(sorted(set(races["race_id"]) & set(tables[0]["race_id"])))
    parts = [rows_of(ids[at:at + CHUNK], grids(ids[at:at + CHUNK], *tables)) for at in range(0, len(ids), CHUNK)]
    out = pd.concat(parts, ignore_index=True).drop(columns="row").merge(races, on="race_id")
    out.to_parquet(path, index=False)
    return out


def live_rows(moment: str) -> pd.DataFrame:
    """当てる側: 交流重賞の、その時刻に見えていたオッズ。"""
    parts = []
    for period, *_ in PERIODS:
        if moment == "確定":
            tables = [odds.final(ticket, base.GRADED, period) for ticket in ("単勝", "複勝", "枠連", "馬連")]
        else:
            horses, frames, _ = odds.live(base.GRADED, period, int(moment))
            horses = horses.rename(columns={"horse_no": "a"})
            tables = [horses.rename(columns={"win": "odds"}), horses.rename(columns={"place_low": "odds"}), frames, odds.live_quinella(base.GRADED, period, int(moment))]
        ids = np.array(sorted(tables[0]["race_id"].unique()))
        parts.append(rows_of(ids, grids(ids, *tables)).drop(columns="row"))
    out = pd.concat(parts, ignore_index=True)
    return out.merge(pd.concat([odds.races(base.GRADED, period) for period, *_ in PERIODS])[["race_id", "date", "target"]], on="race_id")


def place_from(table: pd.DataFrame, column: str, powers: list[float]) -> np.ndarray:
    """勝つ確率 ``column`` から、複勝の対象に入る確率（年ごとの 2着・3着の指数）。"""
    codes = pd.factorize(table["race_id"])[0]
    out = np.zeros(len(table))
    for at in range(0, codes.max() + 1, CHUNK):
        pick = (codes >= at) & (codes < at + CHUNK)
        race, horse = codes[pick] - at, table["horse_no"].to_numpy(int)[pick] - 1
        strength = np.zeros((race.max() + 1, pf.HORSES))
        strength[race, horse] = table[column].to_numpy()[pick]
        paid = np.full(race.max() + 1, 3)
        paid[race] = table["paid"].to_numpy()[pick]
        power = {"first": 1.0, "second": powers[0], "third": powers[1]}
        out[pick] = pf.market("複勝", strength, np.zeros_like(strength, dtype=int), paid, power)[race, horse]
    return out


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_place(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> np.ndarray:
    start = np.zeros(x.shape[1])
    start[1] = 1.0

    def loss(beta: np.ndarray) -> tuple[float, np.ndarray]:
        p = 1 / (1 + np.exp(-(x @ beta)))
        return -np.sum(weight * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))) + 0.5 * PULL * np.sum((beta - start) ** 2), x.T @ (weight * (p - y)) + PULL * (beta - start)

    return minimize(loss, start, jac=True, method="L-BFGS-B").x


def place_x(table: pd.DataFrame, own: np.ndarray, with_place: bool, powers: list[float]) -> np.ndarray:
    columns = [np.ones(len(table)), logit(own)]
    if with_place:
        columns.append(logit(place_from(table, "place_strength", powers)) - columns[1])
    return np.column_stack(columns)


def one_stage(past: pd.DataFrame, rows: pd.DataFrame, columns: tuple[int, ...], powers: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """（勝つ確率・3着以内の確率・勝つ確率の重み）。"""
    names = [f"x{at}" for at in columns]
    past = past[past["quinella"]] if 3 in columns else past
    single = past[past.groupby("race_id")["won"].transform("sum") == 1]
    weight = np.where(single["target"] == base.GRADED, FOCUS, 1.0)
    beta = m.fit_logit(single[names].to_numpy(float), pd.factorize(single["race_id"])[0], single["won"].to_numpy(), weight, PULL, np.array([1.0] + [0.0] * (len(names) - 1)))
    past = past.assign(p=g.softmax_by(past[names].to_numpy(float) @ beta, pd.factorize(past["race_id"])[0]))
    win = g.softmax_by(rows[names].to_numpy(float) @ beta, pd.factorize(rows["race_id"])[0])
    with_place = len(columns) > 1
    gamma = fit_place(place_x(past, place_from(past, "p", powers), with_place, powers), past["placed"].to_numpy(), np.where(past["target"] == base.GRADED, FOCUS, 1.0))
    placed = 1 / (1 + np.exp(-(place_x(rows, place_from(rows.assign(p=win), "p", powers), with_place, powers) @ gamma)))
    return win, placed, np.concatenate([beta, gamma])


def predict(moment: str, past: pd.DataFrame) -> pd.DataFrame:
    rows = live_rows(moment).sort_values(["race_id", "horse_no"]).reset_index(drop=True)
    rows["win_いま"] = g.softmax_by(rows["x0"].to_numpy(), pd.factorize(rows["race_id"])[0])
    out = []
    for year in YEARS:
        part = rows[rows["date"].str[:4] == str(year)].copy()
        before, powers = past[past["date"] < f"{year}-01-01"], params_for(year)["powers"]
        part["place_いま"] = place_from(part, "win_いま", powers)
        for stage, columns in STAGES.items():
            part[f"win_{stage}"], part[f"place_{stage}"], beta = one_stage(before, part, columns, powers)
            if moment == "14" and year in (2020, 2024, 2026):
                print(year, stage, beta.round(3), flush=True)
        bare = ~part["quinella"]          # 馬連がまだ無いレースは、1つ前の段の値を使う
        for name in ("win", "place"):
            part.loc[bare, f"{name}_馬連も"] = part.loc[bare, f"{name}_複勝・枠連も"]
        out.append(part)
    return pd.concat(out, ignore_index=True)


def gains(table: pd.DataFrame, stage: str) -> tuple[pd.Series, pd.Series]:
    """レースごとの、いまの確率との対数尤度の差（勝ち馬・複勝の対象。複勝は馬ごとの平均）。"""
    winners = table[table["won"] == 1].drop_duplicates("race_id").set_index("race_id")
    win = np.log(winners[f"win_{stage}"]) - np.log(winners["win_いま"])

    def each(column: str) -> pd.Series:
        p = table[column].clip(1e-4, 1 - 1e-4)
        return table["placed"] * np.log(p) + (1 - table["placed"]) * np.log(1 - p)

    return win, (each(f"place_{stage}") - each("place_いま")).groupby(table["race_id"]).mean()


def interval(value: pd.Series) -> tuple[float, float, float]:
    rng = np.random.default_rng(g.SEED)
    means = value.to_numpy()[rng.integers(0, len(value), (4000, len(value)))].mean(axis=1)
    return float(value.mean()), *np.quantile(means, [0.025, 0.975])


def main() -> None:
    common.lower_priority()
    past, lines, passed = final_rows(), [], {}
    for moment in MOMENTS:
        table = predict(moment, past)
        table.to_parquet(g.DATA / f"signals-{moment}.parquet", index=False)
        for period, first, end in PERIODS:
            part = table[table["date"].between(first, end, inclusive="left")]
            known = part.loc[part["quinella"], "race_id"].nunique()
            for stage in STAGES:
                win, place = [interval(one) for one in gains(part, stage)]
                if (moment, period) == ("14", "作る") and place[1] > 0:
                    passed[stage] = place[0]
                lines.append([moment if moment == "確定" else f"K{moment}", period, stage, part["race_id"].nunique(), known, *[f"{mean:+.4f}（{low:+.4f}〜{high:+.4f}）" for mean, low, high in (win, place)]])
    adopted = max(passed, key=passed.get, default=None)          # 決まり: 作る・14 分前で、幅の下が 0 より上
    (g.DATA / "signals-adopted.json").write_text(json.dumps({"3着以内": adopted}, ensure_ascii=False), encoding="utf-8", newline="\n")
    text = ["# 売れ方を合わせて読む確率（続きの研究の 1）", "", "いまの確率（単勝だけから作ったもの）との、対数尤度の差。プラスなら良い。勝ち馬は1レースあたり、3着以内は1頭あたり。括弧は 95% の幅。確定は参考。", "",
            common.table(["時刻", "期間", "合わせるもの", "レース", "うち馬連あり", "勝ち馬の差", "3着以内の差"], lines)]
    g.write(g.OUT / "13-売れ方を合わせる.md", text)
    print("\n".join(text))


if __name__ == "__main__":
    main()
