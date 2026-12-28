"""ファイナルの1〜3着の予想（この研究の本命の作り）: 足し算の形を2通り学び、点数を平均する。

1. 移して直す: 高知の全レース（ファイナルでないレースも）で学んだ係数を出発点に、ファイナルのレースだけで少し直す（縮め 2000）。
2. ファイナルだけ: 0 から、ファイナルのレースだけで学ぶ（縮め 1000）。
どちらも、学ぶのは当てる日の区切り（年の初日と、最後の評価の初日）より前のレースだけ。縮め方は 2019 年の確かめで決めた近くの値。
学ぶ側の市場の値は、買う時刻のオッズが残っているファイナルはその値、無いレースは確定オッズ。
"""

from __future__ import annotations

import here
import linear_model
import numpy as np
import odds
import pandas as pd

import k04_models as shared
import market

PRIOR_RIDGE, MOVED_RIDGE, OWN_RIDGE, MARKET_RIDGE = 300.0, 2000.0, 1000.0, 30.0
STARTS = [f"{year}-01-01" for year in range(2020, 2027)] + [here.FINAL_FROM]
BRACKET = "z_x_bracket"


def with_bracket(rows: pd.DataFrame, strength: pd.DataFrame) -> pd.DataFrame:
    """枠連から読んだ勝つ確率が、単勝より高い分（レースの中の平均との差）。無ければ 0。"""
    out = rows.merge(strength[["race_id", "horse_no", "gap"]], on=["race_id", "horse_no"], how="left")
    gap = out["gap"].fillna(0.0)
    out[BRACKET] = gap - gap.groupby(out["race_id"]).transform("mean")
    return out.drop(columns="gap")


def bracket_gap(runners: pd.DataFrame) -> pd.DataFrame:
    return runners.assign(gap=np.log(runners["bracket"].clip(1e-5)) - np.log(runners["share"]))


def early_brackets() -> pd.DataFrame:
    """2019 年のファイナルの、確定の枠連から読んだ勝つ確率。"""
    entries = odds.entries(here.TARGET, "前")
    frames = odds.final("枠連", here.TARGET, "前")
    horses = entries[(entries["final_win"] > 0) & entries["race_id"].isin(set(frames["race_id"])) & entries["abnormal"].isin(["0", "4"])]
    horses = horses.rename(columns={"final_win": "win"})[["race_id", "horse_no", "win", "frame"]].sort_values(["race_id", "horse_no"]).reset_index(drop=True)
    return bracket_gap(market.with_bracket(horses, frames[["race_id", "a", "b", "odds"]]))


class Data:
    """学ぶ側（高知の全レース）と、時刻ごとの当てる側（ファイナル）の表。"""

    def __init__(self, minutes: tuple[int, ...], period: str = "作る＋選ぶ", table_end: str = here.FINAL_FROM) -> None:
        """``period`` が「最後」のときは、作る＋選ぶ（学ぶ側）に、最後の期間（買う時刻のオッズのあるレースだけ。確定オッズは使わない）を足す。"""
        table = pd.read_parquet(here.table_file(table_end), columns=linear_model.needed())
        usable = table[(table["win_odds"] > 0) & table["ran"].astype(bool)]
        self.learn = with_bracket(linear_model.prepared(market.market_columns(usable, "win_odds")), early_brackets())
        self.applied = {}
        for k in minutes:
            parts = [("作る＋選ぶ", True), ("最後", False)] if period == "最後" else [(period, True)]
            self.applied[k] = pd.concat([with_bracket(linear_model.prepared(market.finals(table, k, name, allow)), bracket_gap(market.runner_odds(k, name, allow))) for name, allow in parts], ignore_index=True)
        self.period = period
        self._priors: dict[tuple, linear_model.LinearModel] = {}

    def prior(self, end: str, names: list[str]) -> linear_model.LinearModel:
        """高知の全レース（確定オッズ）で学んだ係数。買う時刻によらないので、1回だけ学ぶ。"""
        key = (end, tuple(names))
        if key not in self._priors:
            self._priors[key] = linear_model.LinearModel.fit(self.learn[self.learn["race_date"] < end], names, PRIOR_RIDGE)
        return self._priors[key]

    def finals(self, k: int) -> pd.DataFrame:
        """学ぶ側のファイナル: 作る期間より前は確定オッズ、後は時刻 k のオッズの行（結果の出ている馬だけ）。"""
        rows = self.applied[k]
        early = self.learn[self.learn["is_target"] & ~self.learn["race_id"].isin(set(rows["race_id"]))]
        return pd.concat([early, rows[rows["finish"].notna()]], ignore_index=True)


def fit(data: Data, k: int, end: str, names: list[str], bracket: bool = False) -> list[linear_model.LinearModel]:
    """``end`` より前だけで学んだ2つのモデル。"""
    finals = data.finals(k)
    finals = finals[finals["race_date"] < end]
    prior = data.prior(end, names)
    if bracket:
        names = [*names, BRACKET]
        scale = np.append(prior.scale, max(finals.loc[finals[BRACKET] != 0, BRACKET].std(), 1e-6))
        prior = linear_model.LinearModel(names, scale, {stage: np.append(beta, 0.0) for stage, beta in prior.betas.items()})
    own = linear_model.LinearModel(names, prior.scale, {stage: np.append(1.0, np.zeros(len(names))) for stage in (1, 2)})
    return [linear_model.LinearModel.fit(finals, names, ridge, start=start) for ridge, start in ((MOVED_RIDGE, prior), (OWN_RIDGE, own))]


def market_only(data: Data, k: int) -> pd.DataFrame:
    """比べる相手: 材料を使わず、市場の確率の効き方（1着・2着・3着の λ と、1番人気・大穴のくせ）だけをファイナルで学んだもの。"""
    names, rows, parts = linear_model.columns([]), data.applied[k], []
    finals = data.finals(k)
    for start, end in zip(STARTS[:-1], [*STARTS[1:-1], "2099-01-01"]):
        now = rows[(rows["race_date"] >= start) & (rows["race_date"] < end)]
        parts.append(linear_model.LinearModel.fit(finals[finals["race_date"] < start], names, MARKET_RIDGE).scores(now))
    return pd.concat(parts, ignore_index=True)


def scores(models: list[linear_model.LinearModel], rows: pd.DataFrame) -> pd.DataFrame:
    parts = [model.scores(rows).set_index(["race_id", "horse_no"]) for model in models]
    return (sum(parts) / len(parts)).reset_index()


def walk(data: Data, names: list[str], bracket: bool = False, starts: list[str] | None = None) -> tuple[dict[int, pd.DataFrame], dict[tuple[int, str], list[linear_model.LinearModel]]]:
    """区切りごとに学び直して、全ファイナルの点数を作る。"""
    starts = starts or STARTS[:-1]
    out, kept = {}, {}
    for k, rows in data.applied.items():
        parts = []
        for start, end in zip(starts, [*starts[1:], "2099-01-01"]):
            now = rows[(rows["race_date"] >= start) & (rows["race_date"] < end)]
            if now.empty:
                continue
            kept[k, start] = fit(data, k, start, names, bracket)
            parts.append(scores(kept[k, start], now))
        out[k] = pd.concat(parts, ignore_index=True)
    return out, kept
