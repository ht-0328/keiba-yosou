"""ばんえいの本番の部品。これから走る1レースの判断を、決めた方式（banei/evaluate_final.py・並行記録の decide_banei.py）と同じ道すじで作る。

道すじ: 出走の表（確定した過去走＋当日の着順のそろったレース＋このレースの出馬表）→ 材料 → 1段目（四半期ごとのモデル・種4つの平均）
→ 2段目（月ごと）→ 組の表（オッズを使う形と使わない形を混ぜる）→ strategy.decide。

研究の部品との違いは、次の3つだけ（どれも、このプロセスの中だけの差し替え）。
- 材料と1段目の予想は、ファイルに書かずに、このレースの分をその場で作って渡す（n04_ability.load・n06_stage2.scores を差し替える）。
- 組の表は、このレースの分だけを作る。払戻（答え）を引かない（n07_candidates.build を差し替える）。
- 判断は、払戻のあるレースに限らず、このレースに strategy.decide を当てる（backtest.decisions と同じ順: オッズを使う形 → 古いか無ければ、使わない形で印だけ）。

このレースの結果の列は使わない（出馬表の行は、着順・時計・確定オッズを空にして読む）。当日の前のレースは、着順のそろった速報が元DB に届いている分だけを使う。
"""

from __future__ import annotations

import sys
import time

import duckdb
import numpy as np
import pandas as pd

import live_places

FOLDER = live_places.ANALYSIS / "banei"
if str(FOLDER) not in sys.path:
    sys.path.insert(0, str(FOLDER))

import runs  # noqa: E402
import ability  # noqa: E402
import banei_ability  # noqa: E402
import base  # noqa: E402
import candidates  # noqa: E402
import decision  # noqa: E402
import evaluate_final as last  # noqa: E402
import features  # noqa: E402
import money  # noqa: E402
import n04_ability  # noqa: E402
import n06_stage2  # noqa: E402
import n07_candidates  # noqa: E402
import odds  # noqa: E402
import pipeline  # noqa: E402
import sheet_banei  # noqa: E402
import stage2  # noqa: E402
import strategy  # noqa: E402
import table_values  # noqa: E402
from live_race import LiveRace  # noqa: E402
from material import COLUMNS, Material  # noqa: E402

#: 記録に残す値（decide.py が JSON の「部品の記録」に入れる）。
NOTES: dict = {}
TABLE_COLUMNS = ["race_id", "date", "ticket", "a", "b", "c", "p", "odds_hat", "ev", "back"]
#: 発売の有無がまだ読めないとき（発走前のオッズの見出しが届いていない）に、発売があるとみなす券種。ばんえいは枠単を売らない。
USUAL_TICKETS = ("単勝", "複勝", "枠連", "馬連", "馬単", "ワイド", "3連複", "3連単")


def post_minutes(text: pd.Series) -> pd.Series:
    return text.str[:2].astype(int) * 60 + text.str[2:].astype(int)


def runs_table(race: LiveRace) -> pd.DataFrame:
    """材料のもとになる出走の表。このレースは出馬表の行（結果の列は空）、それより前は結果のそろった行。"""
    from ばんえいの予想.banei_runs_repository import BaneiRunsRepository

    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    try:
        con.execute(f"SET threads={runs.THREADS}; SET memory_limit='4GB'")
        repository = BaneiRunsRepository(con)
        past, today, card = repository.confirmed(exclude_rid=race.race_id), repository.finished_on(race.stamp), repository.card(race.race_id)
    finally:
        con.close()
    past = past[past["ymd"] < race.stamp]
    today = today[(today["rid"] != race.race_id) & (post_minutes(today["post"]) < race.post)]          # 過去のレースで確かめるときも、あとのレースの結果を入れない
    NOTES["当日の結果のそろったレース"] = int(today["rid"].nunique())
    return pd.concat([past, today, card], ignore_index=True).sort_values(["date", "race_no", "umaban"], kind="stable").reset_index(drop=True)


def feature_table(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """材料の表と材料の名前（n03_features.make と n04_ability.load を、ファイルを通さずにつないだもの）。"""
    seen = pd.concat([runs.visible(name, base.MAIN_MINUTES) for name in ("作る＋選ぶ", "最後")])
    present = pd.Series(pd.MultiIndex.from_frame(table[["rid", "umaban"]].astype({"umaban": int})).isin(pd.MultiIndex.from_frame(seen[["race_id", "horse_no"]].astype({"horse_no": int}))), index=table.index)
    out, groups = features.build(table, present)
    out["log_share"] = np.log(out["share"].clip(lower=1e-3))
    return out[out["date"] >= ability.FIRST_DAY].reset_index(drop=True), [name for some in groups.values() for name in some]


def quarter_of(day: str) -> str:
    """その日のレースに使うモデルの、学び直しの区切りの初日（1・4・7・10 月の1日。runs.quarters と同じ区切り）。"""
    return f"{day[:4]}-{(int(day[5:7]) - 1) // 3 * 3 + 1:02d}-01"


def first_stage(race: LiveRace, table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """このレースの1段目の予想（種ごとの予想の平均）。モデルは保存してあるものを使う（無ければ、その場で学んで残す）。"""
    first, rows = quarter_of(race.day), table[table["race_id"] == race.race_id]
    missing = [seed for seed in last.SEEDS if not all(banei_ability.model_file(first, seed, kind).exists() for kind in n04_ability.TREES)]
    NOTES["1段目のモデル"] = {"区切りの初日": first, "種": list(last.SEEDS), "その場で学んだ種": missing}
    parts = []
    for seed in last.SEEDS:
        models = banei_ability.models(table, names, first, seed)
        parts.append(rows[["race_id", "horse_no"]].assign(**{kind: model.predict(rows[names]) for kind, model in models.items()}))
    return pd.concat(parts).groupby(["race_id", "horse_no"], as_index=False)[list(stage2.SCORES)].mean()


def warm(day: str) -> None:
    """その日のレースに使う1段目のモデルを、保存してあるか確かめ、無ければ学んで残す（四半期の初めの日だけ、時間がかかる）。朝の準備が呼ぶ。"""
    table, names = n04_ability.load("最後")
    first = quarter_of(day)
    for seed in last.SEEDS:
        banei_ability.models(table, names, first, seed)
    print(f"1段目のモデル: {first} からの区切り・種 {list(last.SEEDS)}", flush=True)


def tickets_on_sale(race_id: str, book: money.Book) -> list[str]:
    """このレースで売っている券種。発売の有無がまだ読めなければ、ふだん売っている券種。"""
    rows = book.sold[book.sold["race_id"] == race_id]
    if rows.empty:
        NOTES["発売の有無"] = "まだ読めない（ふだん売っている券種とみなした）"
        return list(USUAL_TICKETS)
    return [ticket for ticket in base.TICKETS if ticket in set(rows.loc[rows["sold"] == 1, "ticket"])]


class ScoresWithRace:
    """1段目の予想を読む所（n06_stage2.scores）の代わり。保存してある予想に、このレースの予想を足す。

    材料の表に無いレース（過去のレースで確かめるときの、あとのレース）と、同じレースの古い行は除く。
    """

    def __init__(self, original, scores: pd.DataFrame, known: set[str]) -> None:
        self._original, self._scores, self._known = original, scores, known - set(scores["race_id"])

    def __call__(self, seeds: list[int], period: str = "最後") -> pd.DataFrame:
        kept = self._original(seeds, period)
        return pd.concat([kept[kept["race_id"].isin(self._known)], self._scores], ignore_index=True)


class OneRaceTables:
    """組の表を作る所（n07_candidates.build）の代わり。このレースの分だけを、払戻を引かずに作る。"""

    def __init__(self, race: LiveRace, on_sale: list[str]) -> None:
        self._race, self._on_sale = race, on_sale

    def __call__(self, table: pd.DataFrame, minutes: int, period: str = "最後") -> pd.DataFrame:
        horses = table[table["race_id"] == self._race.race_id]
        if len(horses) < strategy.MIN_RUNNERS:
            return pd.DataFrame(columns=TABLE_COLUMNS)
        frames = odds.live(base.BANEI, period, minutes)[1]
        frames = frames[frames["race_id"] == self._race.race_id]
        bracket = dict(zip(zip(frames["a"], frames["b"]), frames["odds"]))
        made = candidates.table_of(horses, self._on_sale, bracket).assign(race_id=self._race.race_id)
        out = candidates.fill_pools(made, {self._race.race_id: candidates.share_of(horses)}, candidates.pool_models()).drop(columns=["h", "heads"])
        out = out.assign(back=np.nan, date=self._race.day)
        return out.astype({"p": "float32", "ev": "float32", "odds_hat": "float32", "a": "int8", "b": "int8", "c": "int8"})


def single_values(table: pd.DataFrame) -> dict[int, float]:
    """馬番 → 単勝の期待値（組の表の値。判断が買う馬を選ぶのに使ったもの）。"""
    single = table[table["ticket"] == "単勝"]
    return {int(number): float(value) for number, value in zip(single["a"], single["ev"]) if pd.notna(value)}


def place_values(race: LiveRace, material: Material, part: pd.DataFrame) -> dict[int, float]:
    """馬番 → 複勝の期待値（通知に出す3着以内率（7頭以下の発売は連対率）× 確定の払戻の見込み）。``part`` は判断に渡した馬の表。

    組の表にある複勝の値は使わない（払戻の見込みが仮の式で、高めに出る）。券種の部品の見込みを使う。
    """
    seen, pairs, _ = odds.live(base.BANEI, "最後", base.MAIN_MINUTES)
    seen, pairs = seen[seen["race_id"] == race.race_id], pairs[pairs["race_id"] == race.race_id]
    frames = dict(zip(part["horse_no"].astype(int), part["waku"].astype(int)))
    chance = table_values.place_chance(material.horses, table_values.field_size(race.race_id, len(material.horses)))
    return table_values.place(chance, seen, pairs if len(pairs) else None, frames, base.BANEI, base.MAIN_MINUTES, race.day)


def no_forecast(race: LiveRace, reason: str) -> Material:
    made = decision.Decision(race.race_id, base.BANEI, {}, [], decision.SKIP, "－", [reason])
    return Material(made, pd.DataFrame(columns=list(COLUMNS)), set())


def decide(race: LiveRace) -> Material:
    NOTES.clear()
    marks = [time.perf_counter()]
    table, names = feature_table(runs_table(race))
    marks.append(time.perf_counter())
    if race.race_id not in set(table["race_id"]):
        return no_forecast(race, "出走の表を作れなかった")
    scores = first_stage(race, table, names)
    marks.append(time.perf_counter())

    book = money.Book.read()
    on_sale = tickets_on_sale(race.race_id, book)
    n04_ability.load = lambda period="最後": (table, names)
    n06_stage2.scores = ScoresWithRace(n06_stage2.scores, scores, set(table["race_id"]))
    n07_candidates.build = OneRaceTables(race, on_sale)
    month = race.day[:7]
    backup = pipeline.blind_backup("最後", last.SEEDS, month)
    forms = pipeline.tables("最後", base.MAIN_MINUTES, last.SEEDS, month)
    marks.append(time.perf_counter())
    NOTES["秒"] = dict(zip(("材料", "1段目", "2段目と組の表"), (round(b - a, 1) for a, b in zip(marks, marks[1:]))))
    NOTES["形"] = last.FORM

    for (horses, pairs), stale in ((forms[last.FORM], False), (backup, True)):
        part = horses[horses["race_id"] == race.race_id]
        whole = pairs[pairs["race_id"] == race.race_id]
        pairs = whole[whole["ticket"].isin(list(strategy.PLAN.tickets))]
        if part.empty or pairs.empty:
            continue
        made = strategy.decide(race.race_id, part, pairs, on_sale, strategy.PLAN, None, stale)
        wrong = decision.problems(made, dict(zip(part["horse_no"].astype(int), part["waku"].astype(int))), on_sale)
        if wrong:
            raise ValueError(f"{race.race_id}: {wrong}")
        NOTES["オッズ"] = "古いか無い（オッズを使わない形で印だけ）" if stale else "買う時刻に届いていた発表"
        material = sheet_banei.material(part, made, set(on_sale))
        if stale:
            return material
        placed = table_values.safely(lambda: place_values(race, material, part), NOTES, table_values.PLACE_NOTE)
        return table_values.attach(material, table_values.safely(lambda: single_values(whole), NOTES, table_values.WIN_NOTE), placed)
    return no_forecast(race, "買う時刻のオッズか独自予想がそろわない")
