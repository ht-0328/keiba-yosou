"""南関東の、これから走る1レースの判断を、決めた方式と同じ道すじで作る（並行記録の「届いた分の版」= parallel/decide_south.py の decide_arrived と同じ）。

道すじ: オッズを使わない材料（south_materials）→ 買う時刻の表（parallel/south_deck.py の one_race。届いていた発表までの断面）→ オッズの動き（月ごとのモデル）
→ 先生のずれ（south/forecast.py と同じ）→ 盤（south/board.py と同じ）→ 単勝と枠連の値付け（south/pipeline.py の last と同じ）→ south/backtest.py の decisions（strategy.decide と検査）。
決めた方式との違いは3つだけ。
- 期間の全レースの表を作り直さない。判断する1レースの行だけを作り、学び直しの要らないもの（月ごとのモデルと係数）は置いたものを使う（south_models）。
- 結果の列（着順・確定オッズ・払戻）は、どの段にも空で渡す。
- 印の空きを埋める（south_marks）。決めた方式の印は買う組の馬にだけ付くので、使っていない ○▲△△ を、印の無い馬に勝つ確率の高い順に付ける。買い目は変えない。
通知に渡す馬の表には、盤から出した、単勝の狙い馬を選ぶ値（notice/close_value.py。締め切りの見立ての期待値。大井のレースは、今のオッズの期待値）を足す。通知の ◎ と単勝の狙い馬に使うだけで、買い目には使わない。
全頭の表に出す単勝と複勝の期待値（table_values.py）も足す。単勝は、買う馬を選ぶのに使った値付けの値。複勝は同じ作りの値で、買い目には使わない。
オッズの発表が1つも届いていないレースは、市場の見立てから作る予想が作れないので、買い目は出さず、オッズを使わない能力の予想の順に印だけを付ける。
"""

from __future__ import annotations

import contextlib
import dataclasses
import sys
import time

import numpy as np
import pandas as pd

import live_places
import base
import decision
import odds
import a05_snapshots
import a08_deck
import a21_softmax
import a32_transfer
import close_value
import decide_south
import p07_fragments
import south_deck
import south_marks
import south_materials
import south_models
import table_values
from arrival import key_of
from live_race import LiveRace
from material import Material

import ahead  # noqa: E402  ここから下は、decide_south が検索の順番に足した south/ の部品
import backtest  # noqa: E402
import board  # noqa: E402
import candidates  # noqa: E402
import chosen  # noqa: E402
import forecast  # noqa: E402
import frame_value  # noqa: E402
import pipeline  # noqa: E402
import pricing  # noqa: E402
import sheet_south  # noqa: E402
import strategy  # noqa: E402
import teach  # noqa: E402

MINUTES = live_places.MODEL_MINUTES
KEYS = ["race_id", "horse_no"]
NO_ODDS = "オッズの発表が届いていないので見送り（印は、オッズを使わない能力の予想の順）"
NO_PRICE = "買う時刻のオッズから予想を作れないので見送り（印は、オッズを使わない能力の予想の順）"
#: 記録に残す値（使ったモデルのファイル・見送りや代替の理由・段ごとの秒）。decide が埋める。
NOTES: dict = {}


def buy_minutes(race: LiveRace) -> int:
    """買う時刻（発走の何分前か）。断面を読む所（live_odds.LiveOdds）が、形の分の行の古さに足した分から読む。"""
    table = odds._raw("0B41", base.SOUTH, ahead.LAST, f"K{MINUTES}")
    row = table[table["race_id"] == race.race_id]
    return MINUTES - (int(row["minutes_before"].iloc[0]) - race.arrival.minutes_before) if len(row) else live_places.BUY_MINUTES


def deck_of(race: LiveRace, facts: pd.DataFrame, buy: int) -> pd.DataFrame | None:
    """買う時刻の表（1行 = 届いていた発表にオッズのあった1頭）。``facts`` は south_materials.build の行。表にできなければ None。"""
    key = key_of(race.race_id)
    rows = a05_snapshots.with_times(p07_fragments.rows_of(key, list(race.arrival.records)).assign(source=0))
    wanted = a08_deck.BASE + [name for name in a08_deck.CONTEXT if name in facts] + [f"a_{family}" for family in a08_deck.abilities()]
    post = pd.DataFrame({"k": [int(key)], "post": [race.post]})
    return south_deck.one_race(rows, facts[wanted], post, MINUTES, (race.arrival.at, buy))


def moves_of(deck: pd.DataFrame, month: str) -> pd.DataFrame:
    """オッズの動き（south/moves.py の predict と同じ。その月のモデルを当てる）。"""
    models, names = south_models.moves_models(month)
    NOTES["オッズの動きのモデル"] = names
    table = deck.assign(venue_cat=deck["venue_cat"].astype("float32"))
    return deck[KEYS].assign(**{kind: model.predict(table[model.feature_name()]) for kind, model in models.items()})


def teachers(year: str) -> dict[str, object]:
    """その年の先生のモデルのうち、選んだ形が使うもの。その年の名前のファイルがまだ無ければ（年が替わった朝の準備の前）、いちばん新しい年のものを使う。"""
    forms = set(chosen.FORM.split("+"))
    for some in (int(year), decide_south.LATEST):
        found = {name: model for name, model in forecast.saved(some).items() if name.rsplit("-", 1)[0] in forms}
        if found:
            NOTES["先生のモデル"] = [f"{name.rsplit('-', 1)[0]}-{some}-{name.rsplit('-', 1)[1]}" for name in found]
            return found
    raise FileNotFoundError(f"先生のモデルがありません: {teach.MODELS}")


def raw_of(deck: pd.DataFrame, moved: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    """先生のずれ（south/forecast.py の rows・predict と同じ。材料と能力の予想は、ファイルの代わりに ``facts`` から付ける）。"""
    features = (teach.MODELS / "features.txt").read_text(encoding="utf-8").split("\n")
    materials = [name for name in features if name.startswith("f_")]
    table = deck.merge(moved[[*KEYS, "drift_all"]], on=KEYS, how="inner").rename(columns={"drift_all": "drift_full"}).assign(won_full=np.nan)
    keep = ["race_id", "horse_no", "race_date", "year", "ran", "win", "drift_full", "won_full", "won", "win_payout", "venue_cat"]
    table = table[keep].merge(facts[[*KEYS, *materials]], on=KEYS, how="left")
    table[materials] = table[materials].astype("float32")
    for family in a08_deck.abilities():
        name = f"a_{family}"
        table = table.merge(facts[[*KEYS, name]], on=KEYS, how="left")
        table[f"{name}_c"] = table[name] - table.groupby("race_id")[name].transform("mean")
        table[f"{name}_rank"] = table.groupby("race_id")[name].rank(ascending=False, method="first")
    table["venue_cat"] = table["venue_cat"].astype("float32")
    table = a32_transfer.with_market(table[table["win"] > 0].sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True), "close")
    out = table[KEYS].assign(lm=table["m_log_prob"])
    for name, model in teachers(str(table["race_date"].iloc[0])[:4]).items():
        out[name] = model.predict(table[features], raw_score=True, num_threads=4)
    return out


def board_of(race: LiveRace, deck: pd.DataFrame, moved: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """盤（south/board.py の build の、断面を選んだあとと同じ式）。``deck`` は、盤に入れる馬だけにした買う時刻の表。"""
    table = deck.merge(moved, on=KEYS).merge(raw, on=KEYS)
    entries = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame"], filters=[("race_id", "==", race.race_id)]).drop_duplicates(KEYS)
    table = table.merge(entries, on=KEYS, how="left").sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    table["frame_no"] = table["frame_no"].fillna(table["frame"])
    if table.empty:
        return table.assign(p_close=pd.Series(dtype=float), m_close=pd.Series(dtype=float), paid=pd.Series(dtype=float))
    table["p_close"] = a21_softmax.group_softmax(table["lm"].to_numpy(float) + board.forecast(table, chosen.FORM), a21_softmax.race_starts(table["race_id"]))
    table["m_close"] = board.share(np.exp(table["lm"]), table["race_id"])
    table["paid"] = np.nan
    return table[table["frame_no"].notna()].reset_index(drop=True)


def boards(race: LiveRace, deck: pd.DataFrame, moved: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """（盤, オッズが古いときの盤）。盤には、断面が古くない馬だけを入れる。全部の馬の断面が古いレースは、古いときの盤にだけ入れる（必ず見送る）。"""
    old = deck["age"] - MINUTES > base.STALE_MINUTES
    return board_of(race, deck[~old], moved, raw), board_of(race, deck[old] if old.all() else deck.head(0), moved, raw)


def options_of(race: LiveRace, horses: pd.DataFrame) -> pd.DataFrame:
    """単勝と枠連の候補（south/pipeline.py の last と同じ。係数は置いたもの）。``horses`` は盤。"""
    if horses.empty:
        return pd.DataFrame(columns=["race_id", *backtest.OPTION])
    consts, name = south_models.constants()
    NOTES["値付けの係数"] = name
    single = candidates.single_rows(horses, candidates.bracket_strength(horses, MINUTES, ahead.LAST))
    single = pricing.apply(single, "単勝", consts.single)
    return pipeline.joined(single, frames_of(race, horses, consts.frame_weights))


def frames_of(race: LiveRace, horses: pd.DataFrame, weights: dict[str, list[float]]) -> pd.DataFrame:
    """枠連の候補（south/frame_value.py の table の、1レースの分）。枠連の発売が無いか、届いた発表が無ければ空。"""
    empty = pd.DataFrame(columns=["race_id", *backtest.OPTION])
    seen, pairs, _ = odds.live(base.SOUTH, ahead.LAST, MINUTES)
    seen, pairs = seen[seen["race_id"] == race.race_id], pairs[pairs["race_id"] == race.race_id]
    sold = pd.read_parquet(base.DATA / "sold.parquet", filters=[("race_id", "==", race.race_id)])
    if seen.empty or not ((sold["ticket"] == frame_value.TICKET) & (sold["sold"] == 1)).any():
        return empty
    numbers = horses["horse_no"].astype(int)
    close, frames = dict(zip(numbers, horses["p_close"])), dict(zip(numbers, horses["frame_no"].astype(int)))
    found = frame_value.options(close, seen, pairs if len(pairs) else None, frames, MINUTES, horses["race_date"].iloc[0], weights)
    return found.assign(race_id=race.race_id) if len(found) else empty


def without_odds(race: LiveRace, facts: pd.DataFrame, reason: str) -> Material:
    """買い目を出さず、オッズを使わない能力の予想（勝つ見込みの、レースの中の割合）の順に印だけを付ける。"""
    NOTES["見送りの理由"] = reason
    share = facts["a_lgb_win"].clip(lower=1e-9)
    horses = pd.DataFrame({"horse_no": facts["horse_no"].astype(int), "frame": facts["frame_no"].astype(int), "p": share / share.sum(), "market": np.nan, "odds": np.nan, "rank": np.nan})
    made = strategy.skip(race.race_id, horses, backtest.EMPTY, reason)
    sold = pd.read_parquet(base.DATA / "sold.parquet", filters=[("race_id", "==", race.race_id)])
    return sheet_south.material(horses, made, frozenset(sold.loc[sold["sold"] == 1, "ticket"]))


def with_close_value(horses: pd.DataFrame, now: pd.DataFrame, race_id: str = "") -> pd.DataFrame:
    """判断に渡した馬の表に、単勝の狙い馬を選ぶ値（そのレースの決まりの値。大井は今のオッズの期待値、ほかは締め切りの見立ての期待値）を足す。

    ``now`` は盤（断面が古くない馬だけ）。盤に無い馬（オッズが古いレースの馬）は空。
    """
    value = close_value.values(now["p_close"], now["win"], now["drift_all"], close_value.rule_of(base.SOUTH, race_id))
    found = dict(zip(now["horse_no"].astype(int), value))
    return horses.assign(**{close_value.COLUMN: horses["horse_no"].astype(int).map(found).astype(float)})


def single_values(options: pd.DataFrame) -> dict[int, float]:
    """馬番 → 単勝の期待値（値付けの値。判断が買う馬を選ぶのに使ったもの）。"""
    single = options[options["ticket"] == "単勝"]
    return {int(number): float(value) for number, value in zip(single["a"], single["ev"]) if pd.notna(value)}


def place_values(race: LiveRace, material: Material, now: pd.DataFrame) -> dict[int, float]:
    """馬番 → 複勝の期待値（通知に出す3着以内率（7頭以下の発売は連対率）× 確定の払戻の見込み）。``now`` は盤。"""
    seen, pairs, _ = odds.live(base.SOUTH, ahead.LAST, MINUTES)
    seen, pairs = seen[seen["race_id"] == race.race_id], pairs[pairs["race_id"] == race.race_id]
    frames = dict(zip(now["horse_no"].astype(int), now["frame_no"].astype(int)))
    chance = table_values.place_chance(material.horses, table_values.field_size(race.race_id, len(material.horses)))
    return table_values.place(chance, seen, pairs if len(pairs) else None, frames, base.SOUTH, MINUTES, now["race_date"].iloc[0])


def timed(name: str, started: float) -> float:
    NOTES.setdefault("秒", {})[name] = round(time.perf_counter() - started, 1)
    return time.perf_counter()


def decide(race: LiveRace) -> Material:
    """1レースの判断と、通知に載せる馬ごとの値。"""
    NOTES.clear()
    at = time.perf_counter()
    facts, NOTES["能力のモデル"], NOTES["届いていた前のレースの結果"] = south_materials.build(race)
    NOTES["前の日までの事実表"] = south_materials.past_file(race.day).name
    at = timed("材料", at)
    if race.arrival is None:
        return without_odds(race, facts, NO_ODDS)
    buy = buy_minutes(race)
    NOTES["買う時刻（分前）"], NOTES["発表（発走の何分前）"] = buy, race.arrival.minutes_before
    with contextlib.redirect_stdout(sys.stderr):
        deck = deck_of(race, facts, buy)
        if deck is None:
            return without_odds(race, facts, NO_ODDS)
        moved = moves_of(deck, race.day[:7])
        at = timed("オッズの動き", at)
        now, old = boards(race, deck, moved, raw_of(deck, moved, facts))
        at = timed("先生と盤", at)
        options = options_of(race, now)
        at = timed("値付け", at)
        races = pipeline.races_of(ahead.LAST)
        given = backtest.inputs(now, options, races[races["race_id"] == race.race_id], old)
        made, missing = backtest.decisions(given, races[races["race_id"] == race.race_id], decide_south.rule_at(MINUTES, pd.Series(dtype=float)))
    timed("判断", at)
    if missing or not made:
        return without_odds(race, facts, NO_PRICE)
    if made[0].kind != decision.NORMAL:
        NOTES["見送りの理由"] = made[0].reasons[0]
    horses = with_close_value(given.horses[race.race_id], now, race.race_id)
    shown = dataclasses.replace(made[0], marks=south_marks.filled(made[0].marks, horses))
    material = sheet_south.material(horses, shown, given.sold.get(race.race_id, frozenset()))
    with contextlib.redirect_stdout(sys.stderr):
        placed = table_values.safely(lambda: place_values(race, material, now), NOTES, table_values.PLACE_NOTE)
    return table_values.attach(material, table_values.safely(lambda: single_values(options), NOTES, table_values.WIN_NOTE), placed)


def warm(day: str) -> None:
    """朝の準備（warm.py）から呼ぶ下ごしらえ: その月のオッズの動きのモデル・値付けの係数と、前の日までの事実表の写しを先に作る（south_warm.py と同じ）。

    置いてなければ、発走前の判断が自分で作る（その日の最初のレースだけ遅くなる）。
    """
    for name, value in south_models.warm(day).items():
        print(f"{name}: {value}", flush=True)
    print(f"前の日までの事実表: {south_materials.past_file(day).name}", flush=True)
