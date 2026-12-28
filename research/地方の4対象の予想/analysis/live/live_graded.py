"""交流重賞の本番の部品。発走前の1レースに、決めた方式（複勝1点。graded/strategy.py）を当てる。live/decide.py が呼ぶ。

並行記録（parallel/decide_graded.py）と同じ道すじを、これから走る1レースに当てる:
  過去走の能力の数字（朝の準備が作った history-最後.parquet。前の日まで）＋出馬表の行（速報を重ねる）
  → 材料（graded/c03_features.build）→ 専用の能力の予想（その年より前で学んだモデル。置いてあるものを使う）
  → 買う時刻に見えている表（graded/g_cards.cards。届いている発表のオッズ・発売の有無）→ strategy.decide → 通知の材料。
- 結果の列（着順・確定オッズ・払戻）は、判断するレースについて使わない。過去のレースで確かめるときも、その日より前の過去走と、出馬表の行だけで作る。
- 交流重賞は、必ず買い目を出す。オッズが無い・古いときは、専用の予想で選ぶ代替の買い目になる（strategy.py の決まり）。
- 発走前に書くのは、その年のモデル（live/交流重賞/models/）と、年が替わったときの係数（graded/data/params-<年>.json。研究の部品が作る）だけ。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial

import pandas as pd

import graded_places  # noqa: F401
import c03_features
import decision
import g_cards
import g_common as g
import graded_entry
import graded_news
import graded_ratings
import live_places
import sheet_graded
import strategy
import today_card
from g_card import Card
from graded_model import YearModel
from live_race import LiveRace
from material import Material

#: 記録に残す値（decide が、そのレースの分で埋める）。
NOTES: dict = {}
HISTORY = "history-最後.parquet"


def history_before(race: LiveRace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """（その日より前の、能力の数字の付いた過去走〔中央と地方。日付の順〕, そのレースの記録の行）。朝の準備（c02_ratings.py 最後）が作った表から読む。

    そのレースの記録の行は、過去のレースで確かめるときだけ返す（発表された馬体重が元DB に残っていないレースの、馬体重を補うため）。本番では空。
    """
    table = pd.read_parquet(g.DATA / HISTORY)
    recorded = table[table["race_id"] == race.race_id] if race.replay else table.iloc[:0]
    return table[table["race_date"] < race.day].reset_index(drop=True), recorded


def with_recorded_weights(rows: pd.DataFrame, recorded: pd.DataFrame) -> pd.DataFrame:
    """馬体重の速報が1頭も無いとき、記録の行の馬体重と増減（発走前に発表された値）で補う。過去のレースで確かめるときだけ使う。"""
    if rows["body_weight"].notna().any() or recorded.empty:
        return rows
    known = recorded.drop_duplicates("horse_no").set_index("horse_no")
    return rows.assign(body_weight=rows["horse_no"].map(known["body_weight"]).astype(float), weight_change=rows["horse_no"].map(known["weight_change"]).astype(float))


def own_forecast(race: LiveRace, history: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """そのレースの専用の能力の予想（race_id・horse_no・p_own ほか）。"""
    features = c03_features.build(pd.concat([history, graded_ratings.attach(history, rows)], ignore_index=True))
    part = features[features["race_id"] == race.race_id]
    if part.empty:
        raise ValueError(f"{race.race_id}: 材料の表に入らない（ダートの上のクラスのレースと見なされていない）")
    model = YearModel.ready(features, int(race.race_id[:4]))
    NOTES["モデル"] = {"置き場": model.folder.name, "今回学んだ": model.fitted, "材料の数": len(model.names)}
    return model.predict(part)


def prepare(day: str) -> dict:
    """朝の準備から呼べる下ごしらえ（呼ばなくても、発走前の判断は同じ答えになる。初めての年のレースが、その分だけ遅くなるだけ）。

    その年のモデルを学んで置き（置いてあれば読むだけ）、その年の係数（graded/data/params-<年>.json。研究の部品が作る）を用意する。返すのは、記録に残す値。
    """
    from c08_board import params_for

    table = pd.read_parquet(g.DATA / HISTORY)
    history = table[table["race_date"] < day].reset_index(drop=True)
    model = YearModel.ready(c03_features.build(history), int(day[:4]))
    params_for(int(day[:4]))
    return {"過去走の表の最終日": str(history["race_date"].max()), "モデル": model.folder.name, "今回学んだ": model.fitted}


def ability_with(saved: Callable[[str], pd.DataFrame], own: pd.DataFrame, tag: str = "") -> pd.DataFrame:
    """保存済みの専用の予想の表の、このレースの行を、今作った予想に置き換えたもの（g_cards.cards が読む列だけ）。"""
    keep = ["race_id", "horse_no", "p_own"]
    table = saved(tag)
    return pd.concat([table.loc[~table["race_id"].isin(set(own["race_id"])), keep], own[keep]], ignore_index=True)


def sold_with(saved: Callable[[], dict[str, tuple[str, ...]]], race_id: str) -> dict[str, tuple[str, ...]]:
    """発売している券種の表。このレースの発売の情報がまだ無ければ、必ず売る券種（単勝・複勝）を見込む。"""
    sold = saved()
    NOTES["発売の情報"] = "発売の表" if sold.get(race_id) else "まだ無いので、必ず売る券種（単勝・複勝）を見込んだ"
    return sold if sold.get(race_id) else sold | {race_id: today_card.PLANNED}


def card_of(race: LiveRace, own: pd.DataFrame) -> tuple[Card, str]:
    """買う時刻に見えている表と、断面の様子（あり・古い・なし）。研究の部品（g_cards.cards）に、このレースの専用の予想と、発売の見込みを足して作る。"""
    ability, sold_map = g_cards.ability, g_cards.sold_map
    g_cards.ability, g_cards.sold_map = partial(ability_with, ability, own), partial(sold_with, sold_map, race.race_id)
    try:
        cards, states = g_cards.cards(str(live_places.MODEL_MINUTES), ("最後",))
    finally:
        g_cards.ability, g_cards.sold_map = ability, sold_map
    if race.race_id not in cards:
        raise ValueError(f"{race.race_id}: 出走馬の表が無い")
    return cards[race.race_id], str(states.loc[states["race_id"] == race.race_id, "state"].iloc[0])


def without(card: Card, scratched: tuple[int, ...]) -> Card:
    """速報で出走しなくなった馬を、表から除く。"""
    return replace(card, horses=card.horses[~card.horses["horse_no"].isin(scratched)].reset_index(drop=True))


def decide(race: LiveRace) -> Material:
    NOTES.clear()
    started = time.perf_counter()
    (history, recorded), news = history_before(race), graded_news.read(race.race_id)
    rows = with_recorded_weights(graded_entry.rows(race.race_id, news), recorded)
    NOTES.update({"過去走の表の最終日": str(history["race_date"].max()), "出走馬": len(rows), "馬体重の発表のある馬": int(rows["body_weight"].notna().sum()), "馬場状態": str(rows["condition_code"].iloc[0]),
                  "出走しなくなった馬": list(news.scratched), "騎手変更": len(news.jockeys), "速報を読めなかった理由": news.problem})
    read = time.perf_counter()
    own = own_forecast(race, history, rows)
    forecast = time.perf_counter()
    card, state = card_of(race, own)
    card = without(card, news.scratched)
    made = strategy.decide(card)
    wrong = decision.problems(made, g_cards.frames(card), card.sold)
    if wrong:
        raise ValueError(f"{race.race_id}: {wrong}")
    NOTES.update({"断面の様子": state, "秒": {"過去走と速報": round(read - started, 1), "材料と専用の予想": round(forecast - read, 1), "表と判断": round(time.perf_counter() - forecast, 1)}})
    return sheet_graded.material(card, made)
