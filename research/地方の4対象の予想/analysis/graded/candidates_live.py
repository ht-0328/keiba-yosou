"""並行記録に載せる改善の案（3つ）。どれも「型を入れた確率」（g_typed.py）で馬と組を選び、買う券種だけが違う。全レースで買い目を出す。

| 案 | 買い目（1 点 100 円） |
|---|---|
| 型入りの複勝1点 | 複勝の確率がいちばん高い馬の複勝 |
| 型入りの枠連3点 | 枠連の、確率 × 買う時刻のオッズ（期待値）の高い順に3点。いちばん当たりやすい組の3分の1 以上の見込みがある組だけ |
| 型入りのワイド2点 | ワイドの、確率の高い順に2点 |

- 代替: オッズが使えない・その券種を売っていないレースは、決めた方式（strategy.decide）の買い目にする。決めた方式も買い目を作れないレース（出走馬の表の欠けなど）だけ、理由を付けて「作れない」にする。
- 確率の係数は、年ごとに学んで1度だけ書いたファイル（c32_typed_models.py）を、研究の元の置き場から読む。並行記録の中では学び直さない。
- 推奨度は付けない（決めた方式の推奨度は、別の確率で決めた区切りのため）。
選んだ道すじは docs/交流重賞の重点改善-先に決めたこと.md、成績の数字は reports/地方の4対象の予想/graded/ の 31・32。
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial

import pandas as pd

import g_cards
import strategy
from g_card import Card
from g_common import base
from g_typed import Typed
from g_typed_card import TypedCard

import decision
import odds

MODELS = base.PROJECT / "reports" / "地方の4対象の予想" / "graded" / "data" / "typed-models.json"          # 並行記録の計算では base.REPORTS が作業の写しに変わるので、元の置き場を直接指す
LIVE = ("最後",)          # 並行記録では、終わりの日が動いた「最後」の期間に、新しいレースが入る
STAKE, NO_GRADE = 100, "－"
MARKS = ("◎", "○", "▲", "△", "△")
PLANS = {
    "型入りの複勝1点": {"ticket": "複勝", "count": 1},
    "型入りの枠連3点": {"ticket": "枠連", "count": 3, "column": "value", "floor": 1 / 3},
    "型入りのワイド2点": {"ticket": "ワイド", "count": 2},
}


def model_of(saved: dict[str, dict], race_id: str) -> Typed:
    """その年のレースに使う係数（ファイルに無い先の年は、いちばん新しい年のもの）。"""
    years = [int(year) for year in saved if year.isdigit()]
    return Typed.read(saved[str(min(max(int(race_id[:4]), min(years)), max(years)))])


def typed_cards(minutes: int, cards: dict[str, Card], periods: tuple[str, ...]) -> dict[str, TypedCard]:
    """race_id → 型を入れた確率の表。オッズが使えないレースは入れない。"""
    saved = json.loads(MODELS.read_text(encoding="utf-8"))
    distance = pd.concat([odds.races(base.GRADED, period) for period in periods]).set_index("race_id")["distance"].to_dict()
    frames = pd.concat([odds.live(base.GRADED, period, minutes)[1] for period in periods], ignore_index=True)
    by_race, none = dict(iter(frames.groupby("race_id"))), frames.iloc[:0]
    found = {race: TypedCard.of(card, int(distance[race]), model_of(saved, race), by_race.get(race, none)) for race, card in cards.items()}
    return {race: typed for race, typed in found.items() if typed is not None}


def bought_horses(typed: TypedCard, picks: pd.DataFrame) -> list[int]:
    """買い目に入る馬（多く入る順、同じなら3着以内の確率の順）。枠の券種は、買う枠ごとに確率のいちばん高い馬（ゾロ目の枠は上から2頭）で数える。"""
    horses = typed.horses.sort_values(["place", "horse_no"], ascending=[False, True])
    times = dict.fromkeys(horses["horse_no"].astype(int), 0)
    for ticket, *combo in picks[["ticket", "a", "b", "c"]].itertuples(index=False, name=None):
        used = [number for number in combo if number]
        for number in sorted(set(used)):
            inside = horses.loc[horses["frame"] == number, "horse_no"].astype(int).head(used.count(number)) if ticket in base.FRAME_TICKETS else [number]
            for horse in inside:
                times[horse] += 1
    return sorted((horse for horse, count in times.items() if count), key=lambda horse: -times[horse])          # 並べ替えは順を保つので、同じ回数なら確率の順のまま


def marks_of(typed: TypedCard, picks: pd.DataFrame) -> dict[int, str]:
    """◎ = 買い目にいちばん多く入る馬。買う馬に続けて、買わない馬も確率の順に ○▲△△ まで付ける。"""
    bought = bought_horses(typed, picks)
    rest = [int(number) for number in typed.horses.sort_values(["place", "horse_no"], ascending=[False, True])["horse_no"] if int(number) not in bought]
    chosen = (bought + rest)[: max(len(MARKS), len(bought))]
    return dict(zip(chosen, MARKS + ("△",) * (len(chosen) - len(MARKS))))


def reason_of(pick: pd.Series) -> str:
    combo = "-".join(str(int(pick[name])) for name in ("a", "b", "c") if pick[name])
    kind = "買う時刻のオッズ" if pick["seen"] else "オッズの見積もり"
    return f"{pick['ticket']} {combo}: 当たる確率の見込み {pick['p']:.0%}・{kind} {pick['price']:.1f} 倍・期待値 {pick['value']:.2f}"


def own(card: Card, typed: TypedCard, picks: pd.DataFrame) -> decision.Decision:
    bets = [(ticket, int(a), int(b), int(c), STAKE) for ticket, a, b, c in picks[["ticket", "a", "b", "c"]].itertuples(index=False, name=None)]
    return decision.Decision(card.race_id, base.GRADED, marks_of(typed, picks), bets, decision.NORMAL, NO_GRADE, [reason_of(pick) for _, pick in picks.iterrows()])


def fallback(card: Card, ticket: str, usable: bool) -> decision.Decision:
    """決めた方式の買い目に任せる。"""
    why = f"{ticket}の発売が無い" if usable else "買う時刻のオッズが無いか古い"
    made = strategy.decide(card)
    return replace(made, kind=decision.FALLBACK, confidence=NO_GRADE, reasons=[f"{why}ので、決めた方式の買い目にした", *made.reasons])


def decided(minutes: int, cards: dict[str, Card], periods: tuple[str, ...] = LIVE, *, plan: dict[str, object]) -> tuple[list[decision.Decision], dict[str, str]]:
    """（判断, 作れなかったレース → 理由）。parallel/decide_graded.py の decided と同じ入力・同じ形。出してはいけない判断が1つでもあれば止める。"""
    typed, made, missing = typed_cards(minutes, cards, periods), [], {}
    for race, card in cards.items():
        picks = typed[race].top(**plan) if race in typed else pd.DataFrame()
        try:
            one = own(card, typed[race], picks) if len(picks) else fallback(card, plan["ticket"], race in typed)
        except strategy.NoTicket as reason:
            missing[race] = str(reason)
            continue
        wrong = decision.problems(one, g_cards.frames(card), card.sold)
        if wrong:
            raise ValueError(f"{race}: {wrong}")
        made.append(one)
    return made, missing


CANDIDATES = {name: partial(decided, plan=plan) for name, plan in PLANS.items()}
