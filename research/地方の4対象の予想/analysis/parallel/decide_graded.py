"""交流重賞の判断を、決めた方式と同じ道すじで作る（graded/evaluate_final.py の、成績を数える前まで）。

材料 → 能力の予想（年ごとに、その年より前だけで学ぶ）→ strategy.decide。成績は数えない。
改善の候補（graded/candidates_live.py）があれば、同じ入力（decided と同じ引数）から、別の方式の名前で記録する。
"""

from __future__ import annotations

import json
import subprocess
import sys

import places
import arrived_mode
import live_candidates
import record_files
import rough_single

FOLDER = places.HERE.parent / "graded"
sys.path.insert(0, str(FOLDER))

import base  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import evaluate_final as last  # noqa: E402
import g_cards  # noqa: E402
import strategy  # noqa: E402
from g_card import Card  # noqa: E402


def decided(minutes: int, cards: dict[str, Card]) -> tuple[list[decision.Decision], dict[str, str]]:
    """決めた方式の（判断, 作れなかったレース → 理由）。``cards`` は race_id → 買う時刻に見えている表。出してはいけない判断が1つでもあれば止める。"""
    made, missing = [], {}
    for race, card in cards.items():
        try:
            one = strategy.decide(card)
        except strategy.NoTicket as reason:
            missing[race] = str(reason)
            continue
        wrong = decision.problems(one, g_cards.frames(card), card.sold)
        if wrong:
            raise ValueError(f"{race}: {wrong}")
        made.append(one)
    return made, missing


def rough(minutes: int, cards: dict[str, Card]) -> tuple[list[decision.Decision], dict[str, str]]:
    """前からある候補（足す買い目だけの記録）: 荒れやすいレースの、4・5番人気の単勝。"""
    line = json.loads((base.DATA / "notice-roughness.json").read_text(encoding="utf-8"))[base.GRADED][1]
    return [rough_single.decide(race, card.horses, line) for race, card in cards.items() if card.has_odds and "単勝" in card.sold], {}


def decide_arrived(mode: arrived_mode.ArrivedMode) -> None:
    """届いた分の版。能力の予想は当日のオッズを使わないので、決めた方式の段が作ったものを、そのまま使う。"""
    mode.install()
    live, failed = live_candidates.load(FOLDER, (places.MAIN_METHOD, places.CURRENT_METHOD, rough_single.NAME))
    cards, _ = g_cards.cards(str(mode.model), ("最後",))
    mode.save(places.MAIN_METHOD, *decided(mode.model, cards))
    mode.save(rough_single.NAME, *rough(mode.model, cards))
    failed |= live_candidates.record(base.GRADED, mode.model, live, (cards,), mode.save_as)
    live_candidates.note(mode.name, failed)


def main() -> None:
    places.open_copy(base.GRADED)
    common.lower_priority()
    mode = arrived_mode.ArrivedMode.read(sys.argv[1:], base.GRADED)
    if mode:
        return decide_arrived(mode)
    record_files.clear(base.GRADED, keep=places.CURRENT_METHOD)
    for step in last.STEPS:
        subprocess.run([sys.executable, "-W", "ignore", str(FOLDER / step), "最後"], check=True, stdin=subprocess.DEVNULL)
    live, failed = live_candidates.load(FOLDER, (places.MAIN_METHOD, places.CURRENT_METHOD, rough_single.NAME))
    for minutes in places.MINUTES:
        cards, _ = g_cards.cards(str(minutes), ("最後",))
        record_files.save(places.MAIN_METHOD, base.GRADED, minutes, *decided(minutes, cards))
        record_files.save(rough_single.NAME, base.GRADED, minutes, *rough(minutes, cards))
        failed |= live_candidates.record(base.GRADED, minutes, live, (cards,))
    live_candidates.note(base.GRADED, failed)


if __name__ == "__main__":
    main()
