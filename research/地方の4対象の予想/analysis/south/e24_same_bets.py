"""並行記録の案（candidates_live.py）の買い目が、研究で成績を数えた形（forms.py）と1点も違わないかを確かめる。

    python e24_same_bets.py            # 違いが1点でもあれば止まる

- 判断の道すじ（1レースずつ strategy.decide を通して検査する）と、研究の数え方（全レースまとめて選ぶ）は別のコードなので、同じ買い目になることが両方の確かめになる。
- 「枠連の見積もり直し」は、研究と同じ係数（その期間を見ていない側で決めた係数）を渡したときの買い目で比べる。並行記録に使う保存した係数でも、全レースの判断が検査を通ることを見る。
- 返す形は、並行記録の検査（parallel/live_candidates.py）にも通す。
"""

from __future__ import annotations

import sys
from functools import partial

import pandas as pd
import setup

sys.path.insert(0, str(setup.HERE.parent / "parallel"))

import candidates_live  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import forms  # noqa: E402
import frame_fix  # noqa: E402
import live_candidates  # noqa: E402
import outcomes  # noqa: E402
import places  # noqa: E402
import seen  # noqa: E402

FORM = {"単勝と枠連がそろったレースだけ": "単勝と枠連の両方が出たレースだけ", "単勝の馬の枠から枠連": "単勝＋その馬の枠を含む枠連", "枠連の見積もり直し": "枠連の払戻と確率を直す"}


def keys(table: pd.DataFrame, finished: set[str]) -> set[tuple]:
    some = table[table["race_id"].isin(finished)]
    return set(some[seen.KEYS].astype({"a": int, "b": int}).itertuples(index=False, name=None))


def by_folds(offset: int) -> list[decision.Decision]:
    """「枠連の見積もり直し」を、研究と同じ係数で判断したもの。"""
    table, races, given = outcomes.table(offset), seen.races(), seen.given(offset)
    frames, made = table[(table["ticket"] == frame_fix.TICKET) & ~table["refunded"]], []
    for (_, learn), (use, _) in zip(frame_fix.folds(frames["date"]), frame_fix.folds(races["date"])):
        fix = frame_fix.learn(frames[learn])
        made += candidates_live.every_race(partial(candidates_live.judge_fixed, fix), given, races[use])[0]
    return made


def check(offset: int, name: str) -> str:
    table, races, given = outcomes.table(offset), seen.races(), seen.given(offset)
    made, missing = candidates_live.CANDIDATES[name](offset, given, races)
    wrong = live_candidates.output_problems(setup.TARGET, made, missing) + ([] if len(made) + len(missing) == len(races) else ["判断したレースと作れないレースの合計が、全レースと違う"])
    finished = set(table["race_id"])
    left = keys(decision.bet_table(by_folds(offset) if name == "枠連の見積もり直し" else made), finished)
    right = keys(forms.FORMS[FORM[name]](table), finished)
    if wrong or left != right:
        raise ValueError(f"K{offset} {name}: {wrong}・研究と違う組 {len(left ^ right)}")
    kinds = pd.Series([one.kind for one in made]).value_counts().to_dict()
    return f"K{offset} {name}: 研究の買い目 {len(right):,} 点と全部同じ。全 {len(races):,} レース → {kinds}・作れない {len(missing)}"


def main() -> None:
    common.lower_priority()
    good, bad = live_candidates.load(setup.HERE, (places.MAIN_METHOD, places.CURRENT_METHOD))
    if bad or list(good) != list(candidates_live.CANDIDATES):
        raise ValueError(f"並行記録が案を読み込めません: {bad}")
    for offset in (14, 12):
        for name in candidates_live.CANDIDATES:
            print(check(offset, name), flush=True)


if __name__ == "__main__":
    main()
