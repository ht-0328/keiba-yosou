"""買う時刻の断面に合わせて、1レースの材料（RaceView）を直す部品。どれも純粋な関数。

- 除外馬を足す: 材料の表は、あとで除外になった馬を先に落とす（決めた方式はそのまま）。買う時刻には見えていた馬なので、足し戻す。
- 古いオッズを使う: 買う時刻のオッズが無くても、もっと前の断面があれば、材料から見込んだ売れ方の代わりに、その売れ方を使う。

予想の点数は、着順の確率の表から取り戻す（1着の段 = log 勝つ確率、2・3着の段 = 1頭目が決まったあとの確率の比）。足し算の定数は決まらないが、レースの中で割合にするときに消える。
"""

from __future__ import annotations

import here  # noqa: F401
import numpy as np
import stage_model
from race_view import RaceView
from snapshot import Snapshot


def stages(view: RaceView) -> tuple[np.ndarray, np.ndarray]:
    """（1着の段の点数, 2・3着の段の点数）。"""
    ranked = np.argsort(-view.p1, kind="stable")
    top, second, other = int(ranked[0]), int(ranked[1]), int(ranked[2])
    after_top, after_second = view.order[top].sum(axis=1), view.order[second].sum(axis=1)
    later = np.log(np.clip(after_top, 1e-12, None))
    later[top] = later[other] + np.log(after_second[top] / after_second[other])
    return np.log(view.p1), later


def rebuilt(view: RaceView, numbers: np.ndarray, frames: np.ndarray, win: np.ndarray, place_low: np.ndarray, first: np.ndarray, later: np.ndarray) -> RaceView:
    order = np.argsort(numbers)
    table = stage_model.order_from_scores(first[order], later[order], later[order])
    return RaceView(view.race_id, numbers[order], frames[order], win[order], place_low[order], table, view.powers, view.sold, view.facts)


def with_missing(view: RaceView, seen: Snapshot) -> RaceView:
    """断面にいたのに材料の表に無い馬を足す。材料が無いので、点数は、ほかの馬の「売れ方と点数」の直線の上に置く（割安とも割高とも見ない）。"""
    present = set(view.numbers.tolist())
    extra = [number for number in seen.horses if number not in present and number in seen.frames]
    if not extra:
        return view
    first, later = stages(view)
    have, new = np.log(1 / view.win), np.log([1 / seen.horses[number][0] for number in extra])
    placed = [np.concatenate([score, np.polyval(np.polyfit(have, score, 1), new)]) for score in (first, later)]
    return rebuilt(view, np.append(view.numbers, extra).astype(int), np.append(view.frames, [seen.frames[number] for number in extra]).astype(int), np.append(view.win, [seen.horses[number][0] for number in extra]),
                   np.append(view.place_low, [seen.horses[number][1] for number in extra]), *placed)


def with_old_odds(view: RaceView, seen: Snapshot) -> RaceView | None:
    """材料から見込んだ売れ方を、古い断面の売れ方に入れ替える。予想の「売れ方からのずれ」はそのまま使う。断面に無い馬がいれば None。"""
    if not set(view.numbers.tolist()) <= set(seen.horses):
        return None
    first, later = stages(view)
    win, low = (np.array([seen.horses[int(number)][at] for number in view.numbers]) for at in (0, 1))
    guess, now = np.log(view.share), np.log(1 / win)
    slope = np.polyfit(guess, later, 1)[0]
    return with_missing(rebuilt(view, view.numbers, view.frames, win, low, first - guess + now, later + slope * (now - guess)), seen)
