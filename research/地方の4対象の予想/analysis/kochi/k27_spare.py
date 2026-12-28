"""代替の買い目（買う時刻のオッズが届かないとき）の直しを確かめる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k27_spare.py"

オッズが届かなかったレースは7年で5つしかないので、3期間の全レースを「オッズが届かなかった」ことにして数える。
- オッズがまったく無い: 材料から見込んだ売れ方（no_odds.py）で組む。いまの代替と、直した代替と、比べた形。
- 60分前のオッズだけある: 見込んだ売れ方を、60分前の売れ方に入れ替えて組む（repaired_view.with_old_odds）。
出力は kochi/改善-代替.md。
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import backtest  # noqa: E402
import candidates_live  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import few_horses  # noqa: E402
import few_plan  # noqa: E402
import forms  # noqa: E402
import pandas as pd  # noqa: E402
import repaired_view  # noqa: E402
import seen_boards  # noqa: E402
import seen_periods  # noqa: E402
import snapshot  # noqa: E402
import strategy  # noqa: E402
import tally  # noqa: E402
from few_plan import Amounts  # noqa: E402
from race_view import RaceView  # noqa: E402

MINUTES, OLD_MINUTES = 14, 60
Bets = Callable[[RaceView], list[strategy.Bet]]
HEAD = ["買い方", "点数", "1レースの円", "作る", "選ぶ", "最後", "3期間の合計（95%の幅）", "上位5件を除く", "的中率", "最大連敗"]


def all_spare() -> dict[str, backtest.Board]:
    """全レースを代替にした Board。"""
    rows, spare = seen_periods.horses(MINUTES), pd.read_parquet(seen_periods.WORK / f"spare-K{MINUTES}.parquet")
    seen_periods.read_opened()
    none = pd.DataFrame(columns=["race_id", "horse_no", *seen_boards.SCORES])
    return {period: backtest.board(MINUTES, period, rows[rows["period"] == period].drop(columns=seen_boards.SCORES), none, spare, seen_periods.powers(MINUTES), everything=True) for period in seen_periods.PERIODS}


def few(amounts: Amounts, two_axis: bool = False) -> Bets:
    return lambda view: few_plan.bets_of(view, amounts, two_axis)


def as_usual(name: str) -> dict[str, Bets]:
    """オッズがあるときの案の形（推奨度 A・B のときと C のとき）を、そのまま代替にも使ったら。"""
    plan = candidates_live.PLANS[name]
    return {f"案「{name}」の A・B の形": few(plan.likely, plan.two_axis), f"案「{name}」の C の形": few(plan.unlikely, plan.two_axis)}


def places(count: int, yen: int) -> Bets:
    return lambda view: forms.bets(view, "複勝", [(at,) for at in few_horses.cheap_order(view)[:count]], yen)


def likely_places(count: int, yen: int) -> Bets:
    """3着以内に来る確率の高い順の複勝。"""
    return lambda view: forms.bets(view, "複勝", [(int(at),) for at in (-view.top3).argsort(kind="stable")[:count]], yen)


WAYS: dict[str, Bets] = {
    "今の代替（3連単3点＋ワイド ◎−○ 200円）": lambda view: strategy.decide(view, fallback=True).bets,
    "直した代替（複勝 割安な2頭×200円＋3連単1点）": few(few_plan.NO_ODDS),
    "複勝 割安な2頭×200円だけ": places(2, 200), "複勝 割安な3頭×200円だけ": places(3, 200), "複勝 来そうな順の2頭×200円だけ": likely_places(2, 200),
    "単勝 割安な2頭×200円だけ": few(Amounts(win=200)), "ワイド 1番人気−割安な3頭": few(Amounts(wide=100)), "馬連 1番人気−割安な3頭": few(Amounts(quinella=100)), "3連複 1番人気−割安な3頭": few(Amounts(trio=100)),
    "3連単 1番人気1着−割安な3頭": few(Amounts(trifecta=100)), "3連単 同じ形から確率の高い順に2点": few(Amounts(trifecta=100, points=2)),
    **{way: bets for name in candidates_live.PLANS for way, bets in as_usual(name).items()}}


def tried(boards: dict[str, backtest.Board], change: Callable[[str, RaceView], RaceView | None]) -> dict[str, dict]:
    """買い方ごとの、期間別の数字。``change`` は（期間, 材料）→ 直した材料（None ならそのレースは数えない）。"""
    views = {period: [now for view, _ in board.views if (now := change(period, view)) is not None] for period, board in boards.items()}
    out = {}
    for name, bets_of in WAYS.items():
        parts = []
        for period, board in boards.items():
            rows = [(view.race_id, *bet, decision.FALLBACK, "D") for view in views[period] for bet in bets_of(view)]
            parts.append(seen_boards.settled(board, pd.DataFrame(rows, columns=["race_id", "ticket", "a", "b", "c", "stake", "kind", "confidence"])))
        done = pd.concat(parts, ignore_index=True)
        races = done.groupby("race_id").agg(date=("date", "first"), stake=("stake", "sum"), back=("paid", "sum"), top=("paid", "max"), points=("stake", lambda part: (part > 0).sum())).reset_index()
        out[name] = tally.by_period(races.assign(period=seen_periods.period_of(races["race_id"])))
    return out


def lines(found: dict[str, dict]) -> list[list[str]]:
    out = []
    for name, part in found.items():
        whole = part["全部"]
        out.append([name, f"{whole['点数']:.0f}", f"{whole['1レースの円']:,.0f}", *[f"{part[period]['回収率']:.0%}" for period in seen_periods.PERIODS], f"{whole['回収率']:.0%}（{whole['下']:.0%}〜{whole['上']:.0%}）", f"{whole['5件除く']:.0%}", f"{whole['的中率']:.0%}", f"{whole['最大連敗']}"])
    return out


def real_ones() -> list[list[str]]:
    """実際に代替になったレースと、そのとき手元にあったいちばん新しい断面。"""
    out = []
    for period, board in seen_boards.boards(MINUTES).items():
        seen = snapshot.read(MINUTES, board.races)
        for view in board.fallback:
            have = seen.get(view.race_id)
            used = "断面なし → 材料から見込んだ売れ方で選ぶ" if have is None else f"発走の {have.age + MINUTES:.0f} 分前の断面 → " + ("そのオッズで選ぶ" if have.age <= candidates_live.OLDEST else "古すぎるので、材料から見込んだ売れ方で選ぶ")
            out.append([period, view.race_id, used])
    return out


def main() -> None:
    common.lower_priority()
    boards = all_spare()
    old = {period: snapshot.read(OLD_MINUTES, board.races) for period, board in boards.items()}

    def with_old(period: str, view: RaceView) -> RaceView | None:
        seen = old[period].get(view.race_id)
        return repaired_view.with_old_odds(view, seen) if seen and not seen.stale else None

    text = ["# 高知ファイナルの代替の買い目の直し（オッズが届かないとき）", "", f"7年間で、発走 {MINUTES} 分前のオッズが届かなかったのは次のレースだけ。少なすぎて成績は比べられないので、下の表は、全レースを「届かなかった」ことにして数えたもの。どれも、もう見た期間。直した代替は、オッズの有無によらず 複勝 ◎▲ 各 200 円と 3連単 1点。", "",
            common.table(["期間", "レース", "手元にあった断面と、直した代替での扱い"], real_ones()), "", "## オッズがまったく無いとき（材料から見込んだ売れ方で組む）", "", common.table(HEAD, lines(tried(boards, lambda period, view: view))), "",
            f"## 発走 {OLD_MINUTES} 分前のオッズだけがあるとき（その売れ方に入れ替えて組む）", "", common.table(HEAD, lines(tried(boards, with_old))), ""]
    (here.OUT / "改善-代替.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
