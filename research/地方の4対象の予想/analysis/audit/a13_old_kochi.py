"""高知ファイナルの決めた方式を、古い断面（old_odds.VERSIONS）に当てた買い目を作る。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a13_old_kochi.py"                # 主: 学んだ中身は 14 分前のまま、当てる断面だけを替える
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a13_old_kochi.py" 学び直し       # 参考: 予想も売れ方の指数も、その時刻のオッズで学び直す
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a13_old_kochi.py" 新しい側       # 参考: 主と同じやり方で 12・10 分前

- 学び方・買い方は kochi の部品（final_fit・no_odds・backtest・strategy）をそのまま使う。学ぶのは、どちらも、当てる日の区切りより前のレースだけ。
- 主の形は、並行記録の「届いた分の版」（parallel/decide_kochi.py）と同じ考え方。違いは、断面の古さを「買う時刻の K 分」から数えること。
出力は audit/古いオッズ/data/買い目-高知ファイナル-<期間>-<版>.parquet と、標準出力（K14 が保存済みと同じか・代替の数）。
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "kochi")]

import here  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import evaluate_final as last  # noqa: E402
import final_fit  # noqa: E402
import k06_price  # noqa: E402
import linear_model  # noqa: E402
import market  # noqa: E402
import no_odds  # noqa: E402
import odds  # noqa: E402
import old_bets  # noqa: E402
import old_odds  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import pool_price  # noqa: E402
import write_guard  # noqa: E402

ORIGINAL = odds._raw
FAR = "2099-01-01"
Powers = dict[int, dict]


@dataclass
class Source:
    """期間のまとまり（作る＋選ぶ か 最後）ごとの、材料の表・学び直しの区切り・代替の予想。"""

    period: str
    parts: tuple[str, ...]
    table_end: str
    starts: list[str]

    def __post_init__(self) -> None:
        self.table = pd.read_parquet(here.table_file(self.table_end))
        self.allow = self.period != "最後"          # 作る・選ぶでは、断面の無いレースの馬を確定の表から補う（オッズは使わず、代替の買い目に回る）
        self.spares: dict[str, tuple] = {}

    def split(self, rows: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
        ends = [*self.starts[1:], FAR]
        return [(start, now) for start, end in zip(self.starts, ends) if len(now := rows[(rows["race_date"] >= start) & (rows["race_date"] < end)])]


def learned(source: Source, minutes: int) -> tuple[final_fit.Data, dict[str, list]]:
    """``minutes`` 分前のオッズで学んだ予想（区切りの初日 → モデル）。いま差し替えてある断面で読む。"""
    data = final_fit.Data((minutes,), source.period, source.table_end)
    return data, {start: final_fit.fit(data, minutes, start, last.NAMES) for start in source.starts}


def board_of(source: Source, minutes: int, data: final_fit.Data, models: dict[str, list], powers: Powers) -> backtest.Board:
    """発走 ``minutes`` 分前の断面に、学んだ予想を当てた、全レースの材料。"""
    seen = market.finals(source.table, minutes, source.period, source.allow)
    ready = final_fit.with_bracket(linear_model.prepared(seen), final_fit.bracket_gap(market.runner_odds(minutes, source.period, source.allow)))
    scores = pd.concat([final_fit.scores(models[start], now) for start, now in source.split(ready)], ignore_index=True)
    rows = seen if source.allow else last.seen_horses(source.table, minutes, source.period)
    plain = linear_model.prepared(rows.assign(lm=0.0, pop_now=0.0))
    for start, _ in source.split(plain):
        source.spares.setdefault(start, no_odds.fit(data.learn, start))          # 代替の予想は確定オッズと材料だけで学ぶので、時刻によらない
    spare = pd.concat([no_odds.scores(*source.spares[start], now) for start, now in source.split(plain)], ignore_index=True)
    return backtest.board(minutes, source.period, rows, scores, spare, powers)


def save(source: Source, board: backtest.Board, name: str) -> None:
    bets = backtest.bet_table(board, backtest.decided(board))
    spare = {view.race_id for view in board.fallback}
    for period in source.parts:
        ids = set(odds.races(here.TARGET, period)["race_id"])
        part = bets[bets["race_id"].isin(ids)]
        old_bets.save(here.TARGET, period, name, part, dict.fromkeys(ids - set(part["race_id"]), "中止か、発売と結果の表に行が無い"))
        print(f"{name}・{period}: 対象 {len(ids)}・買い目のあるレース {part['race_id'].nunique()}・代替 {len(spare & ids)}", flush=True)
        if name == "K14":
            print("  保存済みとの比べ:", old_bets.check(here.TARGET, period, part), flush=True)


def price_powers(minutes: int) -> Powers:
    """売れ方の指数を、その時刻のオッズで決め直したもの（k06_price.py の main と同じ決め方。共有の表には書かない）。"""
    rows, found = k06_price.runner_rows(minutes), {}
    for ticket in k06_price.TICKETS:
        races = k06_price.races_of(rows, ticket)
        for year in range(2020, 2027):
            past = [race for race in sorted(races) if race[:4] < str(year)][-k06_price.LAST:]
            found.setdefault(year, {})[ticket] = pool_price.fit([races[race] for race in past], ticket).round(4)
    return found


def kept(source: Source) -> None:
    """主: 学んだ中身は 14 分前のまま。"""
    odds._raw = ORIGINAL
    data, models = learned(source, old_odds.LEARNED)
    powers = last.powers_of(old_odds.LEARNED)
    for version in old_odds.wanted(sys.argv[1:]):
        odds._raw = old_odds.OldOdds(version.series)
        save(source, board_of(source, version.minutes, data, models, powers), version.name)


def again(sources: list[Source]) -> None:
    """参考: その時刻で学び直す。"""
    for version in old_odds.RELEARNED:
        odds._raw = old_odds.OldOdds(version.series)
        powers = price_powers(version.minutes)
        for source in sources:
            data, models = learned(source, version.minutes)
            save(source, board_of(source, version.minutes, data, models, powers), old_odds.again(version))


def main() -> None:
    write_guard.install(old_odds.OUT)
    opened.confirm(here.TARGET)
    sources = [Source("作る＋選ぶ", ("作る", "選ぶ"), here.FINAL_FROM, final_fit.STARTS[:-1]), Source("最後", ("最後",), base.PERIODS[here.TARGET]["最後"][1], [here.FINAL_FROM])]
    ways: dict[bool, Callable[[], None]] = {True: lambda: again(sources), False: lambda: [kept(source) for source in sources]}
    ways["学び直し" in sys.argv[1:]]()


if __name__ == "__main__":
    main()
