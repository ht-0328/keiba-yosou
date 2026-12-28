"""案3つと決めた方式を、古いオッズ（発走 16〜22 分前の発表）に当てた成績を数える。

2026-12-26 から、オッズの発表が5分おきになった（audit/オッズの発表の間隔.md）。発走 10 分前に買うとき、手元に届いているのは 16〜22 分前の発表になる。
主な成績は 14 分前・12 分前の断面で数えているので、同じ案を古い断面に当てると、どれだけ変わるかを見る。案の中身と、学んだ予想は変えない。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k31_old_odds.py"

出力は kochi/改善-古いオッズ.md と data/改善/古いオッズ-買い目.parquet（版 × 方式の、精算した買い目）。どの期間も、もう見た期間。
先に audit/a11_old_sections.py（断面）が要る。
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import bet_hope  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import numpy as np  # noqa: E402
import old_boards  # noqa: E402
import pair_lift  # noqa: E402
import pandas as pd  # noqa: E402
import plan_results as results  # noqa: E402
import seen_boards  # noqa: E402
import seen_periods  # noqa: E402
import signs  # noqa: E402
import tally  # noqa: E402
import old_bets  # noqa: E402  （audit の部品。old_boards が道すじを足したあとに読む）
import old_odds  # noqa: E402
from cases import Case  # noqa: E402

#: 数える版（名前は監査と同じ）と、表に書く名前。
SHOWN = {"K14": "14分前まで（主な成績と同じ）", "K17": "17分前まで", "K20": "20分前まで", "K22": "22分前まで", "5分おき4-K16": "5分おき・16分前まで", "5分おき4-K17": "5分おき・17分前まで"}
VERSIONS = [version for version in old_odds.VERSIONS if version.name in SHOWN]
SAVED = seen_periods.WORK / "古いオッズ-買い目.parquet"
KEYS = ["race_id", "ticket", "a", "b", "c", "stake"]


def differences(mine: pd.DataFrame, other: pd.DataFrame) -> int:
    """片方にしか無い買い目の数（賭け金の違いも数える）。"""
    return int((mine[KEYS].merge(other[KEYS], on=KEYS, how="outer", indicator=True)["_merge"] != "both").sum())


def audited_bets(version: old_odds.Version) -> pd.DataFrame:
    """監査が同じ断面で数えた、決めた方式の買い目。"""
    return pd.concat([old_bets.load(here.TARGET, period, version.name)[0] for period in seen_periods.PERIODS], ignore_index=True)


def bets_of(made: dict[str, list[decision.Decision]]) -> pd.DataFrame:
    return decision.bet_table([one for part in made.values() for one in part])


def one_version(version: old_odds.Version, boards: old_boards.Boards, hope: bet_hope.Hope) -> pd.DataFrame:
    """1つの版の、全方式の精算した買い目（見込みの列つき）。決めた方式が、監査の買い目と同じことを確かめる。"""
    made = results.decisions(version.minutes, boards)
    wrong = differences(bets_of(made[results.DECIDED]), audited_bets(version))
    spare = {period: len(board.fallback) for period, board in boards.items()}
    print(f"{version.name}: 監査の買い目との違い {wrong} 点・代替のレース {spare}", flush=True)
    if version.name == "K14":
        print("  主な成績の買い目との違い:", {name: differences(bets_of(some), bets_of(made[name])) for name, some in results.decisions(14, seen_boards.boards(14)).items()}, flush=True)
    return pd.concat([hope.added(results.settled(boards, some)).assign(方式=name, 版=version.name) for name, some in made.items()], ignore_index=True)


def score_lines(done: pd.DataFrame) -> list[list[str]]:
    """版 × 方式の成績。"""
    out = []
    for version in VERSIONS:
        rows = done[done["版"] == version.name]
        for name in rows["方式"].unique():
            mine = rows[rows["方式"] == name]
            races = results.by_race(mine)
            found, late = tally.by_period(races), tally.figures(results.within(races, results.LATE))
            whole = found["全部"]
            out.append([SHOWN[version.name], name, " / ".join(f"{found[period]['回収率']:.0%}" for period in seen_periods.PERIODS), f"{whole['回収率']:.0%}（{whole['下']:.0%}〜{whole['上']:.0%}）", f"{whole['5件除く']:.0%}", f"{whole['的中率']:.0%}", f"{whole['最大連敗']}",
                        f"{late['回収率']:.0%}（{late['下']:.0%}〜{late['上']:.0%}）", f"{bet_hope.rate(mine):.0%}"])
    return out


SCORE_HEAD = ["使った発表", "方式", "作る / 選ぶ / 最後", "合計（95%の幅）", "上位5件を除く", "的中率", "最大連敗", "18か月（95%の幅）", "見込み（合計）"]


def gap_lines(done: pd.DataFrame) -> list[list[str]]:
    """同じ版どうしでの、決めた方式との差。"""
    out = []
    for version in VERSIONS:
        rows = done[done["版"] == version.name]
        races = {name: results.by_race(rows[rows["方式"] == name]) for name in rows["方式"].unique()}
        for name in [name for name in races if name != results.DECIDED]:
            gaps = {scope: results.gap(results.within(races[name], scope), results.within(races[results.DECIDED], scope)) for scope in results.SCOPES}
            middle, low, high = gaps["3期間の合計"]
            out.append([SHOWN[version.name], name, " / ".join(f"{gaps[period][0] * 100:+.0f}" for period in seen_periods.PERIODS), f"{middle * 100:+.0f}（{low * 100:+.0f}〜{high * 100:+.0f}）", f"{gaps[results.LATE][0] * 100:+.0f}"])
    return out


GAP_HEAD = ["使った発表", "案", "作る / 選ぶ / 最後", "合計（95%の幅）", "18か月"]


def age_lines(races: pd.DataFrame) -> list[list[str]]:
    """使った発表が、発走の何分前のものだったか（まん中・9割点）。"""
    out = []
    for version in VERSIONS:
        found = races.assign(前=races["race_id"].map(old_boards.ages(version)))
        cells = [f"{part['前'].median():.0f}・{part['前'].quantile(0.9):.0f}" for part in (found[found["period"] == period] for period in seen_periods.PERIODS)]
        out.append([SHOWN[version.name], *cells])
    return out


def shared_lines(done: pd.DataFrame) -> list[list[str]]:
    """14 分前の買い目のうち、古い発表でも同じく買う点の割合（方式ごと）。"""
    names, spots = list(done["方式"].unique()), KEYS[:-1]
    bought = {key: part[spots] for key, part in done.groupby(["版", "方式"])}
    return [[SHOWN[version.name], *[f"{len(bought['K14', name].merge(bought[version.name, name], on=spots)) / len(bought['K14', name]):.0%}" for name in names]] for version in VERSIONS[1:]]


def old_cases(table: list[Case], boards: old_boards.Boards) -> list[Case]:
    """結果はそのままで、材料だけを古い発表のものに入れ替えた Case。見えていた馬が違うレース（取消の前と後など）は入れない。"""
    views = {view.race_id: view for board in boards.values() for view in board.normal}
    return [dataclasses.replace(case, view=view) for case in table if (view := views.get(case.view.race_id)) is not None and np.array_equal(view.numbers, case.view.numbers)]


def came_cells(table: list[Case]) -> list[str]:
    """選んだ馬が、見込みの何倍来たか: 割安3頭の勝ち・3着以内（÷ 締め切りの市場）、◎ と1番人気がそろった回数（÷ 締め切りの予想）。"""
    horses, out = signs.horses(table), []
    for name in ("勝ち", "3着以内"):
        parts = [*[horses[horses["period"] == period] for period in seen_periods.PERIODS], horses]
        out.append([part[name].sum() / part[f"{name}の見込み"].sum() for part in parts])
    out.append([pair_lift.ratio(part, 1) for part in (*[[case for case in table if case.period == period] for period in seen_periods.PERIODS], table)])
    return [f"{len(table)}", *[" / ".join(f"{value:.2f}" for value in values[:-1]) + f" ｜ {values[-1]:.2f}" for values in out]]


CAME_HEAD = ["使った発表", "レース", "割安3頭の勝ち", "割安3頭の3着以内", "◎ と1番人気がそろう"]


def main() -> None:
    common.lower_priority()
    table = tally.load(14)
    hope, parts, came = bet_hope.Hope(table), [], []
    for version, boards in old_boards.each(VERSIONS):
        parts.append(one_version(version, boards, hope))
        came.append([SHOWN[version.name], *came_cells(old_cases(table, boards))])
    done = pd.concat(parts, ignore_index=True)
    done.to_parquet(SAVED, index=False, compression="zstd")
    text = ["# 高知ファイナルの案3つを、古いオッズに当てた成績", "", "2026-12-26 から、オッズの発表が5分おきになった。発走 10 分前に買うとき、手元に届いているのは 16〜22 分前の発表になる（audit/オッズの発表の間隔.md）。",
            "そこで、案と決めた方式を、古い発表に当てて数えた。学んだ予想と案の中身は、14 分前のまま変えていない（並行記録の「届いた分の版」と同じ考え方）。**どれも、もう見た期間**で、新しいデータでの結果ではない。", "",
            "「5分おき」は、発走の 1・6・11・16・21 分前の発表だけが届くとしたとき。16分前までなら 16 分前の発表、17分前までなら 21 分前の発表を使う。いまの届き方は、この2つの間にある。", "",
            "## 使った発表が、発走の何分前のものだったか（まん中・9割点）", "", "2024 年1〜10月は、もともと発表が 15 分おきだったので、「作る」の終わりと「選ぶ」の初めは、どの版でも古い。", "", common.table(["使った発表", *seen_periods.PERIODS], age_lines(seen_periods.races())), "",
            "## 成績", "", "見込みは、締め切りの予想（informed.py）と確定オッズで、当たり外れの運を除いて測った回収率。買い目の入力には使っていない。", "", common.table(SCORE_HEAD, score_lines(done)), "",
            "## 決めた方式との差（同じ発表・同じレースどうし。ポイント）", "", common.table(GAP_HEAD, gap_lines(done)), "",
            "## 選んだ馬が、見込みの何倍来たか（作る / 選ぶ / 最後 ｜ 合計）", "", "割安3頭は、締め切りの市場の見込みとの比。◎ と1番人気がそろう（2頭とも3着以内で、どちらかが1着）のは、締め切りの予想の見込みとの比。1 より大きいほど、見込みより多く来た。", "", common.table(CAME_HEAD, came), "",
            "## 14 分前の買い目のうち、古い発表でも同じく買う点の割合", "", common.table(["使った発表", *done["方式"].unique()], shared_lines(done)), ""]
    (here.OUT / "改善-古いオッズ.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
