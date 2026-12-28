"""人気の無い馬（7番人気以下）を含む組の期待値を直した買い方を、いまの買い方と並べる。 n33_outsider_lines.py

全部の組で見ると、同じ期待値でも、7番人気以下の馬を含む組のほうが多く払い戻されていた（outsiders.py・13-有力候補の付表.md の付表3）。それを買い方に入れると良くなるかを見る。
- 直す倍率は「作る」の期間・発走 14 分前の全部の組だけで測り、選ぶ・最後・発走 12 分前には、同じ倍率をそのまま当てる。
- 試した形は forms() の4つだけ。どれも、もう見た期間での比べで、いまの方式は変えない。両方を直す形だけを、並行記録の候補にした（candidates_live.py）。
- 見込みが低く出る理由を、期待値の作り方・当たりの数・払戻の見込みに分けて見る。
- もう1つ、期待値の作り方（いまの「2つの期待値の積の平方根」と「確率の平均 × 払戻の見込み」）のどちらが、実際の払戻に合うかを当てはめで見る。
読むのは有力候補の写しだけ。出力: banei/15-人気の無い馬を含む組.md
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

import runs
import backtest
import bought
import candidates_live
import common
import decision
import evaluate_final as last
import kept
import money
import outsiders
import relation
import slices
import swings

PERIODS = (*slices.PERIODS, "3期間")
LOWEST = 1.0                          # いまの期待値がこれより低い組は、どの形でも線に届かないので、先に外す
Form = Callable[[pd.DataFrame], pd.DataFrame]


def times_of(part: pd.DataFrame) -> tuple[float, float]:
    """払戻が期待値の何倍だったか（人気の無い馬を含む組, 含まない組）。散らばりの大きい高い組ほど軽く見る。"""
    ev, back = part["ev"].to_numpy(float), part["back"].to_numpy(float)
    weight, far = 1 / (ev * part["odds_hat"].to_numpy(float)), (part[outsiders.DEEPEST] >= outsiders.FROM).to_numpy()
    return tuple(float((weight * ev * back)[side].sum() / (weight * ev**2)[side].sum()) for side in (far, ~far))


def scales(some: pd.DataFrame, low: float) -> tuple[float, float]:
    """直す倍率。「作る」の、期待値が ``low`` 以上の全部の組だけで測る。"""
    far, near = times_of(some[(some["期間"] == slices.PERIODS[0]) & (some["ev"] >= low)])
    return round(far, 2), round(near, 2)


def timed(far: float, near: float) -> Form:
    """人気の無い馬を含む組・含まない組の期待値に、倍率を掛ける形。"""
    return lambda table: table.assign(ev=table["ev"] * np.where(table[outsiders.DEEPEST] >= outsiders.FROM, far, near))


def forms(some: pd.DataFrame) -> dict[str, Form]:
    """形の名前 → 組の表から、期待値を直した表を作る関数。"""
    (far, near), high = scales(some, 0.8), scales(some, 1.0)
    if high != (candidates_live.FAR, candidates_live.NEAR):
        raise ValueError(f"候補の倍率 {(candidates_live.FAR, candidates_live.NEAR)} が、測り直した値 {high} と違います")
    return {
        "いまの形": lambda table: table,
        f"含む組だけを {far / near:.2f} 倍に直す": timed(round(far / near, 2), 1.0),
        f"含む組を {high[0]:.2f} 倍、含まない組を {high[1]:.2f} 倍に直す（並行記録の候補）": candidates_live.fixed,
        "含む組だけを買う": timed(1.0, 0.0),
        f"含む組だけを買い、{high[0]:.2f} 倍に直す": timed(high[0], 0.0),
    }


def buy(horses: pd.DataFrame, table: pd.DataFrame, book: money.Book, form: Form) -> pd.DataFrame:
    """期待値を直した表に、決めた方式の判断をそのまま当てて買った組（3期間。返還は除く）。"""
    fixed, out = form(table), []
    for period in slices.PERIODS:
        made = [one for one in backtest.decisions(period, horses, fixed, book)[0] if one.bets]
        out.append(money.settle(decision.bet_table(made).assign(期間=period), book))
    bets = pd.concat(out, ignore_index=True)
    return bets[bets["stake"] > 0].assign(date=lambda table: table["race_id"].str[:8]).sort_values("race_id", kind="stable").reset_index(drop=True)


def split(bets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {period: bets if period == "3期間" else bets[bets["期間"] == period] for period in PERIODS}


def rows_of(name: str, bets: pd.DataFrame) -> list[list[object]]:
    """1つの形の、期間ごとの成績。"""
    rows = []
    for period, part in split(bets).items():
        found, (low, high), races = slices.row_of(part), slices.interval(part), bought.per_race(part)
        rows.append([name, period, f"{found['レース']:,}", f"{found['点']:,}", common.pct(found["的中率"]), common.pct(found["回収率"]), f"{common.pct(low, 0)}〜{common.pct(high, 0)}", common.pct(found["上位5件を除く"]), f"{found['利益']:+,.0f}",
                     int(swings.longest(~races["hit"].to_numpy()[None, :])[0]), f"{swings.falls(races, 1)[0]['落ち込み']:,.0f}"])
    return rows


def swapped(name: str, now: pd.DataFrame, new: pd.DataFrame) -> list[list[object]]:
    """直した形が、いまの形に足した組と、外した組の成績（2つの形の差は、この2つだけから来る）。"""
    both = now.merge(new, on=bought.KEYS, how="outer", indicator="所", suffixes=("", " 新"))
    rows = []
    for title, side, tail in (("足した組", "right_only", " 新"), ("外した組", "left_only", "")):
        some = both[both["所"] == side]
        parts = split(some.assign(期間=some[f"期間{tail}"]))
        rows.append([name, title, *[f"{len(part):,} 点・{common.pct(part[f'paid{tail}'].sum() / part[f'stake{tail}'].sum(), 0) if len(part) else '－'}" for part in parts.values()]])
    return rows


def held(some: pd.DataFrame, now: pd.DataFrame) -> list[list[object]]:
    """直す倍率を、期間ごとと、いまの形が買わなかった組だけでも測り直した値（「作る」だけで測った倍率が、ほかの期間でも同じくらいか）。"""
    high = some[some["ev"] >= LOWEST]
    keys = [pd.MultiIndex.from_frame(table[bought.KEYS].astype({name: int for name in ("a", "b", "c")})) for table in (high, now)]
    rows = []
    for title, part in (("全部の組", high), ("買わなかった組だけ", high[~keys[0].isin(keys[1])])):
        found = [(times_of(one), (one[outsiders.DEEPEST] >= outsiders.FROM).sum(), len(one)) for one in split(part).values()]
        rows.append([title, "含む組", *[f"{far:.2f}（{count:,} 組）" for (far, _), count, _ in found]])
        rows.append([title, "含まない組", *[f"{near:.2f}（{size - count:,} 組）" for (_, near), count, size in found]])
    return rows


def reason(some: pd.DataFrame) -> list[list[object]]:
    """見込みが低く出る所はどこか（期待値の作り方・当たりの数・払戻の見込み）。"""
    parts = split(some[some["ev"] >= LOWEST])
    return [[period, side, f"{found.pop('組'):,}", *[f"{value:.2f}" for value in found.values()]] for period, part in parts.items() for side, found in outsiders.why(part).items()]


def gained(name: str, now: pd.DataFrame, new: pd.DataFrame, rounds: int = 2000, seed: int = 1228) -> list[object]:
    """直した形の利益 − いまの形の利益（円）。幅は、同じ開催日どうしの差を引き直した 95%。"""
    by_day = lambda bets: (bets["paid"] - bets["stake"]).groupby(bets["date"]).sum()
    cells, rng = [], np.random.default_rng(seed)
    for old, fresh in zip(split(now).values(), split(new).values()):
        gap = by_day(fresh).sub(by_day(old), fill_value=0.0).to_numpy(float)
        low, high = np.quantile(gap[rng.integers(0, len(gap), (rounds, len(gap)))].sum(axis=1), [0.025, 0.975])
        cells.append(f"{gap.sum():+,.0f}（{low:+,.0f}〜{high:+,.0f}）")
    return [name, "利益の差（円。95%の幅）", *cells]


def weights(some: pd.DataFrame, rounds: int = 500, seed: int = 1228) -> dict[str, tuple[float, float, float]]:
    """払戻 = 切片 + 重み × いまの期待値 + 重み × （確率の平均 × 払戻の見込み）を当てはめた、2つの重み（値, 95% の幅）。"""
    other, back = (some["p"] * some["odds_hat"]).to_numpy(float), some["back"].to_numpy(float)
    inputs, weight = np.stack([np.ones(len(some)), some["ev"].to_numpy(float), other]), 1 / (np.clip(other, 0.3, None) * some["odds_hat"].to_numpy(float))
    day, days = pd.factorize(some["race_id"].str[:8])
    square = np.stack([[np.bincount(day, weight * one * two, len(days)) for two in inputs] for one in inputs])          # 入力 × 入力 × 日
    cross = np.stack([np.bincount(day, weight * one * back, len(days)) for one in inputs])
    solve = lambda pick: np.linalg.solve(square[..., pick].sum(axis=-1), cross[:, pick].sum(axis=-1))
    real, rng = solve(np.arange(len(days))), np.random.default_rng(seed)
    world = np.array([solve(rng.integers(0, len(days), len(days))) for _ in range(rounds)])
    return {name: (real[at], *np.quantile(world[:, at], [0.025, 0.975])) for at, name in ((1, "いまの期待値（積の平方根）"), (2, "確率の平均 × 払戻の見込み"))}


def fits(some: pd.DataFrame, minutes: int) -> list[list[object]]:
    return [[f"{minutes}分前", period, *[f"{value:.2f}（{low:.2f}〜{high:.2f}）" for value, low, high in weights(part).values()]] for period, part in split(some).items()]


def main() -> None:
    common.lower_priority()
    kept.use()
    book, chosen, lines, mixed = money.Book.read(), {}, [], []
    for minutes in (last.MINUTES, last.SECOND):
        horses, table = bought.main_tables(minutes)
        some = outsiders.marked(relation.whole(table), horses)
        chosen = chosen or forms(some)                              # 倍率は、発走 14 分前の「作る」で1度だけ測る
        table = outsiders.marked(table[table["ev"] >= LOWEST], horses)
        made = {}
        for name, form in chosen.items():
            made[name] = buy(horses, table, book, form)
            print(minutes, *rows_of(name, made[name])[-1], flush=True)
        now = made["いまの形"]
        lines += [f"## 発走 {minutes} 分前", "", common.table(["形", "期間", "レース", "点", "的中率", "回収率", "95%の幅", "上位5件を除く", "利益（円）", "最大連敗", "最大の落ち込み（円）"], [row for name, bets in made.items() for row in rows_of(name, bets)]), "",
                  "### いまの形に足した組・外した組の回収率と、利益の差", "", common.table(["形", "", *PERIODS], [row for name, bets in made.items() if bets is not now for row in [*swapped(name, now, bets), gained(name, now, bets)]]), "",
                  f"### 払戻は期待値の何倍だったか（期待値 {LOWEST} 以上の組。直す倍率には、14 分前の「作る」の「全部の組」だけを使った）", "", common.table(["見た組", "", *PERIODS], held(some, now)), "",
                  f"### 見込みが低く出る理由（期待値 {LOWEST} 以上の全部の組の平均）", "", common.table(["期間", "", *outsiders.why(some)["含む組"]], reason(some)), ""]
        mixed += fits(some, minutes)
    head = [f"# ばんえい: 人気の無い馬（{outsiders.FROM}番人気以下）を含む組の期待値を直した買い方", "", "`n33_outsider_lines.py` が作る表。直す倍率は「作る」の期間・発走 14 分前の全部の組だけで測った。試した形は4つ。3期間とも、もう見た期間。1点 100 円。", ""]
    tail = ["## 期待値の作り方を替えたほうがよいか（全部の組での当てはめの重み。大きいほど、実際の払戻をよく説明する）", "", common.table(["買う時刻", "期間", "いまの期待値（積の平方根）", "確率の平均 × 払戻の見込み"], mixed), ""]
    (runs.FOLDER / "15-人気の無い馬を含む組.md").write_text("\n".join([*head, *lines, *tail]), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
