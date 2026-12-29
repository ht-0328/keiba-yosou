"""◎ の選び方の比べのための、ばんえいの「馬の表」を、保存済みの研究の表から作る（学習しない・研究の表を作り直さない）。

    PYTHONUTF8=1 OMP_NUM_THREADS=4 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/summary/top_pick_banei.py" < /dev/null

列の出どころ（どれも発走 14 分前の発表分。3期間 = 作る・選ぶ・最後）:
- 馬・finish … 材料の表 banei/data/features-最後.parquet（確定した出走の表から作ったもの。2026-03 までの部分は features.parquet と同じ）の、対象のレースの走った馬と着順。
- odds … オッズを使う形の馬の表の win（作る・選ぶは banei/data/main-mix-horses.parquet、最後は有力候補の写しの main-mix-最後-horses.parquet。
  どちらも pipeline.tables の「混ぜる」の馬の表 = オッズを使う形）。オッズが古いか無いレースは、この表に無いので空。
- p_market … 単勝オッズの逆数を、レースの中で足して 1 にしたもの（stage2.log_share の now と同じ作り）。
- p_mix … オッズを使う形の2段目の勝つ確率 p（買う時刻の市場と独自予想を、月ごとに学んだ重みで合わせたもの）。決めた方式は、この確率の順に ◎○▲ を付け、消の割安さもこれで出す。
  単勝を買うかどうかの線に使う確率は、この p と p_own の平均（n12_blend.blend）。
- p_own … オッズを使わない形の2段目の勝つ確率（stage2.FIRST_BLIND = 1段目の a1・crowd・f1 だけ）。馬の表の a1・crowd・f1 に、残してある月ごとの重み（有力候補の写しの weights*.parquet の
  「使わない・1着」）を掛けて softmax する（n06_stage2.walk の blind と同じ式。作る・選ぶでは、保存済みの main-blind-horses.parquet の p と同じ値になることを確かめる）。
  1段目の材料（groups.json）に、そのレースのオッズ・人気・票数は無い（過去の走の人気と確定オッズ、当日の 30 分より前に発走したレースの結果は入っている）。
- win_pay・place_pay … money.settle で 100 円ずつ精算した払戻（印ごとの成績を作る backtest.mark_table と同じ部品と同じ払戻の表）。その券種の払戻が無いレース（発売なし）は空。
- live_mark … 決めた方式（strategy.decide）の印。保存済みの馬の表と組の表から作り直す（買い目が保存済みの bets-ばんえい-*.parquet と同じになることを確かめる）。
  オッズが古いか無いレースの印（オッズを使わない形の控えの表で付ける）は、控えの表が保存されていないので空。
走らなかった馬（取消・除外）は落とし、3つの確率は残った馬の中で足して 1 にし直す。
出力: 印の比べ/horses-ばんえい.parquet と、確かめ（標準出力）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
for folder in (ANALYSIS, ANALYSIS / "banei", Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import money  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import stage2  # noqa: E402
import strategy  # noqa: E402
import top_pick  # noqa: E402

TARGET = base.BANEI
MINUTES = base.MAIN_MINUTES
KEYS = ["race_id", "horse_no"]
CHANCES = ("p_market", "p_own", "p_mix")
BET_KEYS = ["race_id", "ticket", "a", "b", "c", "stake"]
NOT_RUN = (1, 2, 3)          # 異常区分: 取消・発走除外・競走除外（backtest.mark_table と同じ）
FOLDER = base.REPORTS / "banei"
MINE = FOLDER / "data"
#: 有力候補の写し（決めた方式を作り直せる形で残したもの。最後の期間の途中の表と、2段目の重みはここにだけある）。
KEPT = FOLDER / "有力候補" / "reports" / "地方の4対象の予想" / "banei" / "data"
#: 期間のまとまり → （オッズを使う形の馬の表, 混ぜた組の表, 2段目の月ごとの重み）
SOURCES = {"作る＋選ぶ": (MINE / "main-mix-horses.parquet", MINE / "cand-main-mix.parquet", KEPT / "weights.parquet"),
           "最後": (KEPT / "main-mix-最後-horses.parquet", KEPT / "cand-main-mix-最後.parquet", KEPT / "weights-最後.parquet")}
FEATURES = MINE / "features-最後.parquet"
BLIND = MINE / "main-blind-horses.parquet"
OUT = base.REPORTS / "印の比べ" / f"horses-{TARGET}.parquet"
#: 答え合わせに使う、既にある文書（印の付け替えの後の、◎ の成績）。
DOCUMENT = "12-印の付け替え.md"
BOUGHT, EVERY = "買ったレースだけ", "全レース（見送りも入る）"


def chance(score: pd.Series, race: pd.Series) -> pd.Series:
    """点数の、レースの中の softmax（ability.softmax と同じ）。"""
    weight = np.exp(score - score.groupby(race).transform("max"))
    return weight / weight.groupby(race).transform("sum")


def shares(table: pd.DataFrame) -> pd.DataFrame:
    """3つの確率を、レースの中で足して 1 にする（欠けのあるレースは空のまま）。"""
    out = table.copy()
    for name in CHANCES:
        out[name] = out[name] / out[name].groupby(out["race_id"]).transform(lambda part: part.sum(min_count=len(part)))
    return out


def seen() -> pd.DataFrame:
    """オッズを使う形の馬の表（3期間。買う時刻に売っていた馬）。"""
    return pd.concat([pd.read_parquet(path) for path, _, _ in SOURCES.values()], ignore_index=True)


def own(table: pd.DataFrame) -> pd.Series:
    """オッズを使わない形の勝つ確率。馬の表の1段目の点数に、その月の重み（その月より前のレースで決めて残してあるもの）を掛ける。"""
    weights = pd.concat([pd.read_parquet(path) for _, _, path in SOURCES.values()], ignore_index=True)
    blind = weights[(weights["形"] == "使わない") & (weights["段"] == "1着")].pivot(index="月", columns="入力", values="重み")
    month = table["date"].dt.strftime("%Y-%m")
    score = sum(table[name] * month.map(blind[name]) for name in stage2.FIRST_BLIND)
    return chance(score, table["race_id"])


def decisions(table: pd.DataFrame, book: money.Book) -> list[decision.Decision]:
    """決めた方式の判断（backtest.decisions と同じ回し方。払戻があり、組の表のあるレースだけ）。"""
    finished, wanted = set(book.payouts["race_id"]), list(strategy.PLAN.tickets)
    on_sale = book.sold[(book.sold["sold"] == 1) & book.sold["race_id"].isin(set(table["race_id"]))].groupby("race_id")["ticket"].agg(list)
    out = []
    for _, path, _ in SOURCES.values():
        combos = pd.read_parquet(path, columns=["race_id", "ticket", "a", "b", "c", "p", "ev"], filters=[("ticket", "in", wanted)])
        tables = dict(tuple(combos.groupby("race_id", sort=False)))
        some = table[table["race_id"].isin(tables.keys() & finished)]
        out += [strategy.decide(race_id, part, tables[race_id], on_sale.get(race_id, [])) for race_id, part in some.groupby("race_id", sort=False)]
    return out


def marks_of(made: list[decision.Decision]) -> pd.DataFrame:
    rows = [(one.race_id, number, mark) for one in made for number, mark in one.marks.items()]
    return pd.DataFrame(rows, columns=[*KEYS, "live_mark"])


def runners() -> pd.DataFrame:
    """対象のレースの、走った馬と確定の着順（着の無い馬は空）。"""
    first, end = base.PERIODS[TARGET]["作る"][0], base.PERIODS[TARGET]["最後"][1]
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    ids = set(races.loc[(races["target"] == TARGET) & (races["date"] >= first) & (races["date"] < end), "race_id"])
    table = pd.read_parquet(FEATURES, columns=[*KEYS, "date", "abnormal", "finish"])
    table = table[table["race_id"].isin(ids) & ~table["abnormal"].isin(NOT_RUN)].astype({"horse_no": "int64"})
    table["race_date"] = table["date"].dt.strftime("%Y-%m-%d")
    table["period"] = [base.period_of(TARGET, date) for date in table["race_date"]]
    table["finish"] = table["finish"].where(table["finish"] > 0).astype(float)
    return table[[*KEYS, "race_date", "period", "finish"]].reset_index(drop=True)


def paid(table: pd.DataFrame, book: money.Book, ticket: str) -> np.ndarray:
    """馬ごとの、その券種を 100 円買ったときの払戻（外れ 0・その券種の払戻が1つも無いレースは空）。

    backtest.mark_table は発売の目印のあるレースだけを精算する。ここは、払戻の表にその券種の払戻があるレースを全部精算する
    （発売の目印が欠けているのに確定の払戻はあるレースが「最後」にあり、空にすると ◎ の回収率を数えられないため）。
    """
    held = sorted(set(book.payouts.loc[book.payouts["ticket"] == ticket, "race_id"]) & set(table["race_id"]))
    paying = money.Book(book.payouts, book.refunds, pd.DataFrame({"race_id": held, "ticket": ticket, "sold": 1}))
    bets = table.loc[table["race_id"].isin(held), KEYS].rename(columns={"horse_no": "a"}).assign(ticket=ticket, b=0, c=0, stake=100)
    done = money.settle(bets, paying).set_index(["race_id", "a"])
    back = done["paid"].where(~done["refunded"])
    return back.reindex(pd.MultiIndex.from_frame(table[KEYS])).to_numpy()


def built() -> tuple[pd.DataFrame, pd.DataFrame]:
    """（馬の表, 決めた方式の買い目の表）。馬の表は top_pick.COLUMNS の列で、1行 = 1レースの、走った1頭。"""
    book, table = money.Book.read(), seen()
    made = decisions(table, book)
    back = 1.0 / table["win"]
    table = table.assign(odds=table["win"], p_market=back / back.groupby(table["race_id"]).transform("sum"), p_own=own(table), p_mix=table["p"])
    whole = runners().merge(table[[*KEYS, "odds", *CHANCES]], on=KEYS, how="left", validate="one_to_one").merge(marks_of(made), on=KEYS, how="left", validate="one_to_one")
    whole = shares(whole).fillna({"live_mark": ""})
    for ticket, name in (("単勝", "win_pay"), ("複勝", "place_pay")):
        whole[name] = paid(whole, book, ticket)
    return whole.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)[list(top_pick.COLUMNS)], decision.bet_table(made)


def horses() -> pd.DataFrame:
    """馬の表（top_pick.COLUMNS）。"""
    return built()[0]


def missing(table: pd.DataFrame) -> pd.DataFrame:
    """期間ごとのレース数・頭数と、欠けのあるレースの数。"""
    race = table.groupby("race_id")
    names = ("odds", *CHANCES, "finish", "win_pay", "place_pay")
    flags = pd.DataFrame({"period": race["period"].first(), "頭数": race.size(), **{f"{name}の欠け": race[name].apply(lambda part: part.isna().any()) for name in names},
                          "印（◎）なし": race["live_mark"].apply(lambda part: top_pick.TOP_MARK not in set(part))})
    return flags.assign(レース=1).groupby("period", sort=False).sum()[["レース", "頭数", *[name for name in flags.columns if name not in ("period", "頭数")]]]


def whole_races() -> dict[str, int]:
    """対象の全レースの数（中止も入る）。"""
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    races = races[races["target"] == TARGET]
    return {period: int(((races["date"] >= first) & (races["date"] < end)).sum()) for period, (first, end) in base.PERIODS[TARGET].items()}


def documented(period: str, scope: str) -> list[str]:
    """既にある文書の、◎ の成績（付け替えの後の、頭数・勝率・連対率・3着以内率・単勝の回収率・複勝の回収率）。"""
    text = (FOLDER / DOCUMENT).read_text(encoding="utf-8")
    lines = text[text.index(f"### {period}・{MINUTES} 分前・{scope}"):].splitlines()
    row = next(line for line in lines if line.startswith(f"| {top_pick.TOP_MARK} |"))
    return [cell.split("→")[-1].strip() for cell in row.strip("|").split("|")[1:7]]


def counted(part: pd.DataFrame) -> list[str]:
    """backtest.mark_table と同じ並びの、頭数・勝率・連対率・3着以内率・単勝と複勝の回収率。"""
    rates = [(part["finish"] <= place).mean() for place in (1, 2, 3)]
    return [f"{len(part):,}", *[common.pct(rate) for rate in rates], common.pct(part["win_pay"].mean() / 100), common.pct(part["place_pay"].mean() / 100)]


def same_bets(bets: pd.DataFrame, table: pd.DataFrame) -> None:
    """作り直した買い目が、保存済みの買い目（決めた方式の成績の元）と同じか。"""
    period = bets["race_id"].map(table.drop_duplicates("race_id").set_index("race_id")["period"])
    for name in base.PERIODS[TARGET]:
        old = pd.read_parquet(base.DATA / f"bets-{TARGET}-{name}-K{MINUTES}.parquet")[BET_KEYS]
        both = old.merge(bets.loc[period == name, BET_KEYS], on=BET_KEYS, how="outer", indicator=True)["_merge"]
        print(f"  {name}: 保存済みの買い目 {len(old):,} 点・作り直した買い目 {int((period == name).sum()):,} 点・同じ {int((both == 'both').sum()):,} 点・{'同じ' if (both == 'both').all() else '違う'}")


def compare(table: pd.DataFrame, bets: pd.DataFrame) -> None:
    """既にある文書の ◎ の成績と、この表から数えた値を並べる。"""
    top, bought = table[table["live_mark"] == top_pick.TOP_MARK], set(bets["race_id"])
    for period in ("作る", "選ぶ"):
        mine = top[top["period"] == period]
        for scope, part in ((BOUGHT, mine[mine["race_id"].isin(bought)]), (EVERY, mine)):
            written, found = documented(period, scope), counted(part)
            print(f"  {period}・{scope}: この表 {found}・文書 {written}・{'同じ' if found == written else '違う'}")
    print("   （文書の「全レース」には、オッズが古いか無いレースの印も入る。この表はそのレースの印が空なので、その分だけ頭数が少ない）")


def check(table: pd.DataFrame, bets: pd.DataFrame) -> None:
    """確かめを標準出力に出す。"""
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.unicode.east_asian_width", True)
    print("1. 期間ごとのレース数・頭数と、欠けのあるレースの数")
    print(missing(table).to_string())
    print(f"   対象の全レース（中止も入る）: {whole_races()}・表に無いレースは、材料の表（確定した出走の表）に無いもの")
    print("2. レースごとの確率の合計と 1 のずれの最大（欠けのあるレースを除く）")
    sums = table.groupby("race_id")[list(CHANCES)].sum(min_count=1)
    print("  ", {name: float((sums[name] - 1).abs().max()) for name in CHANCES})
    blind, mine = pd.read_parquet(BLIND, columns=[*KEYS, "p"]).rename(columns={"p": "saved"}), seen()
    both = mine.assign(own=own(mine)).merge(blind, on=KEYS, validate="one_to_one")
    gap = (both["own"] - both["saved"]).abs().max()
    print(f"   p_own の式（残した重み × 1段目の点数）と、保存済みのオッズを使わない形の p（作る・選ぶ・{len(blind):,} 頭）の差の最大: {gap:.3g}")
    print(f"3. 決めた方式の買い目の作り直しと、既にある文書（banei/{DOCUMENT}）の ◎ の成績との突き合わせ")
    same_bets(bets, table)
    compare(table, bets)
    print("4. 勝ち馬が1頭のレース・単勝の払戻のあるレースの割合")
    race = table.groupby("race_id")
    winners, pays = race["finish"].apply(lambda part: int((part == 1).sum())), race["win_pay"].max() > 0
    print(pd.DataFrame({"勝ち馬が1頭": winners == 1, "勝ち馬が2頭以上": winners > 1, "勝ち馬なし": winners == 0, "単勝の払戻あり": pays}).groupby(race["period"].first(), sort=False).mean().to_string())
    odd = table[(table["finish"] == 1) != (table["win_pay"] > 0)]
    print(f"   1着と単勝の払戻が食い違う馬: {len(odd)} 頭")


def main() -> None:
    table, bets = built()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)
    print(f"書きました: {OUT}（{len(table):,} 頭・{table['race_id'].nunique():,} レース）")
    check(table, bets)


if __name__ == "__main__":
    main()
