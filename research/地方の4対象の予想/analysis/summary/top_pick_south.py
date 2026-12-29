"""◎ の選び方の比べのための、南関東の「馬の表」を、保存済みの研究の表から作る（学習しない・研究の表を作り直さない）。

    PYTHONUTF8=1 OMP_NUM_THREADS=4 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/summary/top_pick_south.py" < /dev/null

列の出どころ（どれも発走 14 分前の発表分。3期間 = 作る・選ぶ・最後）:
- 馬・odds・finish・win_pay・place_pay … south/data/seen/horses-K14.parquet（seen.py が、作る＋選ぶと最後の盤 board.build をまとめたもの）。
  odds は列 win（買う時刻の単勝。strategy に odds として渡している列）、払戻は win_payout・place_payout（印ごとの成績 backtest.marks_table と同じ列）。
  発表が 20 分より古いレース（盤の old）は、研究の決まり（base.STALE_MINUTES）のとおり「買う時刻のオッズが無い」ものとし、odds・p_market・p_mix を空にする。
- p_market … 単勝オッズの逆数を、レースの中で足して 1 にしたもの（a08_deck.market_columns の m_prob と同じ式）。
- p_own … 能力の予想 a_lgb_win（前の研究の a03_ability。材料は特徴量の表の f_ の列だけで、そのレースのオッズ・人気・票数は入っていない。
  過去のレースの確定オッズと人気は入っている）を、レースの中で足して 1 にしたもの。
- p_mix … 決めた方式が strategy.decide に渡している勝つ確率 p（seen.given。単勝の候補の p = 予想・締め切りの見立ての市場・枠連から読んだ強さを混ぜたもの）。
  単勝の期待値と ◎ は、この確率で決まる。
- live_mark … 決めた方式の判断（backtest.decisions = strategy.decide）の印。買い目が保存分と同じことを、確かめで seen.confirm に通す。
  オッズが古くて見送るレースにも、決めた方式は古いオッズからの予想（盤の p_close）で印を付けるので、その印は残す。
- 買う時刻のオッズの記録が無いレースは、盤に無いので、前の研究の特徴量の表と能力の予想から馬と結果だけを足す（odds・p_market・p_mix・印は空）。
走らなかった馬（発走除外・競走除外）は落とし、3つの確率は残った馬の中で足して 1 にし直す。
出力: 印の比べ/horses-南関東.parquet と、確かめ（標準出力）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
for folder in (ANALYSIS, ANALYSIS / "south", Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import setup  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import chosen  # noqa: E402
import common  # noqa: E402
import odds  # noqa: E402
import pandas as pd  # noqa: E402
import seen  # noqa: E402
import top_pick  # noqa: E402

MINUTES = base.MAIN_MINUTES
KEYS = ["race_id", "horse_no"]
CHANCES = ("p_market", "p_own", "p_mix")
RESULT = ["ran", "finish", "win_payout", "place_payout"]
ABILITY = "lgb_win"
OUT = base.REPORTS / "印の比べ" / f"horses-{setup.TARGET}.parquet"
#: 答え合わせに使う、既にある文書の「印ごと（全レース）」の表（期間 → ファイル）。見出しは「### <期間>: 印・推奨度・見送りの理由（14 分前）」。
DOCUMENTS = {"作る": setup.OUT / "12-選んだ形の成績.md", "選ぶ": setup.OUT / "12-選んだ形の成績.md", "最後": base.REPORTS / "最後の評価" / f"{setup.TARGET}.md"}
MARK_TABLE = "#### 印ごと（全レース）"


def shares(table: pd.DataFrame) -> pd.DataFrame:
    """3つの確率を、レースの中で足して 1 にする（欠けのあるレースは空のまま）。"""
    out = table.copy()
    for name in CHANCES:
        out[name] = out[name] / out[name].groupby(out["race_id"]).transform(lambda part: part.sum(min_count=len(part)))
    return out


def board() -> pd.DataFrame:
    """買う時刻にオッズのあったレースの馬（盤）。オッズが古くて見送るレースも入るが、そのオッズは「無い」ものとして空にする。"""
    table = seen.horses(MINUTES)[[*KEYS, "race_date", "win", f"a_{ABILITY}", *RESULT, "old"]]
    return table.assign(win=table["win"].where(~table["old"])).drop(columns="old").rename(columns={"win": "odds", f"a_{ABILITY}": "own"})


def without_odds(known: set[str]) -> pd.DataFrame:
    """買う時刻のオッズの記録が無いレースの馬と結果（盤と同じ元 = 前の研究の特徴量の表と能力の予想）。中止のレースは馬がいないので入らない。"""
    ids = sorted(set(seen.races()["race_id"]) - known)
    rows = pd.read_parquet(common.FEATURES, columns=[*KEYS, "race_date", *RESULT], filters=[("race_id", "in", ids)])
    own = pd.read_parquet(common.DATA / f"ability-{ABILITY}.parquet", filters=[("race_id", "in", ids)]).rename(columns={"score": "own"})
    return rows.assign(race_date=rows["race_date"].astype(str).str[:10]).merge(own, on=KEYS, how="left", validate="one_to_one")


def decided_chances(given: backtest.Inputs) -> pd.DataFrame:
    """決めた方式が判断に渡している、馬ごとの勝つ確率。"""
    table = pd.concat(given.horses, names=["race_id", "row"]).reset_index("race_id")
    return table[[*KEYS, "p"]].rename(columns={"p": "p_mix"}).astype({"horse_no": "int64"})


def marks(given: backtest.Inputs) -> pd.DataFrame:
    """決めた方式の印（馬番ごと）。見送りのレースにも印は付く。"""
    made, _ = backtest.decisions(given, seen.races(), chosen.RULE)
    rows = [(one.race_id, number, mark) for one in made for number, mark in one.marks.items()]
    return pd.DataFrame(rows, columns=[*KEYS, "live_mark"])


def horses() -> pd.DataFrame:
    """馬の表（top_pick.COLUMNS）。1行 = 1レースの、走った1頭。"""
    seen.opened.confirm(setup.TARGET)          # 親が開けた記録があるときだけ、最後の期間の表を読む（門は開けない・記録も増やさない）
    given, seen_rows = seen.given(MINUTES), board()
    table = pd.concat([seen_rows, without_odds(set(seen_rows["race_id"]))], ignore_index=True).astype({"horse_no": "int64"})
    table = table.merge(decided_chances(given), on=KEYS, how="left", validate="one_to_one").merge(marks(given), on=KEYS, how="left", validate="one_to_one")
    periods = {date: base.period_of(setup.TARGET, date) for date in table["race_date"].unique()}
    table = table.assign(period=table["race_date"].map(periods), p_market=1.0 / table["odds"], p_own=table["own"], p_mix=table["p_mix"].where(table["odds"].notna()),
                         finish=table["finish"].where(table["finish"] > 0),
                         win_pay=table["win_payout"].fillna(0).astype(float), place_pay=table["place_payout"].fillna(0).astype(float), live_mark=table["live_mark"].fillna(""))
    table = shares(table[table["ran"].astype(bool)])
    return table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)[list(top_pick.COLUMNS)]


def missing(table: pd.DataFrame) -> pd.DataFrame:
    """期間ごとのレース数・頭数と、欠けのあるレースの数。"""
    race = table.groupby("race_id")
    flags = pd.DataFrame({"period": race["period"].first(), "頭数": race.size(), **{f"{name}の欠け": race[name].apply(lambda part: part.isna().any()) for name in ("odds", *CHANCES)},
                          "着順の無い馬がいる": race["finish"].apply(lambda part: part.isna().any()), "単勝の払戻が無い": race["win_pay"].max() <= 0, "複勝の払戻が無い": race["place_pay"].max() <= 0,
                          "印が無い": race["live_mark"].apply(lambda part: (part == "").all())})
    return flags.assign(レース=1).groupby("period", sort=False).sum()[["レース", "頭数", *[name for name in flags.columns if name not in ("period", "頭数")]]]


def whole_races(table: pd.DataFrame) -> str:
    """対象の全レースと、表に入らなかったレース・オッズが古いレースの数（期間ごと）。"""
    races, old = seen.races(), seen.horses(MINUTES)
    stale = set(old.loc[old["old"], "race_id"])
    out = []
    for period, some in races.groupby("period", sort=False):
        ids = set(some["race_id"])
        out.append(f"{period}: 全 {len(ids):,}・表に無い（走った馬がいない = 中止など） {len(ids - set(table['race_id'])):,}・オッズが古い（表にはいるが odds は空） {len(ids & stale):,}")
    return " / ".join(out)


def documented(period: str) -> dict[str, list[str]]:
    """既にある文書の、印ごと（全レース）の表（印 → 頭数・勝率・連対率・3着以内率・単勝の回収率・複勝の回収率…）。"""
    text = DOCUMENTS[period].read_text(encoding="utf-8")
    text = text[text.index(f"### {period}: 印・推奨度・見送りの理由（{MINUTES} 分前）"):]
    lines = text[text.index(MARK_TABLE):].splitlines()
    start = next(at for at, line in enumerate(lines) if line.startswith("| 印 |"))
    rows = {}
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows[cells[0]] = cells[1:]
    return rows


def counted(part: pd.DataFrame) -> list[str]:
    """backtest.marks_table と同じ並びの、頭数・勝率・連対率・3着以内率・単勝と複勝の回収率。"""
    rates = [(part["finish"] <= place).mean() for place in (1, 2, 3)]
    return [f"{len(part):,}", *[common.pct(rate) for rate in rates], common.pct(part["win_pay"].mean() / 100), common.pct(part["place_pay"].mean() / 100)]


def compare(table: pd.DataFrame) -> None:
    """既にある文書の印ごとの成績（全部の印）と、この表から数えた値を並べる。文書の表は、オッズが古いレースを数えていない（印を、古くない盤とつないで数えているため）。"""
    fresh = table[table["odds"].notna()]
    for period in DOCUMENTS:
        for mark, written in documented(period).items():
            mine = counted(fresh[(fresh["period"] == period) & (fresh["live_mark"] == mark)])
            print(f"  {period} {mark}: この表 {mine}・文書 {written[:len(mine)]}・{'同じ' if mine == written[:len(mine)] else '違う'}")


def announced() -> pd.DataFrame:
    """共通の部品（odds.live）が、発表の元データからじかに読んだ、買う時刻の単勝（古いレースは入らない）。"""
    parts = [odds.live(setup.TARGET, period, MINUTES)[0] for period in ("作る＋選ぶ", seen.LAST)]
    return pd.concat(parts, ignore_index=True)[[*KEYS, "win"]].astype({"horse_no": "int64"})


def compare_odds(table: pd.DataFrame) -> None:
    """odds の列が買う時刻の単勝かを、別の道（odds.live）と、保存済みの単勝の買い目のオッズで確かめる。"""
    both = table[table["odds"].notna()].merge(announced(), on=KEYS, how="left")
    same = (both["odds"] - both["win"]).abs() < 1e-9
    print(f"   odds.live と同じ {int(same.sum()):,} 頭・違う {int((~same & both['win'].notna()).sum()):,} 頭・odds.live に無い {int(both['win'].isna().sum()):,} 頭（オッズのある {len(both):,} 頭のうち）")
    bets = seen.saved_bets(MINUTES)
    single = bets.loc[bets["ticket"] == "単勝", ["race_id", "a", "odds"]].rename(columns={"a": "horse_no", "odds": "bet_odds"}).astype({"horse_no": "int64"})
    held = single.merge(table[[*KEYS, "odds", "live_mark"]], on=KEYS, how="left")
    print(f"   保存済みの単勝の買い目 {len(single):,} 点: 表にいる（走った） {int(held['odds'].notna().sum()):,}・オッズが同じ {int(((held['odds'] - held['bet_odds']).abs() < 1e-9).sum()):,}"
          f"・その馬が ◎ {int((held['live_mark'] == top_pick.TOP_MARK).sum()):,}")


def check(table: pd.DataFrame) -> None:
    """確かめを標準出力に出す。"""
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.unicode.east_asian_width", True)
    print("1. 期間ごとのレース数・頭数と、欠けのあるレースの数")
    print(missing(table).to_string())
    print(f"   対象の全レース（中止も入る）… {whole_races(table)}")
    print("2. レースごとの確率の合計と 1 のずれの最大（欠けのあるレースを除く）")
    sums = table.groupby("race_id")[list(CHANCES)].sum(min_count=1)
    print("  ", {name: float((sums[name] - 1).abs().max()) for name in CHANCES})
    print("3. 既にある文書（south/12-選んだ形の成績.md・最後の評価/南関東.md）の「印ごと（全レース）」との突き合わせ（頭数・勝率・連対率・3着以内率・単勝の回収率・複勝の回収率。odds のあるレース）")
    compare(table)
    print(f"   決めた方式の買い目 {seen.confirm(MINUTES):,} 点は、保存分（data/bets-{setup.TARGET}-<期間>-K{MINUTES}.parquet）と全部同じ")
    compare_odds(table)
    print("4. 勝ち馬が1頭のレース・単勝の払戻のあるレースの割合")
    race = table.groupby("race_id")
    winners, pays = race["finish"].apply(lambda part: int((part == 1).sum())), race["win_pay"].max() > 0
    period = race["period"].first()
    print(pd.DataFrame({"勝ち馬が1頭": winners == 1, "勝ち馬が2頭以上": winners > 1, "勝ち馬なし": winners == 0, "単勝の払戻あり": pays}).groupby(period, sort=False).mean().to_string())
    odd = table[(table["finish"] == 1) != (table["win_pay"] > 0)]
    print(f"   1着と単勝の払戻が食い違う馬: {len(odd)} 頭")


def main() -> None:
    table = horses()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)
    print(f"書きました: {OUT}（{len(table):,} 頭・{table['race_id'].nunique():,} レース）")
    check(table)


if __name__ == "__main__":
    main()
