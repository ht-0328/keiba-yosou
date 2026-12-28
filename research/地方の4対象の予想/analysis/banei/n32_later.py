"""並行記録に残ったばんえいの買い目を、先に決めた確かめ（checks.py）で数え、もう見た3期間と並べる。

    n32_later.py                        … 並行記録（parallel/run.py）の、最後に完了した回の日までを数える
    set LOCAL4_PARALLEL=2027-04-01      … 日を自分で決めるときだけ入れる（「終わりの日の次の日」）

並行記録を流し終えたあとに使う（動いている間は、作業の表が書きかけなので止まる。run.py の「あとの段」は鍵を持ったまま流れるので、そこには入れられない）。台帳も、並行記録の作業の表も、読むだけで変えない。買い目と印は台帳のもの、見込み（確率・期待値・払戻）は、決めた方式と同じ道すじで作り直した組の表から付ける。
前もって n31_analysis.py を流しておく（もう見た3期間の値を読む）。
出力: banei/14-これからの確かめ.md（並行記録の作業の置き場ではなく、研究の置き場）
"""

from __future__ import annotations

import msvcrt
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "parallel"))

import runs
import b01_extract
import base
import bought
import checks
import closing
import common
import evaluate_final as last
import kept
import ledger
import money
import outsiders
import pipeline
import places
import relation
import run
import settle
import slices
import swings

NOW = "これから"
KEYS = ["race_id", "ticket", "a", "b", "c"]
PAST = places.ORIGINAL / "banei"
FEW_DAYS = 10                         # 開催日がこれより少ないうちは、回収率の幅を出さない（日を引き直して作る幅なので、狭く見えてしまう）
HEAD = ["見た組", "買ったレース", "点", "当たり", "的中率", "回収率", "95%の幅", "上位5件を除く", "利益（円）"]


def last_end(path: Path = run.RECORD) -> str:
    """並行記録の、最後に完了した回の「終わりの日の次の日」。"""
    rows = pd.read_csv(path, encoding="utf-8-sig", dtype=str) if path.exists() else pd.DataFrame(columns=["結果", "終わりの日の次の日"])
    done = rows.loc[rows["結果"] == run.DONE, "終わりの日の次の日"]
    if done.empty:
        raise SystemExit("並行記録（parallel/run.py）の完了した回が、まだありません")
    return done.iloc[-1]


def again(end: str) -> int:
    """環境変数を入れて、このファイルを流し直し、終わりの番号を返す（読む表の置き場は、python を始めたときの環境変数で決まるため）。"""
    return subprocess.run([sys.executable, "-u", "-W", "ignore", __file__], env=os.environ | {"LOCAL4_PARALLEL": end}, stdin=subprocess.DEVNULL).returncode


def must_be_idle() -> None:
    """並行記録が動いていれば止まる。鍵（run.LOCK）は確かめるだけで、すぐ返す。"""
    lock = run.only_one(run.LOCK)
    if lock is None:
        raise SystemExit("並行記録（parallel/run.py）が動いています。終わってから流してください")
    with lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def recorded(rows: pd.DataFrame, horses: pd.DataFrame, table: pd.DataFrame, book: money.Book) -> pd.DataFrame:
    """台帳の行（ばんえい・1つの買う時刻）から、結果の出たレースの買った組の表。見込みと、確かめに要るレースの条件を付ける。"""
    done = rows[(rows["券種"] != "") & rows["race_id"].isin(set(book.payouts["race_id"]))].rename(columns={"券種": "ticket", "金額": "stake", "開催日": "date", "推奨度": "confidence"})
    hats = table[[*KEYS, "p", "ev", "odds_hat"]].rename(columns={"odds_hat": "odds"}).astype({"a": int, "b": int, "c": int})
    out = money.settle(done[[*KEYS, "stake", "date", "confidence", "印"]], book).merge(hats, on=KEYS, how="left", validate="one_to_one")
    rank = horses.assign(rank=horses.groupby("race_id")["win"].rank(method="first")).set_index(["race_id", "horse_no"])["rank"]
    top = out["印"].str.extract(r"◎(\d+)", expand=False).astype(int)
    return out.assign(期間=NOW, back=out["payout"] / 100, hit=out["paid"] > 0, **{checks.TOP: [rank.get(key, np.nan) for key in zip(out["race_id"], top)], checks.ODDS: out["race_id"].map(horses.groupby("race_id")["win"].min())})


def closing_odds(bets: pd.DataFrame) -> pd.DataFrame:
    """並行記録の元DB の写しから、買ったレースの締め切りのオッズを取り出す（表は仮の置き場に作り、終わったら消す）。"""
    con, held, year = duckdb.connect(str(base.NV_COPY), read_only=True), base.DATA, b01_extract.ODDS_FROM
    con.execute(f"SET threads = {runs.THREADS}")
    with tempfile.TemporaryDirectory() as folder:
        base.DATA, b01_extract.ODDS_FROM = Path(folder), places.START[:4]
        try:
            b01_extract.final_odds(con, bets[["race_id"]].drop_duplicates(), closing.TICKETS)
            return closing.pick(bets, base.DATA)
        finally:
            base.DATA, b01_extract.ODDS_FROM = held, year
            con.close()


def results(bets: pd.DataFrame) -> list[list[object]]:
    """全体と券種ごとの成績。"""
    some, rows = bets[bets["stake"] > 0], []
    for title, part in [("全部", some), *[(ticket, some[some["ticket"] == ticket]) for ticket in closing.TICKETS]]:
        if part.empty:
            continue
        found = slices.row_of(part)
        rows.append([title, found["レース"], found["点"], int(part["hit"].sum()), common.pct(found["的中率"]), common.pct(found["回収率"]), "－" if part["date"].nunique() < FEW_DAYS else "〜".join(common.pct(value, 0) for value in slices.interval(part)), common.pct(settle.without_top(part, 5)), f"{found['利益']:+,.0f}"])
    return rows


def compared(bets: pd.DataFrame, some: pd.DataFrame, minutes: int) -> list[list[object]]:
    """先に決めた確かめを、もう見た3期間と並べる。"""
    past, now = pd.read_csv(PAST / f"13-先に決めた確かめ-K{minutes}.csv", encoding="utf-8-sig").set_index("確かめ"), checks.values(bets, some)
    show = lambda name, value: "－" if pd.isna(value) else f"{value:.2f}" if "÷" in name else common.pct(value) if name == checks.WIDE else f"{value * 100:+.0f}点"
    return [[name, *[show(name, past.loc[name, f"値 {period}"]) for period in slices.PERIODS], show(name, now[name][1]), f"{now[name][0]:,}"] for name in checks.NAMES]


def swung(bets: pd.DataFrame, minutes: int) -> list[list[object]]:
    """最大連敗と最大の落ち込みを、もう見た3期間と同じ力で同じ数のレースを買ったときの目安と並べる。"""
    races, past = bought.per_race(bets), pd.read_parquet(PAST / "data" / f"per-race-K{minutes}.parquet")
    world, fell = swings.drawn(past, len(races)), swings.falls(races, 1)
    real = {"連敗": int(swings.longest(~races["hit"].to_numpy()[None, :])[0]), "落ち込み": fell[0]["落ち込み"] if fell else 0.0}
    return [[f"最大の{name}", f"{real[name]:,.0f}", f"{np.quantile(world[name], .5):,.0f}", f"{np.quantile(world[name], .95):,.0f}", common.pct((world[name] >= real[name]).mean(), 0)] for name in real]


def one(rows: pd.DataFrame, minutes: int, book: money.Book) -> list[str]:
    """1つの買う時刻の報告。"""
    horses, table = pipeline.tables("最後", minutes, last.SEEDS, places.START[:7])[last.FORM]
    first = places.START.replace("-", "")
    horses = horses[horses["race_id"].str[:8] >= first]
    some = outsiders.marked(relation.whole(table[table["race_id"].str[:8] >= first]), horses)
    bets = recorded(rows, horses, table, book)
    if bets.empty:
        return [f"## 発走 {minutes} 分前", "", "結果の出たレースの買い目が、まだありません。", ""]
    lost = int(bets.loc[bets["stake"] > 0, ["p", checks.TOP, checks.ODDS]].isna().any(axis=1).sum())
    bets = closing.with_close(bets, closing_odds(bets), strict=False)
    return [f"## 発走 {minutes} 分前", "", f"- 台帳のレース {rows['race_id'].nunique()}・結果の出た、買ったレース {bets['race_id'].nunique()}（{bets['date'].min()}〜{bets['date'].max()}）", f"- 作り直した表に、見込みか人気が見つからない買い目: {lost} 点（0 でなければ、台帳のあとで材料が直っている。食い違い.csv を見る）", "",
            common.table(HEAD, results(bets)), "", "### 先に決めた確かめ（条件の値は、残りとの回収率の差）", "", common.table(["確かめ", *slices.PERIODS, NOW, "これからの数"], compared(bets, some, minutes)), "",
            "### 連敗と落ち込み（もう見た3期間と同じ力で、同じ数のレースを買ったときと比べる）", "", common.table(["", NOW, "目安の真ん中", "20回に1回の悪さ", "これと同じか、もっと悪くなる割合"], swung(bets, minutes)), ""]


def main() -> None:
    must_be_idle()
    if not base.PARALLEL_END:
        sys.exit(again(last_end()))
    end = places.must_be_parallel()
    common.lower_priority()
    kept.opened.confirm(base.BANEI)            # 作業の写しの門は、並行記録が開けてある。ここでは記録を増やさない
    rows = ledger.Ledger(places.OUT, "", datetime.now()).read()
    rows = rows[(rows["方式"] == places.MAIN_METHOD) & (rows["対象"] == base.BANEI) & (rows["開催日"] < end)]
    if rows.empty:
        raise SystemExit("並行記録の台帳に、ばんえいの記録がまだありません（parallel/run.py を先に流す）")
    book, lines = money.Book.read(), []
    for minutes in places.MINUTES:
        lines += one(rows[rows["分前"] == minutes], minutes, book)
    text = [f"# ばんえい: これからの確かめ（{places.START}〜{rows['開催日'].max()}）", "", "- 有力候補（決めた方式）を、並行記録の台帳にある買い目だけで数えた。確かめの中身は先に決めたもの（`checks.py`）で、結果を見て変えない。最後の1行だけは 2026-12-29 に足したので、12月28日を数えない。",
            "- 何レースたまれば何が言えるかは `13-有力候補の付表.md` の付表8。それより少ないうちは、良し悪しを言わない。", "", *lines]
    must_be_idle()                             # 数えている間に並行記録が始まっていたら、書きかけの表を読んだかもしれないので、書かずに止まる
    (PAST / "14-これからの確かめ.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("書きました", PAST / "14-これからの確かめ.md", flush=True)


if __name__ == "__main__":
    main()
