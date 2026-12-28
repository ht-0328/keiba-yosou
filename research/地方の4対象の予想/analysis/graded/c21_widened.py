"""対象に加える「格の無い中央地方交流の重賞」（佐賀の霧島賞など）の、一覧・境目の表・過去の成績を作る。共有の表は書き換えない。

    python c21_widened.py 表        # 元DB の写しから、広げた分の表を graded/data/広げた分/ に作る（一覧と境目の表もここで書く）
    python c21_widened.py 予想      # 広げた分のレースに、専用の予想を付ける（年ごとに学ぶ。もとのレースの予想が1つも変わらないことも確かめる）
    python c21_widened.py 成績      # 決めた方式を当てて、印・買い目・成績を出す（もとのレースとは混ぜない）

出力は graded/17-対象に加えたレース.md・18-交流重賞の一覧-2016年から.md（と csv）・19-境目で迷ったレース.md（と csv）・20-広げた分の成績.md。
見分け方は targets.py。ここでは、その決まりで共有の races.parquet と違う結果になるレースを取り出す。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import g_common as g
from g_common import base, common

sys.path.append(str(Path(__file__).resolve().parents[1] / "audit"))

import b01_extract  # noqa: E402
import b03_snapshots  # noqa: E402
import targets  # noqa: E402
from 共通 import keys  # noqa: E402

SHARED, OWN = base.DATA, g.DATA
WIDE = OWN / "広げた分"
VENUE = {"30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋", "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋", "50": "園田", "51": "姫路", "54": "高知", "55": "佐賀"}
GRADE = {"A": "JpnI・GI", "B": "JpnII", "C": "JpnIII", "P": "主催者の格 I", "Q": "主催者の格 II", "R": "主催者の格 III", "S": "格の無い重賞", "T": "準重賞", "E": "特別", "": "符号なし"}
SIDE = ("1", "2")
FACTS_YEARS = range(2020, 2027)


def move_to_wide() -> None:
    """この処理の中だけ、読み書きの置き場を広げた分のフォルダへ移す（共有の表には触れない）。"""
    WIDE.mkdir(parents=True, exist_ok=True)
    base.DATA = g.DATA = WIDE


# ---- 表 ----

def field(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """レースごとの、出馬表の中央・地方の頭数。"""
    return con.execute(f"""
        SELECT race_id, count(*) FILTER (base_code IN {SIDE}) AS jra, count(*) FILTER (base_code NOT IN {SIDE}) AS local FROM (
            SELECT {keys.rid_expr()} AS race_id, "東西所属コード" AS base_code FROM se WHERE {b01_extract.WHERE} {keys.latest_qualify((*keys.RACE_KEY, "馬番"))}) GROUP BY 1""").df()


def details(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """一覧に出す、レースの表には無い列（重賞の回次・1着の賞金）。"""
    return con.execute(f"""
        SELECT {keys.rid_expr()} AS race_id, TRY_CAST("重賞回次[第N回]" AS INTEGER) AS edition, TRY_CAST("本賞金_1" AS BIGINT) * 100 AS prize FROM ra WHERE {b01_extract.WHERE} {keys.latest_qualify(keys.RACE_KEY)}""").df()


def listed(races: pd.DataFrame) -> list[list[object]]:
    return [[row.date, VENUE[row.venue], row.race_no, row.name_, GRADE[row.grade], row.symbol, row.distance, int(row.jra), int(row.local), f"第{int(row.edition)}回" if row.edition else "－", f"{int(row.prize) // 10000:,}", "中止" if row.stage == "9" else ""]
            for row in races.rename(columns={"name": "name_"}).itertuples()]


HEAD = ["日付", "競馬場", "R", "レース名", "格の符号の意味", "競走記号", "距離", "中央の馬", "地方の馬", "回次", "1着賞金（万円）", "状態"]


def write_new(changed: pd.DataFrame) -> None:
    rows = [[*line, before, after] for line, before, after in zip(listed(changed), changed["before"], changed["target"])]
    g.write(g_out("17-対象に加えたレース.md"), ["# 交流重賞に加えたレース（格の無い中央地方交流の重賞・2016年〜）", "", f"- {len(changed)} レース。前の対象: {changed.groupby('before').size().to_dict()}。", "- 決まり: 重賞の符号（D・P・Q・R・S）で、出馬表に中央所属の馬がいるレース。",
                                             "", common.table([*HEAD, "前の対象", "新しい対象"], rows), "", "race_id:", "", "```", *[f"{row.race_id} {row.before} → {row.target}" for row in changed.itertuples()], "```"])


def write_all(races: pd.DataFrame) -> None:
    """全部の交流重賞を、レース名 × 年の表（抜けが目で分かる形）と、1行ずつの表で書く。"""
    races = races.assign(year=races["date"].str[:4], label=races["name"].str.replace("　", " "))
    cell = races.assign(text=races["date"].str[5:] + " " + races["venue"].map(VENUE) + np.where(races["stage"] == "9", "（中止）", ""))
    grid = cell.groupby(["label", "year"])["text"].agg("・".join).unstack("year").fillna("")
    order = cell.groupby("label")["date"].agg(lambda dates: sorted(dates.str[5:])[len(dates) // 2]).sort_values().index          # 開催の月日の真ん中の順
    grid, grades = grid.loc[order], cell.groupby("label")["grade"].agg(lambda part: GRADE[part.iloc[-1]])
    count = races.assign(kind=np.where(races["grade"].isin(targets.EXCHANGE_GRADES), races["grade"].map(GRADE), "格の無い重賞")).pivot_table(index="year", columns="kind", values="race_id", aggfunc="size").fillna(0).astype(int)
    g.write(g_out("18-交流重賞の一覧-2016年から.md"), [
        "# 交流重賞の一覧（2016年〜2026年・格の無いものを含む）", "", f"- 全部で {len(races)} レース（中止と、写しに結果の無いレースも入る）。", "", "## 年ごとの数", "",
        common.table(["年", *count.columns, "計"], [[year, *row, int(sum(row))] for year, row in zip(count.index, count.to_numpy())]), "", "## レース名 × 年（日付と競馬場）", "",
        "- 名前が変わったレースは、別の行になる。空の欄は、その年に無かったか、名前か格が変わったか、写しに無いか。", "", common.table(["レース名", "格", *grid.columns], [[name, grades[name], *grid.loc[name]] for name in grid.index]), "",
        "## 1行ずつ", "", common.table(HEAD, listed(races))])
    races[["race_id", "date", "venue", "race_no", "name", "subtitle", "grade", "symbol", "condition", "distance", "jra", "local", "edition", "prize", "stage"]].to_csv(g_out("18-交流重賞の一覧-2016年から.csv"), index=False, encoding="utf-8-sig")


def border(races: pd.DataFrame) -> dict[str, tuple[str, pd.DataFrame]]:
    """境目で迷ったレース: 見出し → （入れた・入れない理由, レース）。"""
    known = races[races["venue"].between("30", "61")]
    stakes, out, name = known["grade"].isin(targets.STAKES_GRADES), known["target"] != base.GRADED, known["name"].fillna("")
    kyushu = known["symbol"].str.startswith("M")
    return {
        "入れた: 競走記号が「地方だけの交流」なのに、中央の馬が出た重賞": ("重賞の符号が付き、中央の馬が実際に出ている。副題にも中央（ＪＲＡ）の名がある。記号のほうが間違いと見た。", known[stakes & ~out & ~known["symbol"].str.endswith("1")]),
        "入れた: 九州産馬だけの重賞（たんぽぽ賞・霧島賞）": ("どちらも重賞の符号と回次があり、毎年、中央の馬が出ている。霧島賞だけでなく、同じ形のたんぽぽ賞も入れた。", known[stakes & ~out & kyushu]),
        "入れない: 競走記号は「中央の馬が出られる」だが、中央の馬がいない重賞": ("ほかの年の記号は「地方だけの交流」で、出た馬は全部地方の馬。記号のほうが間違いと見た。", known[stakes & out & known["symbol"].str.endswith("1")]),
        "入れない: 中央の馬が出る準重賞": ("準重賞は重賞ではない。出走条件が「Ａ２・Ｂ１の選定馬」のようにクラスで決まる、条件交流の上のもの。", known[(known["grade"] == "T") & (known["jra"] > 0)]),
        "入れない: 準重賞と同じ名前で、別の年は特別になっているもの": ("上の準重賞と同じ競走。出走条件もクラスで決まる。", known[(known["grade"] == "E") & (known["jra"] > 0) & (known["prize"] >= 6_000_000)]),
        "入れない: 九州産馬の特別（えびの・大隅・ノカイドウ・ミヤマキリシマ）": ("重賞の符号も回次も無い特別競走。", known[(known["grade"] == "E") & (known["jra"] > 0) & kyushu]),
    }


def write_border(races: pd.DataFrame) -> None:
    groups = border(races)
    flat = races[races["venue"].between("30", "61")]
    ordinary = flat[(flat["target"] != base.GRADED) & (flat["jra"] > 0) & flat["grade"].isin(["E", ""])]
    lines = ["# 境目で迷ったレース（2016年〜）", "", "- 交流重賞に入れるか迷ったものと、そう決めた理由。違うと思うものがあれば、見出しの名前で言ってもらえれば直せる。", ""]
    for title, (reason, part) in groups.items():
        lines += [f"## {title}（{len(part)} レース）", "", f"- {reason}", "", common.table(HEAD, listed(part.sort_values(["name", "date"]))), ""]
    lines += [f"## 入れない: ふつうの条件交流（{len(ordinary)} レース）", "", "- 特別競走か、名前の無い競走で、クラスで出走馬を決める。上の2つ（準重賞と同じ名前・九州産の特別）もここに含む。1行ずつは csv にある。1着賞金の中央と最大（万円）を年ごとに。", "",
              common.table(["年", "レース", "賞金の中央", "賞金の最大"], [[year, len(part), f"{part['prize'].median() / 10000:,.0f}", f"{part['prize'].max() / 10000:,.0f}"] for year, part in ordinary.groupby(ordinary["date"].str[:4])])]
    g.write(g_out("19-境目で迷ったレース.md"), lines)
    pd.concat([part.assign(区分=title) for title, (_, part) in groups.items()] + [ordinary.assign(区分="ふつうの条件交流")])[["区分", "race_id", "date", "venue", "race_no", "name", "grade", "symbol", "condition", "distance", "jra", "local", "prize"]].to_csv(
        g_out("19-境目で迷ったレース.csv"), index=False, encoding="utf-8-sig")


def g_out(name: str) -> Path:
    return g.OUT / name


def make_tables() -> None:
    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    con.execute("SET threads = 4")
    races = b01_extract.races(con)
    old = pd.read_parquet(SHARED / "races.parquet")
    same = [name for name in old.columns if name != "target"]
    if not races[same].equals(old[same]):
        raise ValueError("作り直したレースの表が、対象の列のほかでも、今の共有の表と違う")
    races["before"] = old["target"]
    changed = races[races["before"] != races["target"]].reset_index(drop=True)
    full = races.merge(field(con), on="race_id", how="left").merge(details(con), on="race_id", how="left").fillna({"jra": 0, "local": 0, "edition": 0, "prize": 0})
    write_new(full[full["race_id"].isin(set(changed["race_id"]))])
    write_all(full[full["target"] == base.GRADED])
    write_border(full)
    move_to_wide()
    changed.to_parquet(WIDE / "races.parquet", index=False)
    chosen = set(changed["race_id"])
    for name, build in (("entries", b01_extract.entries), ("payouts", b01_extract.payouts), ("refunds", b01_extract.refunds), ("sold", b01_extract.sold)):
        table = build(con)
        table[table["race_id"].isin(chosen)].reset_index(drop=True).to_parquet(WIDE / f"{name}.parquet", index=False)
    b01_extract.final_odds(con, changed)
    con.close()
    for spec in ("0B41", "0B42"):
        snapshots(changed, spec)
    wanting = [race[:10] + race[14:16] for race, date in zip(changed["race_id"], changed["date"]) if date >= b03_snapshots.FIRST]
    missing = [f"{spec},{key}" for spec in ("0B41", "0B42") for key in wanting if not (b03_snapshots.raw_odds.CACHE / key[:4] / f"{spec}{key}.rtd").exists()]
    (WIDE / "取り寄せる発走前オッズ.txt").write_text("\n".join(missing) + "\n", encoding="utf-8", newline="\n")
    print(f"対象が変わるレース {len(changed)}・発走前オッズのまだ無い鍵 {len(missing)}")


def snapshots(changed: pd.DataFrame, spec: str) -> None:
    plan = b03_snapshots.plan(changed, spec)
    rows = b03_snapshots.read((spec, list(plan[["race_id", "key", "post"]].itertuples(index=False, name=None))))
    table = pd.DataFrame(rows, columns=["race_id", "which", "minutes_before", "raw"])
    last = table["race_id"].str[:8] >= base.FINAL_FROM.replace("-", "")
    for name, part in (("", table[~last]), ("-最後", table[last])):
        part.to_parquet(WIDE / f"raw-{spec}{name}.parquet", index=False)
    print(spec, table.groupby("which")["race_id"].nunique().to_dict())


# ---- 予想 ----

def make_ability() -> None:
    """広げた分の専用の予想。もとのレースの予想が、保存してあるものと1つも変わらないことも確かめる。"""
    import c04_ability

    old = {"": pd.read_parquet(OWN / "ability.parquet"), "-最後": pd.read_parquet(OWN / "ability-最後.parquet")}
    move_to_wide()
    ids = set(pd.read_parquet(WIDE / "races.parquet")["race_id"])
    for tag, years in (("", FACTS_YEARS), ("-最後", (2026,))):
        table, parts = pd.read_parquet(OWN / f"features{tag}.parquet"), []
        for year in years:
            found = c04_ability.predict_year(table, f"{year}-01-01", f"{year + 1}-01-01")
            both = found.merge(old[tag][["race_id", "horse_no", "p_own"]], on=["race_id", "horse_no"], suffixes=("", "_old"))
            gap = (both["p_own"] - both["p_own_old"]).abs().max()
            print(f"{year}{tag}: もとのレース {both['race_id'].nunique()} の予想の差の最大 {gap:.2e}・加わったレース {found.loc[found['race_id'].isin(ids), 'race_id'].nunique()}", flush=True)
            if not gap < 1e-9:
                raise ValueError(f"{year}{tag}: もとのレースの予想が変わった")
            parts.append(found[found["race_id"].isin(ids)])
        pd.concat(parts, ignore_index=True).drop(columns="code").to_parquet(WIDE / f"ability{tag}.parquet", index=False)
    for path in OWN.glob("params-*.json"):
        shutil.copy(path, WIDE / path.name)          # 日時は写さない（予想の表より古いと、作り直しになる）


# ---- 成績 ----

def judge() -> None:
    """決めた方式を、広げた分だけに当てる。買う時刻のオッズがあるレースと、無くて代わりの買い目になるレースを分けて出す。"""
    import opened

    opened.confirm(base.GRADED)
    move_to_wide()
    import c13_backtest as backtest
    import money
    import odds
    import report

    book, lines, results, shown = money.Book.read(), ["# 広げた分（格の無い交流重賞）の成績", "", "- もとの交流重賞とは混ぜていない。数が少ないので、良し悪しは言えない。買い目が全レースで出ることの確かめが主。", ""], [], []
    names = pd.read_parquet(WIDE / "races.parquet").set_index("race_id")
    for moment, title in (("14", "14分前"), ("12", "12分前"), ("確定", "確定オッズ（参考）")):
        for period in ("作る", "選ぶ", "最後"):
            bets, marks, states, missing = backtest.run(moment, (period,))
            races = odds.races(base.GRADED, period)
            one = report.evaluate(f"{period}・{title}", races, bets, book, set(missing))
            results.append(one)
            state = states.set_index("race_id")["state"]
            for row in one.settled.merge(bets[["race_id", "kind", "confidence", "rank"]].drop_duplicates("race_id"), on="race_id", suffixes=("", "_b")).itertuples():
                shown.append([names.loc[row.race_id, "date"], VENUE[names.loc[row.race_id, "venue"]], names.loc[row.race_id, "name"], period, title, state.get(row.race_id, "なし"), row.kind, f"{row.ticket} {int(row.a)}", int(row.rank), row.confidence, "当たり" if row.paid > 0 else "外れ", f"{row.payout:,.0f}"])
            print(report.line(one), "断面", states.groupby("state").size().to_dict(), "作れない", missing)
    v = [[one.title, int(one.values["対象レース"]), int(one.values["買い目を出したレース"]), int(one.values["的中レース"]), common.pct(one.values["レースの的中率"]), common.pct(one.values["回収率"]), f"{one.values['95%の幅の下'] * 100:.0f}〜{one.values['95%の幅の上'] * 100:.0f}"] for one in results]
    lines += ["## まとめ", "", common.table(["期間・時刻", "結果のあるレース", "買い目を出したレース", "的中", "的中率", "回収率", "95%の幅"], v), "", "- 「なし」のレースは、発走前オッズの元ファイルがまだ手元に無く、代わりの買い目（オッズを見ない専用の予想の1番手の複勝）で数えた。取り寄せれば、同じ道すじで通常の買い目になる。", "",
              "## 1レースずつ", "", common.table(["日付", "競馬場", "レース名", "期間", "時刻", "買う時刻のオッズ", "種類", "買い目", "人気", "推奨度", "結果", "払戻（100円あたり）"], sorted(shown, key=lambda row: (row[4], row[0])))]
    g.write(g_out("20-広げた分の成績.md"), lines)


if __name__ == "__main__":
    common.lower_priority()
    {"表": make_tables, "予想": make_ability, "成績": judge}[sys.argv[1]]()
