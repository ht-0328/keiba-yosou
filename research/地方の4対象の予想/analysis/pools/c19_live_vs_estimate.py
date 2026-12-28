"""買う時刻の「見積もり」（pool_payout。単勝・複勝・枠連から作る）・「実際の発走前のオッズ」（記録の 0B30）・「確定オッズ」の3つを、9券種の全部の組で比べる。

    uv run python "research/地方の4対象の予想/analysis/pools/c19_live_vs_estimate.py"                       # 記録を始めた日から今日までの、まだためていない日をためて、たまった全部で比べる
    uv run python "research/地方の4対象の予想/analysis/pools/c19_live_vs_estimate.py" 20261105 20261228     # 初日・最終日
    （--again を付けると、もうためてある日も作り直す）

1. ためる: 4対象のレースごとに、発走 14・12 分前に見えていた断面と、同じ断面の単勝・複勝・枠連から作った見積もりを、日ごとのファイルに残す（pools/data/実際のオッズ/<開催日>.parquet）。
   NV-Link の置き場にしか無い分（ばんえいなど）は、あとで上書きされるかもしれないので、その日のうちに流す。
   レースの対象の区分を races の表（研究か、並行記録の作業）から読むので、その日の並行記録を流したあとに流す。
2. 比べる: たまった全部の日に、確定オッズと払戻を付けて数える。確定がまだ無い日は、入ったあとの回で自動的に入る。
見かた: ずれは log の差。「まん中の比」が 1 より大きければ、確定のほうが高い。「散らばり」は、まん中の 68% が入る幅の半分（1.20 なら、だいたい 1.2 倍〜1.2 分の1 に入る）。
数えているのは答え合わせだけで、買い方の成績ではない。
出力: 実際のオッズと見積もり.md・実際のオッズと見積もり-組.csv・実際のオッズと見積もり-当たり.csv。
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import pool_payout  # noqa: E402
from pool_board import OddsBoard  # noqa: E402
from pool_card import FOLDERS, RaceCards  # noqa: E402
from pool_final import FinalOdds  # noqa: E402
from pool_layout import SOLD  # noqa: E402
from pool_shelf import FIRST_DAY, RecordShelf  # noqa: E402

STORE = pool_paths.DATA / "実際のオッズ"
MINUTES = (base.MAIN_MINUTES, base.LATE_MINUTES)
COMBO = ["ticket", "a", "b", "c"]
#: 比べる値の名前。
SOURCES = {"live": "実際の発走前", "hat": "見積もり", "hat_q": "見積もり（馬連も使う）"}
BANDS = (0, 10, 30, 100, 300, np.inf)
NAME = "実際のオッズと見積もり"


def race_table(board: OddsBoard, frames: dict[int, int], target: str, minutes: int, date: str) -> pd.DataFrame:
    """1つの断面の、全部の組の 実際のオッズ（live・live_high）と見積もり（hat・payout_hat。馬連も使うものは _q）。"""
    horses, bracket, quinella = board.horses(), board.pairs("枠連"), board.pairs("馬連")
    plain = pool_payout.expected_payout(horses, bracket, frames, target, minutes, date, None, board.tickets)
    more = pool_payout.expected_payout(horses, bracket, frames, target, minutes, date, quinella, board.tickets)
    seen = pd.concat([board.table(ticket).assign(ticket=ticket) for ticket in board.tickets], ignore_index=True).rename(columns={"odds": "live", "odds_high": "live_high"})
    out = seen.drop(columns="rank").merge(plain.rename(columns={"odds_hat": "hat"}), on=COMBO, how="left")
    return out.merge(more.rename(columns={"odds_hat": "hat_q", "payout_hat": "payout_hat_q"}), on=COMBO, how="left")


def targets_of(day: str) -> pd.DataFrame:
    """その開催日の4対象のレース（race_id・date・target）。表にまだ無い日は空。"""
    date = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    for folder in FOLDERS:
        if (folder / "races.parquet").exists():
            races = pd.read_parquet(folder / "races.parquet", columns=["race_id", "date", "target"], filters=[("date", "==", date)])
            if len(races):
                return races[races["target"] != base.OTHER]
    return pd.DataFrame(columns=["race_id", "date", "target"])


def collect(day: str, shelf: RecordShelf, cards: RaceCards) -> pd.DataFrame:
    parts = []
    for race_id, date, target in targets_of(day).itertuples(index=False):
        post = cards.races(day).get(race_id)
        for minutes, board in (shelf.seen(race_id, post, MINUTES) if post is not None else {}).items():
            if "単勝" in board.tickets and post - minutes - board.slip("単勝").at <= base.STALE_MINUTES:
                table = race_table(board, cards.frames(race_id), target, minutes, date)
                ahead = table["ticket"].map({ticket: post - board.slip(ticket).at for ticket in board.tickets})
                parts.append(table[ahead - minutes <= base.STALE_MINUTES].assign(race_id=race_id, date=date, target=target, minutes=minutes, ahead=ahead))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def finished(path: Path, day: str, cards: RaceCards) -> bool:
    """その日の全レースの発走のあとに、ためたファイルか（レースの途中で流した日は、作り直す）。"""
    end = datetime.strptime(day, "%Y%m%d") + timedelta(minutes=max(cards.races(day).values(), default=0))
    return path.exists() and datetime.fromtimestamp(path.stat().st_mtime) > end


def with_answers(table: pd.DataFrame, final: FinalOdds) -> pd.DataFrame:
    """確定オッズ（final。複勝とワイドは下限）と払戻（paid。100 円あたりの倍率。外れは 0、払戻の表に無いレースは NaN）を付ける。"""
    races = sorted(set(table["race_id"]))
    answers = pd.concat([final.table(ticket, races).assign(ticket=ticket) for ticket in base.TICKETS], ignore_index=True).rename(columns={"odds": "final"})
    paid = pd.concat([pd.read_parquet(folder / "payouts.parquet", columns=["race_id", *COMBO, "payout"], filters=[("race_id", "in", races)]) for folder in FOLDERS if (folder / "payouts.parquet").exists()]).drop_duplicates(["race_id", *COMBO])
    keys = ["race_id", *COMBO]
    answers, paid, table = (one.astype({"a": int, "b": int, "c": int}) for one in (answers, paid, table))
    out = table.merge(answers.astype({"final": float}), on=keys, how="left").merge(paid, on=keys, how="left")
    known = out["race_id"].isin(set(paid["race_id"]))
    return out.assign(paid=np.where(known, out["payout"].fillna(0.0) / 100.0, np.nan)).drop(columns="payout")


def spread(gap: pd.Series) -> dict:
    """log の差の、まん中の比と散らばり（倍）。"""
    low, middle, high = np.quantile(gap, [0.16, 0.5, 0.84])
    return {"まん中の比": np.exp(middle), "散らばり": np.exp((high - low) / 2.0)}


def combos(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """組ごとの、確定とのずれ。売れている組ほど大事なので、確定の票の割合で重みを付けた平均のずれも出す。"""
    good = table[(table["state"] == SOLD) & table["final"].notna() & table["hat"].notna()]
    rows = []
    for name, part in good.groupby(keys, sort=False):
        weight = 1.0 / part["final"]
        row = dict(zip(keys, name)) | {"レース": part["race_id"].nunique(), "組": len(part), "発表のまん中（分前）": part["ahead"].median()}
        for source, title in SOURCES.items():
            gap = np.log(part["final"] / part[source])
            row |= {f"{title}: {key}": value for key, value in spread(gap).items()} | {f"{title}: 票の重みのずれ": np.exp(np.average(gap.abs(), weights=weight))}
        rows.append(row | {"実際のほうが近い組": (np.log(part["final"] / part["live"]).abs() < np.log(part["final"] / part["hat"]).abs()).mean()})
    return pd.DataFrame(rows)


def winners(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """当たった組の、払戻 ÷ 買う時刻の値。1 より小さければ、その値で期待値を数えると高く見すぎる。"""
    hit = table[(table["paid"] > 0) & (table["state"] == SOLD) & table["hat"].notna()]
    rows = []
    for name, part in hit.groupby(keys, sort=False):
        row = dict(zip(keys, name)) | {"レース": part["race_id"].nunique(), "当たった組": len(part)}
        for source, title in {"live": "実際の発走前", "hat": "確定オッズの見積もり", "payout_hat": "払戻の見込み", "payout_hat_q": "払戻の見込み（馬連も使う）"}.items():
            ratio = part["paid"] / part[source]
            row |= {f"払戻÷{title}": ratio.mean(), f"{title}の誤差": ratio.std() / np.sqrt(len(ratio))}
        rows.append(row)
    return pd.DataFrame(rows)


def report(table: pd.DataFrame) -> str:
    table = table.assign(月=table["date"].str[:7], オッズ帯=pd.cut(table["live"], BANDS, right=False).astype(str))
    parts = {
        "対象と券種ごと": combos(table, ["minutes", "target", "ticket"]),
        "枠単: 月ごと": combos(table[table["ticket"] == "枠単"], ["minutes", "target", "ticket", "月"]),
        "枠単: 新しい 10 日": combos(table[(table["ticket"] == "枠単") & table["date"].isin(sorted(set(table["date"]))[-10:])], ["minutes", "target", "ticket", "date"]),
        "枠単: 実際のオッズの帯ごと": combos(table[table["ticket"] == "枠単"].sort_values("live"), ["minutes", "target", "ticket", "オッズ帯"]),
    }
    hits = winners(table, ["minutes", "target", "ticket"])
    parts["対象と券種ごと"].to_csv(pool_paths.REPORT / f"{NAME}-組.csv", index=False, encoding="utf-8-sig")
    hits.to_csv(pool_paths.REPORT / f"{NAME}-当たり.csv", index=False, encoding="utf-8-sig")
    text = f"# 買う時刻の見積もりと、実際の発走前のオッズと、確定オッズ\n\n{table['date'].min()}〜{table['date'].max()}・{table['race_id'].nunique():,} レース。買い方の成績ではなく、オッズの見積もりの答え合わせ。\n"
    for title, part in (parts | {"当たった組の払戻": hits}).items():
        text += f"\n## {title}\n\n{part.to_markdown(index=False, floatfmt='.3f')}\n" if len(part) else f"\n## {title}\n\n確定オッズのある組がまだ無い。\n"
    return text


def main() -> None:
    common.lower_priority()
    words = [word for word in sys.argv[1:] if not word.startswith("--")]
    shelf = RecordShelf()
    cards = RaceCards(shelf)
    STORE.mkdir(parents=True, exist_ok=True)
    for day in (f"{one:%Y%m%d}" for one in pd.date_range(*((words[0], words[-1]) if words else (FIRST_DAY, date.today())))):
        path = STORE / f"{day}.parquet"
        if finished(path, day, cards) and "--again" not in sys.argv:
            continue
        table = collect(day, shelf, cards)
        if not len(table):
            print(f"{day}: ためる分なし（4対象のレースが無いか、区分の表か記録がまだ無い）", flush=True)
            continue
        table.to_parquet(path, index=False)
        print(f"{day}: {table['race_id'].nunique()} レース・枠単あり {table.loc[table['ticket'] == '枠単', 'race_id'].nunique()}", flush=True)
    whole = pd.concat([pd.read_parquet(path) for path in sorted(STORE.glob("*.parquet"))], ignore_index=True)
    text = report(with_answers(whole, FinalOdds(shelf)))
    (pool_paths.REPORT / f"{NAME}.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
