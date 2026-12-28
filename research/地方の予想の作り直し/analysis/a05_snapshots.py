"""時系列オッズの断片から、馬ごとの「買い目を決める時刻のオッズ」の表を作る（元DB は開かない）。

    uv run python "research/地方の予想の作り直し/analysis/a05_snapshots.py" [断片のフォルダ ...]

- 断片は odds_history_fetch.py の出力（snaps-*.parquet・snaps-*.csv）。フォルダを省くと、過去の研究の分と、この研究で取り足した分（data/chunks-late）を読む。
- 基準の時刻は発走時刻（data/races.parquet がある場合）。無ければ、確定の断面の最初の発表時刻で代える（表に ``ref`` として残す）。
- K 分前の断面 = 発表時刻が「基準 − K 分」以前の、いちばん新しい途中の断面。同じ分に2つあれば、あとに届いたほう。
- その断面より前の値（5・10・20・45分前、最初）と、単勝の発売額も付ける。断面より後の値は、動きの答え合わせ用（final_*）にだけ付ける。
出力は data/snap-K<K>.parquet（race_id・horse_no ほか）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

OFFSETS = (8, 10, 12, 15)
BACK = (5, 10, 20, 45)
DEFAULT_FOLDERS = (common.PROJECT / "reports" / "地方の12分前の材料で買う" / "chunks", common.DATA / "chunks-late")
NAMES = ["key", "kubun", "announced", "win_total", "horse_no", "win", "plo", "phi"]


def read_chunks(folders: list[Path]) -> pd.DataFrame:
    parts = []
    for order, folder in enumerate(folders):
        for path in sorted(folder.glob("snaps-*")):
            if path.suffix == ".parquet":
                part = pd.read_parquet(path)
            elif path.suffix == ".csv":
                part = pd.read_csv(path, header=None, names=NAMES, dtype={"key": str, "kubun": str, "announced": str})
            else:
                continue
            part = part[NAMES].copy()
            part["source"] = order
            parts.append(part)
    return with_times(pd.concat(parts, ignore_index=True))


def with_times(table: pd.DataFrame) -> pd.DataFrame:
    """断面の行（NAMES の列）に、届いた順（seq）・開催日からの分（t）・レースの番号（k）を付ける。オッズの無い行は落とす。"""
    table = table.copy()
    table["seq"] = np.arange(len(table))
    table["key"] = table["key"].astype(str)
    table["announced"] = table["announced"].astype(str).str.zfill(8)
    table["kubun"] = table["kubun"].astype(str)
    table = table[table["win"] > 0]
    # 発表の月日が開催日と違うとき（前日発売）は、日数の差を分に足す。年をまたぐ分は ±1 年の近いほうを取る
    day = pd.to_datetime(table["key"].str[:8], format="%Y%m%d")
    announced = pd.to_datetime(table["key"].str[:4] + table["announced"].str[:4], format="%Y%m%d", errors="coerce")
    gap = (announced - day).dt.days
    gap = gap.where(gap.abs() < 180, gap - np.sign(gap) * 365)
    table["t"] = gap * 1440 + table["announced"].str[4:6].astype(int) * 60 + table["announced"].str[6:8].astype(int)
    table = table.dropna(subset=["t"])
    table["t"] = table["t"].astype("int32")
    table["k"] = table["key"].astype("int64")
    return table


def latest_before(mids: pd.DataFrame, cutoff: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """馬ごとに、``cutoff``（k・horse_no・at）の時刻以前でいちばん新しい断面の値を返す。"""
    left = cutoff.sort_values("at")
    right = mids.sort_values("t")
    out = pd.merge_asof(left, right[["k", "horse_no", "t", *names]], left_on="at", right_on="t", by=["k", "horse_no"], direction="backward")
    return out.rename(columns=names)


def post_times() -> pd.DataFrame | None:
    """発走時刻の表（k・post = 0 時からの分）。a04 の出力がまだ無ければ None。"""
    post_file = common.DATA / "races.parquet"
    if not post_file.exists():
        return None
    post = pd.read_parquet(post_file)
    post = post[post["post_time"].astype(str).str.fullmatch(r"\d{4}")].copy()
    post["k"] = (post["race_id"].str[:10] + post["race_id"].str[14:16]).astype("int64")
    post["post"] = post["post_time"].str[:2].astype(int) * 60 + post["post_time"].str[2:].astype(int)
    return post.drop_duplicates("k")[["k", "post"]]


def announced_until(mids: pd.DataFrame, cutoff: pd.Series) -> pd.Series:
    """レースごとの、買う時刻（``cutoff``。k → 時刻）までに発表された断面の数。あとの発表は、買う時刻には分からないので数えない。"""
    times = mids[["k", "t"]].drop_duplicates()
    return times[times["t"] <= times["k"].map(cutoff)].groupby("k").size()


def build(table: pd.DataFrame, post: pd.DataFrame | None, offsets: tuple[int, ...] = OFFSETS) -> dict[int, pd.DataFrame]:
    """断面の行（``with_times`` の出力）から、発走 K 分前の表を K ごとに作る。``post`` が None なら、確定の断面の最初の発表時刻を基準にする。"""
    # 同じ馬・同じ分は、あとに届いたほうを残す（取り足した分があれば、そちらが後）
    mids = table[table["kubun"] == "1"].sort_values(["k", "horse_no", "t", "seq"]).drop_duplicates(["k", "horse_no", "t"], keep="last")
    finals = table[table["kubun"] != "1"].sort_values(["k", "horse_no", "t", "seq"])
    close = finals.groupby("k")["t"].min().rename("close")
    final_odds = finals.drop_duplicates(["k", "horse_no"], keep="last")[["k", "horse_no", "win", "plo", "phi", "win_total"]].rename(
        columns={"win": "final_win", "plo": "final_plo", "phi": "final_phi", "win_total": "final_total"})
    races = mids.groupby("k").agg(last_mid=("t", "max"), first_mid=("t", "min")).join(close, how="left")
    if post is not None:
        races = races.join(post.set_index("k")[["post"]], how="left")
        races["ref"] = races["post"]
        races["ref_kind"] = "発走時刻"
        gap = (races["close"] - races["post"]).dropna()
        if len(gap):
            print(f"確定の断面の発表 − 発走時刻: 中央 {gap.median():.0f}分・10%点 {gap.quantile(0.1):.0f}分・90%点 {gap.quantile(0.9):.0f}分", flush=True)
    else:
        races["ref"] = races["close"].fillna(races["last_mid"])
        races["ref_kind"] = "確定の断面の発表"
    races = races.dropna(subset=["ref"])
    horses = mids.drop_duplicates(["k", "horse_no"])[["k", "horse_no"]].merge(races[["ref"]], left_on="k", right_index=True)
    first = mids.drop_duplicates(["k", "horse_no"], keep="first")[["k", "horse_no", "win", "t"]].rename(columns={"win": "win_first", "t": "t_first"})
    out = {}
    for offset in offsets:
        cut = horses.assign(at=(horses["ref"] - offset).astype("int32"))
        now = latest_before(mids, cut, {"win": "win", "plo": "plo", "phi": "phi", "win_total": "total"}).rename(columns={"t": "t_dec"})
        now = now.dropna(subset=["win"])
        now["age"] = now["ref"] - now["t_dec"]
        # レースの断面の時刻は、そのレースでいちばん新しいもの（馬ごとに時刻がずれた行は、その馬だけ古い断面という印）
        now["t_race"] = now.groupby("k")["t_dec"].transform("max")
        for back in BACK:
            cut_back = now[["k", "horse_no"]].assign(at=(now["t_race"] - back).astype("int32"))
            before = latest_before(mids, cut_back, {"win": f"win_b{back}", "win_total": f"total_b{back}"})
            now = now.merge(before[["k", "horse_no", f"win_b{back}", f"total_b{back}"]], on=["k", "horse_no"], how="left")
        now = now.merge(first, on=["k", "horse_no"], how="left").merge(final_odds, on=["k", "horse_no"], how="left")
        now.loc[now["t_first"] > now["t_race"], "win_first"] = np.nan
        now = now.merge(races[["close", "ref_kind"]], left_on="k", right_index=True, how="left")
        now["snaps"] = now["k"].map(announced_until(mids, races["ref"] - offset))
        now.insert(0, "race_key", now["k"].astype(str))
        out[offset] = now
    return out


def main() -> None:
    common.lower_priority()
    folders = [Path(arg) for arg in sys.argv[1:]] or [folder for folder in DEFAULT_FOLDERS if folder.exists()]
    table = read_chunks(folders)
    print(f"断面の行 {len(table):,}・レース {table['k'].nunique():,}", flush=True)
    for offset, now in build(table, post_times()).items():
        now.to_parquet(common.DATA / f"snap-K{offset}.parquet", index=False)
        print(f"K={offset}: {len(now):,} 頭・{now['k'].nunique():,} レース・断面の古さ（基準からの分）中央 {now['age'].median():.0f}・90%点 {now['age'].quantile(0.9):.0f}", flush=True)


if __name__ == "__main__":
    main()
