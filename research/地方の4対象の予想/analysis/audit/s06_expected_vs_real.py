"""南関東の買った組の、当たる見込みと実際・見込みの回収率と実際・締め切りまでのオッズの下がりを、券種・期間・年・半年ごとに並べる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s06_expected_vs_real.py"

- 見込みの回収率 = 期待値（当たる見込み × 当たったときに受け取るオッズの見込み）の平均。予想と値付けがどちらも正しければ、実際はここに寄る。
- 市場の見込みの当たり = 確定オッズの逆数を、レースの中で合計 1 にしたもの。
- 払戻 ÷ 見込み = 当たった組の、確定の払戻の合計 ÷ 受け取るオッズの見込みの合計。1 なら値付けは正しい。
- 下がり = 確定オッズ ÷ 買う時刻のオッズ の中央値（買った組の全部と、当たった組）。
出力は audit/data/南関東-見込みと実際.csv と、買った組の表 audit/data/南関東-買った組.parquet（s07・s08 が読む）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import chosen  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import setup  # noqa: E402
import terms  # noqa: E402

KEYS = replay.KEYS
MARKET = {"単勝": ("単勝",), "枠連": ("枠連",)}


def finals(ticket: str, ids: list[str]) -> pd.DataFrame:
    """確定オッズと、その市場の見込み（レースの中で合計 1）。"""
    table = pd.read_parquet(replay.base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", ids)])
    table = table[table["odds"] > 0].assign(ticket=ticket)
    inverse = 1.0 / table["odds"]
    return table.assign(q=inverse / inverse.groupby(table["race_id"]).transform("sum"), final=table["odds"])[[*KEYS, "final", "q"]].astype({"a": int, "b": int})


def options(offset: int) -> pd.DataFrame:
    """単勝と枠連の全部の候補（当たる見込み p・期待値 ev・買う時刻のオッズ live は単勝だけ）。"""
    own = pd.read_parquet(terms.path(offset, chosen.FORM))
    single = own.loc[own["ticket"] == "単勝", [*KEYS, "p", "ev"]]
    frames = pd.read_parquet(setup.DATA / f"frames-{chosen.FORM}-K{offset}.parquet")[[*KEYS, "p", "ev"]]
    return pd.concat([single, frames], ignore_index=True).astype({"a": int, "b": int})


def bought(offset: int, book: money.Book) -> pd.DataFrame:
    """買った組の1行ずつ（返還は除く）。"""
    done = money.settle(replay.saved(offset), book)
    done = done[~done["refunded"]].merge(options(offset), on=KEYS, how="left")
    ids = sorted(done["race_id"].unique())
    done = done.merge(pd.concat([finals(ticket, ids) for ticket in MARKET]), on=KEYS, how="left")
    date = done["race_id"].str[:8]
    halves = np.select([date < "20250101", date < "20250701", date < "20260101"], ["2024年後半", "2025年前半", "2025年後半"], "2026年1〜3月")
    return done.assign(offset=offset, hit=done["paid"] > 0, back=done["payout"] / 100.0, pay=done["ev"] / done["p"], 期間=np.where(date < "20250701", "作る", "選ぶ"), 年=date.str[:4] + "年", 半年=halves, 全体="全体")


def line(name: str, ticket: str, part: pd.DataFrame) -> dict:
    hits, wanted, spread = part["hit"].sum(), part["p"].sum(), np.sqrt((part["p"] * (1 - part["p"])).sum())
    won = part[part["hit"]]
    return {"分前": part["offset"].iloc[0], "区切り": name, "券種": ticket, "点数": len(part), "当たり": hits, "見込みの当たり": wanted, "差σ": (hits - wanted) / spread, "市場の見込み": part["q"].sum(), "市場との差σ": (hits - part["q"].sum()) / spread,
            "見込みの回収率": part["ev"].mean(), "実際の回収率": part["back"].mean(), "当たりの払戻÷見込み": won["back"].sum() / won["pay"].sum(), "当たりの払戻": won["back"].mean(),
            "下がり_全部": (part["final"] / part["odds"]).median(), "下がり_当たり": (won["final"] / won["odds"]).median()}


def main() -> None:
    common.lower_priority()
    book = money.Book.read()
    table = pd.concat([bought(offset, book) for offset in (14, 12)], ignore_index=True)
    table.to_parquet(replay.OUT / "南関東-買った組.parquet", index=False)
    rows = []
    for offset, some in table.groupby("offset", sort=False):
        for by in ("全体", "期間", "年", "半年"):
            for name, part in some.groupby(by):
                rows += [line(name, ticket, each) for ticket, each in (*part.groupby("ticket"), ("両方", part))]
    out = pd.DataFrame(rows)
    out.to_csv(replay.OUT / "南関東-見込みと実際.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string())
    print("値の欠け", table[["p", "ev", "final", "q"]].isna().sum().to_dict(), flush=True)


if __name__ == "__main__":
    main()
