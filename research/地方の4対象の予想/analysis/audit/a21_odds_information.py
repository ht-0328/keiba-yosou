"""買う時刻が古くなると、単勝オッズそのものの情報がどれだけ減るかを数える（買い目の当たり外れの運に左右されない、参考の物差し）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a21_odds_information.py"

- 当て方の良さ: その時刻の単勝オッズから出した「勝った馬の勝つ確率」の対数の平均（0 に近いほど、勝つ馬をよく当てている）。同じレースどうしで比べる。
- 確定までの動き: 単勝オッズが、その時刻から確定までに動いた大きさ（まん中）。
- 発表が1分おきだった時期だけで数える（ほかの時期は、K 分前の断面がもっと古い）。作る・選ぶ・最後のどれも含む。
出力は audit/古いオッズ/data/オッズの情報.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import base  # noqa: E402
import numpy as np  # noqa: E402
import old_odds  # noqa: E402
import old_scores as scores  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import raw_odds  # noqa: E402
import write_guard  # noqa: E402

FILE = old_odds.DATA / "オッズの情報.csv"
MINUTES = (30, 22, 21, 20, 18, 17, 16, 15, 14, 12, 10, 8, 5, 3, 2, 1)


def races() -> pd.DataFrame:
    """1分おきの時期の、4対象のレース。"""
    first, end = scores.EVERY_MINUTE.days
    table = pd.concat([scores.races_of(target, period) for target, period in scores.parts(scores.WHOLE, scores.THREE)], ignore_index=True)
    return table.loc[(table["date"] >= first) & (table["date"] < end), ["race_id", "target"]]


def grid(ids: pd.Index, table: pd.DataFrame, number: str, value: str) -> np.ndarray:
    """レース × 馬番の表。"""
    out, row = np.full((len(ids), raw_odds.HORSES), np.nan), ids.get_indexer(table["race_id"])
    good = (row >= 0) & table[number].between(1, raw_odds.HORSES).to_numpy()
    out[row[good], table.loc[good, number].to_numpy(int) - 1] = table.loc[good, value].to_numpy(float)
    return out


def win_odds(ids: pd.Index, sections: pd.DataFrame, minutes: int) -> np.ndarray:
    """その時刻の単勝オッズ（レース × 馬番）。断面の無い・古いレースは NaN。"""
    rows = sections[(sections["minutes"] == minutes) & (sections["minutes_before"] - minutes <= base.STALE_MINUTES) & sections["race_id"].isin(ids)]
    out = np.full((len(ids), raw_odds.HORSES), np.nan)
    out[ids.get_indexer(rows["race_id"])] = raw_odds.parse_o1(rows["raw"])["win"]
    return out


def winner_score(win: np.ndarray, won: np.ndarray) -> np.ndarray:
    """レースごとの、勝った馬の「市場の勝つ確率」の対数。勝った馬がちょうど1頭でないか、オッズが無ければ NaN。"""
    share = 1.0 / win
    share = share / np.nansum(share, axis=1, keepdims=True)
    single = won.sum(axis=1) == 1
    return np.where(single, np.log(np.where(won, share, 1.0)).sum(axis=1), np.nan)


def main() -> None:
    write_guard.install(old_odds.OUT)
    for target in base.TARGETS:
        opened.confirm(target)
    table = races()
    ids, target = pd.Index(table["race_id"]), table["target"].to_numpy()
    entries = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "finish"])
    won = grid(ids, entries[entries["race_id"].isin(ids)], "horse_no", "finish") == 1
    final = pd.read_parquet(base.DATA / "final-単勝.parquet")
    final = grid(ids, final[final["race_id"].isin(ids) & (final["odds"] > 0)], "a", "odds")
    sections = pd.read_parquet(old_odds.SECTIONS, filters=[("series", "==", old_odds.ALL), ("minutes", "in", MINUTES)])
    odds_at = {minutes: win_odds(ids, sections, minutes) for minutes in MINUTES}
    fits = {minutes: winner_score(win, won) for minutes, win in odds_at.items()}
    whole = np.isfinite(np.stack(list(fits.values()))).all(axis=0)          # どの時刻にもオッズのあるレースだけで比べる
    rows = []
    for name in (scores.WHOLE, *base.TARGETS):
        use = whole & ((target == name) | (name == scores.WHOLE))
        for minutes in MINUTES:
            gap = fits[minutes][use] - fits[old_odds.LEARNED][use]
            moved = np.abs(np.log(final[use] / odds_at[minutes][use]))
            rows.append({"対象": name, "分": minutes, "レース": int(use.sum()), "勝った馬の対数確率": fits[minutes][use].mean(), "14分前との差": gap.mean(), "差の標準誤差": gap.std() / np.sqrt(max(use.sum(), 1)), "確定までの動き": np.nanmedian(moved)})
    out = pd.DataFrame(rows)
    out.to_csv(FILE, index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
