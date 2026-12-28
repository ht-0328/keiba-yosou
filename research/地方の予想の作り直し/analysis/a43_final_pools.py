"""どの券種の票が、単勝の票に足りない情報を持つか（確定オッズ。上限の確かめ）。

    uv run python "research/地方の予想の作り直し/analysis/a43_final_pools.py"

a38 は馬単・3連単だけを見た。ここでは複勝・枠連・馬連・ワイド・馬単・3連複・3連単の7つを、同じ物差しで比べる。

- 券種ごとのオッズから、馬ごとの勝つ確率を読む（pools.py。どの券種も「馬ごとの強さ」に直してから比べる）。
- 式: レースの中の勝ち馬を、log(単勝の確率) と log(券種から読む確率 ÷ 単勝の確率) の足し算で当てる。重みは作る期間で決め、選ぶ期間で確かめる。
  発売の無い券種（少頭数の枠連など）は、比を 1（情報なし）と見る。
- 物差し: 勝ち馬の対数尤度の、出発点との差 ÷ 標準誤差。「材料を全部」を出発点にしたものも出す（自分の材料と合わせても残る情報か）。
組の確定オッズは買う時刻には見えないので、**実際に買える成績ではない**。発走前に見える分だけで同じことをするのは a44。
最後の評価の期間（2026-04〜）は読まない。出力は data/final-strength.parquet と reports/地方の予想の作り直し/43-券種ごとの情報の比べ（確定オッズ）.md。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a21_softmax  # noqa: E402
import a37_ceiling_segments  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import pools  # noqa: E402
import raw_odds  # noqa: E402

HORSES = raw_odds.HORSES
BATCH = 400
NAMES = {"複勝": "q_place", "枠連": "q_bracket", "馬連": "q_quinella", "ワイド": "q_wide", "馬単": "q_exacta", "3連複": "q_trio", "3連単": "q_trifecta"}
SETS = {**{name: (name,) for name in NAMES}, "複勝＋枠連": ("複勝", "枠連"), "複勝＋枠連＋馬連": ("複勝", "枠連", "馬連"), "馬連＋ワイド＋3連複": ("馬連", "ワイド", "3連複"), "馬単＋3連単": ("馬単", "3連単"),
        "7つ全部": tuple(NAMES)}


def runners() -> pd.DataFrame:
    """作る＋選ぶの期間の、出走した馬（単勝の確率・枠番・着順・払戻）。勝ち馬がちょうど1頭のレースだけ。"""
    names = ["race_id", "horse_no", "race_date", "ran", "finish", "win_odds", "win_payout", "frame_no"]
    table = pd.read_parquet(common.FEATURES, columns=names, filters=[("year", ">=", 2024)])
    table = table[frame.period_mask(table["race_date"], "作る＋選ぶ") & table["ran"] & (table["win_odds"] > 0) & (table["horse_no"] <= HORSES)].copy()
    table["won"] = (table["finish"] == 1).astype(int)
    table = table[table.groupby("race_id")["won"].transform("sum") == 1].copy()
    inverse = 1.0 / table["win_odds"]
    table["m"] = inverse / inverse.groupby(table["race_id"]).transform("sum")
    return table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)


def grid(table: pd.DataFrame, ids: list[str], name: str) -> np.ndarray:
    """馬ごとの列を、レース × 馬番 の表にする（いない馬は 0）。"""
    out = np.zeros((len(ids), HORSES))
    row = pd.Index(ids).get_indexer(table["race_id"])
    good = row >= 0
    out[row[good], table["horse_no"].to_numpy(int)[good] - 1] = table[name].to_numpy(float)[good]
    return out


def ticket_grid(odds: pd.DataFrame, ids: list[str], horses: int) -> np.ndarray:
    """組の確定オッズを、レース × 馬番 ×（馬番 …）の表にする。"""
    out = np.full((len(ids),) + (HORSES,) * horses, np.nan, dtype="float32")
    row = pd.Index(ids).get_indexer(odds["race_id"])
    columns = [odds[name].to_numpy(int) - 1 for name in "abc"[:horses]]
    good = (row >= 0) & np.all([column < HORSES for column in columns], axis=0)
    out[(row[good], *[column[good] for column in columns])] = odds["odds"].to_numpy(float)[good]
    return out


def strengths(table: pd.DataFrame) -> pd.DataFrame:
    """券種ごとの勝つ確率（race_id・horse_no・q_*）。"""
    ids = list(table["race_id"].drop_duplicates())
    raws = pd.read_parquet(common.DATA / "raw-0B41.parquet", filters=[("which", "==", "final")]).drop_duplicates("race_id", keep="last").set_index("race_id")
    tickets = {name: pd.read_parquet(common.DATA / f"final-odds-{name}.parquet").sort_values("race_id") for name in ("馬連", "ワイド", "馬単", "3連複", "3連単")}
    ends = {name: odds["race_id"].to_numpy() for name, odds in tickets.items()}
    parts, started = [], time.perf_counter()
    ids = sorted(ids)
    for first in range(0, len(ids), BATCH):
        some = ids[first:first + BATCH]
        rows = table[table["race_id"].isin(some)]
        m, frames = grid(rows, some, "m"), grid(rows, some, "frame_no").astype(int)
        out = {}
        for name, odds in tickets.items():
            low, high = np.searchsorted(ends[name], some[0]), np.searchsorted(ends[name], some[-1], side="right")
            cube = ticket_grid(odds.iloc[low:high], some, 3 if name.startswith("3") else 2)
            if name in ("馬単", "3連単"):
                out[NAMES[name]] = pools.first_share(cube)
            elif name == "3連複":
                out[NAMES[name]] = pools.strength_from_trio(cube, m, rounds=25)
            else:
                out[NAMES[name]] = pools.strength_from_pairs(cube, m, pools.quinella if name == "馬連" else pools.wide)
        with_raw = [race for race in some if race in raws.index]
        parsed = raw_odds.parse_o1(raws.loc[with_raw, "raw"])
        at = pd.Index(some).get_indexer(with_raw)
        middle = np.full((len(some), HORSES), np.nan)
        middle[at] = np.sqrt(parsed["place_low"] * parsed["place_high"])
        middle = np.where(m > 0, middle, np.nan)
        out["q_place"] = pools.strength_from_place(middle, m, np.where((m > 0).sum(axis=1) >= 8, 3, 2))
        bracket = np.full((len(some), 8, 8), np.nan)
        bracket[at] = parsed["bracket"]
        found = pools.strength_from_brackets(bracket, m, frames)
        out["q_bracket"] = np.where(np.isfinite(bracket).any(axis=(1, 2))[:, None], found, np.nan)
        row, column = np.nonzero(m > 0)
        parts.append(pd.DataFrame({"race_id": np.array(some)[row], "horse_no": column + 1, **{name: values[row, column] for name, values in out.items()}}))
        if first // BATCH % 10 == 0:
            print(f"{first + len(some):,}/{len(ids):,} レース（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return pd.concat(parts, ignore_index=True)


def design(table: pd.DataFrame, names: tuple[str, ...], base: str) -> np.ndarray:
    """式の材料（行 = 馬）: log(出発点の確率) と、log(券種から読む確率 ÷ 単勝の確率)。分からない所は 0。"""
    columns = [np.log(table[base].clip(lower=1e-6).to_numpy(float))]
    for name in names:
        ratio = np.log(table[NAMES[name]].where(table[NAMES[name]] > 1e-6) / table["m"])
        columns.append(np.clip(np.nan_to_num(ratio.to_numpy(float)), -2.0, 2.0))
    return np.column_stack(columns)


def fit(x: np.ndarray, won: np.ndarray, starts: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """勝ち馬の対数尤度がいちばん高い重み（レースの中の softmax）。券種の重みには、ごく弱い縮めを掛ける。"""
    def loss(weights: np.ndarray) -> tuple[float, np.ndarray]:
        p = a21_softmax.group_softmax(x @ weights, starts)
        shrink = np.append(0.0, weights[1:])
        return -np.log(np.clip(p[won == 1], 1e-12, None)).sum() + 0.5 * ridge * (shrink ** 2).sum(), x.T @ (p - won) + ridge * shrink

    return optimize.minimize(loss, np.append(1.0, np.zeros(x.shape[1] - 1)), jac=True, method="L-BFGS-B").x


def per_race(p: np.ndarray, won: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p[won == 1], 1e-12, None))


def compare(parts: dict[str, pd.DataFrame], sets: dict[str, tuple[str, ...]], base: str) -> list[list[str]]:
    """組み合わせごとの、対数尤度の「出発点だけの式」との差（作る・選ぶ）と、差 ÷ 標準誤差。"""
    starts = {period: a21_softmax.race_starts(part["race_id"]) for period, part in parts.items()}
    won = {period: part["won"].to_numpy(float) for period, part in parts.items()}

    def score(names: tuple[str, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        weights = fit(design(parts["作る"], names, base), won["作る"], starts["作る"])
        return weights, {period: per_race(a21_softmax.group_softmax(design(part, names, base) @ weights, starts[period]), won[period]) for period, part in parts.items()}

    _, plain = score(())
    rows = [["出発点だけ", "－", *[cell for period in parts for cell in (f"{plain[period].mean():.4f}", "－", "－")]]]
    for title, names in sets.items():
        weights, values = score(names)
        row = [title, "・".join(f"{name} {weight:.2f}" for name, weight in zip(("出発点", *names), weights))]
        for period in parts:
            gap = values[period] - plain[period]
            row += [f"{values[period].mean():.4f}", f"{gap.mean():+.4f}", f"{gap.mean() / (gap.std(ddof=1) / len(gap) ** 0.5):+.1f}"]
        rows.append(row)
    return rows


def main() -> None:
    common.lower_priority()
    table = runners()
    path = common.DATA / "final-strength.parquet"
    if not path.exists() or "--refit" in sys.argv:
        strengths(table).to_parquet(path, index=False)
    table = table.merge(pd.read_parquet(path), on=["race_id", "horse_no"], how="left")
    _, full = a37_ceiling_segments.picks()
    table = table.merge(full[["race_id", "horse_no", "pw"]], on=["race_id", "horse_no"], how="left")
    table = table[table.groupby("race_id")["pw"].transform(lambda column: column.notna().all())]
    parts = {period: table[frame.period_mask(table["race_date"], period)].reset_index(drop=True) for period in ("作る", "選ぶ")}
    head = ["足す券種", "重み（作る期間で決めた）", *[f"{period}の{what}" for period in parts for what in ("対数尤度", "差", "差 ÷ 標準誤差")]]
    out = ["# 券種ごとの情報の比べ（確定オッズ。上限の確かめ）", "",
           "組の確定オッズは買う時刻には見えないので、**実際に買える成績ではない**。最後の評価の期間（2026-04〜）は含めていない。", "",
           f"レース: {'・'.join(f'{period} {part.race_id.nunique():,}' for period, part in parts.items())}。券種のオッズが読めた馬の割合: "
           + "・".join(f"{name} {common.pct(table[column].notna().mean(), 0)}" for name, column in NAMES.items()), ""]
    for base, title in (("m", "確定の単勝の確率を出発点に"), ("pw", "「確定の単勝＋材料を全部」の予想を出発点に")):
        out += [f"## {title}、券種から読む確率を足したとき", "", common.table(head, compare(parts, SETS, base)), ""]
    (common.REPORTS / "43-券種ごとの情報の比べ（確定オッズ）.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
