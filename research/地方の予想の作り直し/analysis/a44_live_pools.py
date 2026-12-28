"""発走前に本当に見えるオッズだけで、単勝以外の券種の票が情報を足すかを確かめる（複勝・枠連・馬連）。

    uv run python "research/地方の予想の作り直し/analysis/a44_live_pools.py" 12 [--refit] [--part]

- --part は、馬連の過去分を取っている途中に、馬連のあるレースだけで見る（ファイル名の終わりに「-途中」が付く。採否は全部そろってから決める）。
- 元は a42 が元ファイルから抜き出した断面（data/raw-0B41.parquet = 単勝・複勝・枠連、data/raw-0B42.parquet = 馬連。馬連は、あれば足す）。
- 発走 K 分前に見えていた断面だけを使う。券種ごとに、馬ごとの勝つ確率を読む（pools.py）。
- 見るもの: ①勝ち馬の当たり具合（買う時刻の単勝の確率／学びを移した予想 を出発点に、券種から読む確率を足す）
           ②締め切りまでのオッズの動き（今の動きの予想の残りを、券種の間のずれで当てられるか）
- 重みは作る期間だけで決めて、選ぶ期間にそのまま当てる。最後の評価の期間は読まない。
出力は data/live-strength-K<K>.parquet と reports/地方の予想の作り直し/44-発走前の券種の情報-K<K>.md。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a21_softmax  # noqa: E402
import a43_final_pools as final_pools  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import pools  # noqa: E402
import raw_odds  # noqa: E402

BATCH = 1000
POOLS = {"複勝": "q_place", "枠連": "q_bracket", "馬連": "q_quinella"}
PART = "--part" in sys.argv
TAIL = "-途中" if PART else ""
EARLIER = 10          # 券種の間のずれが、この分だけ前からどう動いたかも見る


def read_raw(spec: str, which: str) -> pd.Series:
    path = common.DATA / f"raw-{spec}.parquet"
    if not path.exists():
        return pd.Series(dtype=object)
    table = pd.read_parquet(path, filters=[("which", "==", which), ("date", "<", common.TEST_FROM)])
    return table.drop_duplicates("race_id", keep="last").set_index("race_id")["raw"].sort_index()


def fill(size: int, at: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.full((size,) + values.shape[1:], np.nan)
    out[at] = values
    return out


def batch_strengths(some: list[str], frames: np.ndarray, first: pd.Series, second: pd.Series) -> pd.DataFrame:
    """数百レース分の、馬ごとの単勝の確率・券種から読む勝つ確率・票数。"""
    parsed = raw_odds.parse_o1(first.loc[some])
    share = pools.shares(parsed["win"])
    runners = (share > 0).sum(axis=1)
    middle = np.where(share > 0, np.sqrt(parsed["place_low"] * parsed["place_high"]), np.nan)
    out = {"m": share, "q_place": pools.strength_from_place(middle, share, np.where(runners >= 8, 3, 2))}
    out["q_place"] = np.where((np.isfinite(middle).sum(axis=1) == runners)[:, None], out["q_place"], np.nan)
    sold = np.isfinite(parsed["bracket"]).any(axis=(1, 2)) & (((frames > 0) | (share == 0)).all(axis=1))
    out["q_bracket"] = np.where(sold[:, None], pools.strength_from_brackets(parsed["bracket"], share, frames), np.nan)
    pairs, votes = np.full((len(some), raw_odds.HORSES, raw_odds.HORSES), np.nan), np.full(len(some), np.nan)
    known = [race for race in some if race in second.index]
    if known:
        at = pd.Index(some).get_indexer(known)
        read = raw_odds.parse_o2(second.loc[known])
        pairs[at], votes[at] = read["quinella"], read["totals"]
    found = pools.strength_from_pairs(pairs, share)
    out["q_quinella"] = np.where(np.isfinite(pairs).any(axis=(1, 2))[:, None], found, np.nan)
    row, column = np.nonzero(share > 0)
    table = pd.DataFrame({"race_id": np.array(some)[row], "horse_no": column + 1, "win_now": parsed["win"][row, column], **{name: values[row, column] for name, values in out.items()}})
    for name, values in {"v_win": parsed["totals"][:, 0], "v_place": parsed["totals"][:, 1], "v_bracket": parsed["totals"][:, 2], "v_quinella": votes}.items():
        table[name] = values[row]
    return table


def strengths(which: str) -> pd.DataFrame:
    first, second = read_raw("0B41", which), read_raw("0B42", which)
    if PART:
        first = first[first.index.isin(second.index)]
    posts = pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", "frame_no"], filters=[("year", ">=", 2024)])
    posts = posts[(posts["horse_no"] <= raw_odds.HORSES) & posts["race_id"].isin(first.index)]
    ids, parts, started = list(first.index), [], time.perf_counter()
    for start in range(0, len(ids), BATCH):
        some = ids[start:start + BATCH]
        frames = final_pools.grid(posts[posts["race_id"].isin(some)], some, "frame_no").astype(int)
        parts.append(batch_strengths(some, frames, first, second))
    print(f"{which}: {len(ids):,} レース（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return pd.concat(parts, ignore_index=True)


def gap_columns(table: pd.DataFrame) -> pd.DataFrame:
    """券種の間のずれ（log。分からない所は 0）と、その動き、票数の比。"""
    for name in POOLS.values():
        for tail in ("", "_before"):
            ratio = np.log(table[f"{name}{tail}"].where(table[f"{name}{tail}"] > 1e-6) / table[f"m{tail}"])
            table[f"g{name[1:]}{tail}"] = ratio.clip(-2.0, 2.0)
        table[f"g{name[1:]}_move"] = (table[f"g{name[1:]}"] - table[f"g{name[1:]}_before"]).fillna(0.0)
        table[f"g{name[1:]}"] = table[f"g{name[1:]}"].fillna(0.0)
    table["log_votes"] = np.log(table["v_win"].clip(lower=1))
    return table


def build(offset: int) -> pd.DataFrame:
    path = common.DATA / f"live-strength-K{offset}{TAIL}.parquet"
    if path.exists() and "--refit" not in sys.argv:
        return pd.read_parquet(path)
    before = strengths(f"K{offset + EARLIER}")[["race_id", "horse_no", "m", *POOLS.values()]]
    table = strengths(f"K{offset}").merge(before.rename(columns={name: f"{name}_before" for name in ("m", *POOLS.values())}), on=["race_id", "horse_no"], how="left")
    table = gap_columns(table)
    table.to_parquet(path, index=False)
    return table


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    live = build(offset)
    table = frame.deck(offset, "作る＋選ぶ").merge(live.drop(columns=["m", "win_now"]), on=["race_id", "horse_no"], how="inner")
    table = table.merge(pd.read_parquet(common.DATA / f"transfer-K{offset}-b5.parquet")[["race_id", "horse_no", "p_close"]], on=["race_id", "horse_no"], how="left")
    table["p_close"] = frame.normalize_in_race(table.assign(p_close=table["p_close"].fillna(1e-6)), "p_close")
    table = table[table["ran"] & table["final_odds"].notna()].copy()
    table = table[table.groupby("race_id")["won"].transform("sum") == 1].sort_values(["race_date", "race_id", "horse_no"])
    table["m"] = table["m_prob"]
    parts = {period: table[frame.period_mask(table["race_date"], period)].reset_index(drop=True) for period in ("作る", "選ぶ")}
    have = {name: column for name, column in POOLS.items() if table[column].notna().any()}
    sets = {**{name: (name,) for name in have}, **({"全部": tuple(have)} if len(have) > 1 else {})}
    head = ["足す券種", "重み（作る期間で決めた）", *[f"{period}の{what}" for period in parts for what in ("対数尤度", "差", "差 ÷ 標準誤差")]]
    out = [f"# 発走前に見える券種の情報（発走 {offset} 分前）", "", "使うのは、発走前に本当に見えていた断面だけ。最後の評価の期間（2026-04〜）は含めていない。", "",
           f"レース: {'・'.join(f'{period} {part.race_id.nunique():,}' for period, part in parts.items())}。オッズが読めた馬の割合: "
           + "・".join(f"{name} {common.pct(table[column].notna().mean(), 0)}" for name, column in POOLS.items()), ""]
    for base, title in (("m", "買う時刻の単勝の確率を出発点に"), ("p_close", "学びを移した予想（いちばん良い形）を出発点に")):
        out += [f"## 勝ち馬の当たり具合: {title}", "", common.table(head, final_pools.compare(parts, sets, base)), ""]
    out += ["## 締め切りまでのオッズの動き（log(確定 ÷ 買う時刻)）を、券種の間のずれで当てられるか", "", *drift_lines(parts, have), ""]
    (common.REPORTS / f"44-発走前の券種の情報-K{offset}{TAIL}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


def drift_lines(parts: dict[str, pd.DataFrame], have: dict[str, str]) -> list[str]:
    """今の動きの予想（drift_full）の残りを、券種の間のずれとその動きの足し算で当てる（式は作る期間で決める）。"""
    gaps = [f"g{column[1:]}{tail}" for column in have.values() for tail in ("", "_move")]

    def matrix(part: pd.DataFrame, names: list[str]) -> np.ndarray:
        return np.column_stack([np.ones(len(part)), part["drift_full"].to_numpy(float), *[part[name].to_numpy(float) for name in names]])

    rows = []
    for title, names in (("今の動きの予想だけ", []), *[(name, [f"g{column[1:]}", f"g{column[1:]}_move"]) for name, column in have.items()], ("全部", gaps)):
        weights = np.linalg.lstsq(matrix(parts["作る"], names), parts["作る"]["drift"].to_numpy(float), rcond=None)[0]
        row = [title, "・".join(f"{name} {weight:+.2f}" for name, weight in zip(("切片", "今の予想", *names), weights))]
        for part in parts.values():
            truth, guess = part["drift"].to_numpy(float), matrix(part, names) @ weights
            row += [f"{np.abs(truth - guess).mean():.4f}", common.pct(1 - ((truth - guess) ** 2).sum() / ((truth - truth.mean()) ** 2).sum())]
        rows.append(row)
    return [common.table(["足すもの", "式", *[f"{period}の{what}" for period in parts for what in ("外れの平均", "当たった割合")]], rows)]


if __name__ == "__main__":
    main()
