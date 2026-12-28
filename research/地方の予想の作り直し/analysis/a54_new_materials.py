"""まだ作っていない材料を6組作り、市場と今の材料の全部を足した予想に、さらに情報を足すかを確かめる。

    uv run python "research/地方の予想の作り直し/analysis/a54_new_materials.py"

6組（結果を見る前に決めた。どれも、そのレースの前の日までに分かることだけで作る）:
- 相手のその後: 前走で戦った相手が、その次のレースで人気より走ったか（前走のレベルを、あとから分かった成績で測り直す）。自分より後ろだった相手だけの値も。
- 騎手の選択: 前走の騎手が、今日は同じレースの別の馬に乗っている（選ばれなかった）／今日の騎手が、前走で乗った馬がほかにもいる中でこの馬を選んだ。
- 直接対決: 今日の相手と、近い 5 走の中で一緒に走ったときの勝ち越し。
- 最近の調子: 厩舎と騎手の、直近 30 日の「勝った数 − 市場から見た勝つ数」。
- 同じ厩舎: 同じ厩舎の馬がほかに出ているか、その中で市場の評価が低いほうか。
- 前走の馬連: 前走と近 3 走で、馬連が単勝のわりに売れていたか。

- 出発点は a36 の「確定の単勝＋材料を全部」（種 5 つの平均・その年より前だけで学んだもの）。重みは 2022-01〜2024-06 で決め、作る期間と選ぶ期間にそのまま当てる。
- 物差し: 勝ち馬の対数尤度の差 ÷ 標準誤差。採る決まり: 作る期間で 2 超、選ぶ期間でも同じ向き。
最後の評価の期間は読まない。出力は data/new-materials.parquet と reports/地方の予想の作り直し/54-新しい材料.md。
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
import a48_quinella_transfer as quinella  # noqa: E402
import a51_long_ceiling as long_ceiling  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

FIRST_YEAR = 2020
LAST_RUNS = 5
RECENT_DAYS = 30
GROUPS = {
    "相手のその後": ["n_rivals_next", "n_beaten_next", "n_rivals_known"],
    "騎手の選択": ["n_left_by_jockey", "n_chosen_by_jockey"],
    "直接対決": ["n_head_to_head", "n_met"],
    "最近の調子": ["n_trainer_recent", "n_jockey_recent"],
    "同じ厩舎": ["n_stablemates", "n_second_string"],
    "前走の馬連": ["n_gap_last", "n_gap_mean3"],
}
DESIGN = ("2022-01-01", "2024-07-01")


def runs() -> pd.DataFrame:
    """出走した馬の表（日付の順）。市場の確率・人気より走った度合い・前走のレースを付ける。"""
    names = ["race_id", "race_date", "horse_no", "horse_id", "jockey_code", "trainer_code", "ran", "finish", "win_odds"]
    table = pd.read_parquet(common.FEATURES, columns=names, filters=[("year", ">=", FIRST_YEAR)])
    table = table[table["ran"] & (table["win_odds"] > 0) & (table["race_date"] < common.TEST_FROM)].copy()
    groups = table.groupby("race_id")
    inverse = 1.0 / table["win_odds"]
    table["m"] = inverse / inverse.groupby(table["race_id"]).transform("sum")
    size = groups["horse_no"].transform("size")
    table["place"] = table["finish"].where(table["finish"] > 0, size)
    table["beat"] = (groups["win_odds"].rank(method="average") - table["place"]) / size          # 人気より前に来た割合
    table["won"] = (table["finish"] == 1).astype(float)
    table = table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    horse = table.groupby("horse_id")
    for name in ("race_id", "race_date", "place", "jockey_code"):
        table[f"last_{name}"] = horse[name].shift(1)
    table["next_date"], table["next_beat"] = horse["race_date"].shift(-1), horse["beat"].shift(-1)
    return table


def rivals_after(table: pd.DataFrame) -> pd.DataFrame:
    """前走の相手の、その次のレースの成績（今日より前に終わったものだけ）。"""
    mine = table.loc[table["last_race_id"].notna(), ["race_id", "horse_no", "horse_id", "race_date", "last_race_id", "last_place"]]
    rivals = table.loc[table["next_date"].notna(), ["race_id", "horse_id", "place", "next_date", "next_beat"]].rename(columns={"race_id": "last_race_id", "horse_id": "rival"})
    pairs = mine.merge(rivals, on="last_race_id")
    pairs = pairs[(pairs["rival"] != pairs["horse_id"]) & (pairs["next_date"] < pairs["race_date"])]
    pairs["behind"] = pairs["next_beat"].where(pairs["place"] > pairs["last_place"])
    found = pairs.groupby(["race_id", "horse_no"]).agg(total=("next_beat", "sum"), count=("next_beat", "size"), behind=("behind", "sum"), behinds=("behind", "count")).reset_index()
    found["n_rivals_next"], found["n_beaten_next"] = found["total"] / (found["count"] + 3), found["behind"] / (found["behinds"] + 3)          # 少ない数は 0 に寄せる
    found["n_rivals_known"] = np.log1p(found["count"])
    return found[["race_id", "horse_no", *GROUPS["相手のその後"]]]


def jockey_choice(table: pd.DataFrame) -> pd.DataFrame:
    """前走の騎手が今日の同じレースで別の馬に乗っているか、今日の騎手がほかの馬より自分を選んだか。"""
    riding = table[["race_id", "horse_no", "jockey_code"]].rename(columns={"horse_no": "other", "jockey_code": "last_jockey_code"})
    left = table.loc[table["jockey_code"] != table["last_jockey_code"], ["race_id", "horse_no", "last_jockey_code"]].merge(riding, on=["race_id", "last_jockey_code"])
    out = table[["race_id", "horse_no"]].copy()
    out["n_left_by_jockey"] = pd.MultiIndex.from_frame(out).isin(pd.MultiIndex.from_frame(left[["race_id", "horse_no"]])).astype(float)
    out["n_chosen_by_jockey"] = pd.MultiIndex.from_frame(out[["race_id", "horse_no"]]).isin(pd.MultiIndex.from_frame(left[["race_id", "other"]])).astype(float)
    return out


def head_to_head(table: pd.DataFrame) -> pd.DataFrame:
    """今日の相手と、近い走で一緒に走ったときの勝ち越し（1回ずつ +1 / −1。回数の少ない分は 0 に寄せる）。"""
    horse, parts = table.groupby("horse_id"), []
    for back in range(1, LAST_RUNS + 1):
        part = table[["race_id", "horse_no"]].assign(past=horse["race_id"].shift(back), place=horse["place"].shift(back))
        parts.append(part.dropna(subset=["past"]))
    past = pd.concat(parts, ignore_index=True)
    past = past[past.groupby(["race_id", "past"])["horse_no"].transform("size") > 1]
    pairs = past.merge(past, on=["race_id", "past"], suffixes=("", "_rival"))
    pairs = pairs[pairs["horse_no"] != pairs["horse_no_rival"]]
    pairs["net"] = np.sign(pairs["place_rival"] - pairs["place"])
    found = pairs.groupby(["race_id", "horse_no"]).agg(net=("net", "sum"), count=("net", "size")).reset_index()
    found["n_head_to_head"], found["n_met"] = found["net"] / (found["count"] + 3), np.log1p(found["count"])
    return found[["race_id", "horse_no", *GROUPS["直接対決"]]]


def recent(table: pd.DataFrame, code: str, name: str) -> pd.DataFrame:
    """直近 RECENT_DAYS 日（前の日まで）の「勝った数 − 市場から見た勝つ数」を、市場から見た勝つ数で割ったもの（少ない分は 0 に寄せる）。"""
    days = table.assign(day=pd.to_datetime(table["race_date"]), extra=table["won"] - table["m"]).groupby([code, "day"])[["extra", "m"]].sum()
    total = days.groupby(level=0).cumsum().reset_index().sort_values("day")
    left = table[["race_id", "horse_no", code]].assign(day=pd.to_datetime(table["race_date"]))

    def upto(ago: int) -> pd.DataFrame:
        some = left.assign(at=left["day"] - pd.Timedelta(days=ago)).sort_values("at")
        found = pd.merge_asof(some, total.rename(columns={"day": "at"}), on="at", by=code)
        return found.set_index(["race_id", "horse_no"])[["extra", "m"]].fillna(0.0)

    gap = upto(1) - upto(RECENT_DAYS + 1).reindex(upto(1).index)
    return (gap["extra"] / (gap["m"] + 2.0)).rename(name).reset_index()


def stable(table: pd.DataFrame) -> pd.DataFrame:
    groups = table.groupby(["race_id", "trainer_code"])
    mates = groups["horse_no"].transform("size") - 1
    second = (mates > 0) & (table["m"] < groups["m"].transform("max"))
    return table[["race_id", "horse_no"]].assign(n_stablemates=np.minimum(mates, 3).astype(float), n_second_string=second.astype(float))


def past_gap(table: pd.DataFrame) -> pd.DataFrame:
    work = table.merge(pd.read_parquet(quinella.STRENGTH), on=["race_id", "horse_no"], how="left")
    work["gap"] = quinella.gap(work["q_quinella"], work["m"])
    horse = work.groupby("horse_id")["gap"]
    backs = pd.concat([horse.shift(back) for back in (1, 2, 3)], axis=1)
    return work[["race_id", "horse_no"]].assign(n_gap_last=backs.iloc[:, 0].fillna(0.0), n_gap_mean3=backs.mean(axis=1).fillna(0.0))


def build() -> pd.DataFrame:
    started, table = time.perf_counter(), runs()
    out = table[["race_id", "horse_no"]]
    for part in (rivals_after(table), jockey_choice(table), head_to_head(table), recent(table, "trainer_code", "n_trainer_recent"), recent(table, "jockey_code", "n_jockey_recent"), stable(table), past_gap(table)):
        out = out.merge(part, on=["race_id", "horse_no"], how="left")
        print(f"{list(part.columns[2:])}（{time.perf_counter() - started:.0f} 秒）", flush=True)
    names = [name for some in GROUPS.values() for name in some]
    out[names] = out[names].fillna(0.0)
    return out


def main() -> None:
    common.lower_priority()
    path = common.DATA / "new-materials.parquet"
    if not path.exists() or "--refit" in sys.argv:
        build().to_parquet(path, index=False)
    table = long_ceiling.load().merge(pd.read_parquet(path), on=["race_id", "horse_no"], how="left")
    spans = {"決める": DESIGN, "作る": frame.PERIODS["作る"], "選ぶ": frame.PERIODS["選ぶ"]}
    parts = {name: table[(table["race_date"] >= first) & (table["race_date"] < end)].reset_index(drop=True) for name, (first, end) in spans.items()}
    starts = {name: a21_softmax.race_starts(part["race_id"]) for name, part in parts.items()}

    def score(names: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        x = {name: part[["base", *names]].to_numpy(float) for name, part in parts.items()}
        weights = final_pools.fit(x["決める"], parts["決める"]["won"].to_numpy(float), starts["決める"], ridge=20.0)
        return weights, {name: final_pools.per_race(a21_softmax.group_softmax(x[name] @ weights, starts[name]), part["won"].to_numpy(float)) for name, part in parts.items()}

    _, plain = score([])
    rows = []
    for title, names in {"6組まとめて": [name for some in GROUPS.values() for name in some], **GROUPS}.items():
        weights, found = score(names)
        row = [title, "・".join(f"{name[2:]} {weight:+.2f}" for name, weight in zip(names, weights[1:]))]
        for name in parts:
            gap = found[name] - plain[name]
            row += [f"{gap.mean():+.5f}", f"{gap.mean() / max(gap.std(ddof=1), 1e-12) * len(gap) ** 0.5:+.1f}"]
        rows.append(row)
    out = ["# まだ作っていなかった材料", "", "出発点は「確定の単勝＋今の材料を全部」の予想。重みは「決める」期間（2022-01〜2024-06）だけで決めた。最後の評価の期間は含めていない。", "",
           "レース: " + "・".join(f"{name} {part['race_id'].nunique():,}" for name, part in parts.items()), "",
           common.table(["足す材料", "重み", *[f"{name}の{what}" for name in parts for what in ("差", "差 ÷ 標準誤差")]], rows), ""]
    (common.REPORTS / "54-新しい材料.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
