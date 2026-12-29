"""◎ の選び方の比べに使う、交流重賞の「馬の表」（top_pick.COLUMNS）を、保存済みの研究の表から作る。学習はしない。保存済みの表は読むだけ。

    python top_pick_graded.py          # 印の比べ/horses-交流重賞.parquet に書き、確かめを出す

列の出どころ（決めた方式のバックテスト c13_backtest.py・g_cards.py と同じ元）:

- レース … data/races.parquet の交流重賞の、base.PERIODS の3つの期間。「最後」は門（final_gate）を通さず、日付で切って読む（門は開け終えている）。
  中止のレース（払戻の表に無い）は、走った馬がいないので入らない。
- 馬 … data/entries.parquet。出走取消・発走除外・競走除外（money.NOT_RUN）の馬は入れない。競走中止の馬は、走った馬として入れる（着順は欠損）。
- odds … data/raw-0B41[-最後].parquet の、発走 14 分前の発表の単勝（odds.live と同じ読み方。20 分を超えて古い発表のレースは、オッズが無いものとして欠損）。
- p_market … 単勝オッズの逆数の割合（g_card.runners の m と同じ作り方）。
- p_own … graded/data/ability[-最後].parquet の p_own（c04_ability.py の専用の予想。その日のオッズを使わない）。
- p_mix … 市場の確率を出発点に、専用の予想と同じ材料でずらした勝つ確率（g_shift）。「作る」「選ぶ」は c08_board.py が保存した horses-14.parquet の p。
  「最後」は保存した表が無いので、保存済みのその年のモデル（model-<年>.pkl。その年より前だけで学んだもの）を、c08_board.py と同じ手順で当てる。
  決めた方式は、買う馬（◎）を市場の確率だけで決めている。この確率は、研究で比べた「市場＋独自」の予想で、決めた方式の買い目には使っていない。
- finish … entries.parquet の確定の着順。win_pay・place_pay … money.settle（data/payouts.parquet）で 100 円ずつ精算した払戻（印ごとの成績の表と同じ精算）。
- live_mark … strategy.decide を、g_cards.cards と同じ作り方の「買う時刻に見えている表」に当てた印。

3つの確率は、表に残った馬（走った馬）の中で足して 1 にする（買う時刻にはオッズや予想が付いていて、あとで除外になった馬の分を詰める）。
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
GRADED = ANALYSIS / "graded"
for folder in (ANALYSIS, GRADED, Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import money  # noqa: E402
import raw_odds  # noqa: E402
import top_pick  # noqa: E402

import g_common as g  # noqa: E402
import g_shift as shift  # noqa: E402
from g_card import Card  # noqa: E402

TARGET = base.GRADED
MINUTES = base.MAIN_MINUTES
OUT = base.REPORTS / "印の比べ" / f"horses-{TARGET}.parquet"
KEY = ["race_id", "horse_no"]
PROBABILITIES = ("p_market", "p_own", "p_mix")
#: 表の出どころ（ファイルの名前の尾）と、その表で作る期間。「最後」の分は、最後の評価が作った別の表にある。
SOURCES = (("", ("作る", "選ぶ")), ("-最後", ("最後",)))
SCRATCHED = "1"                    # 出走取消（買う時刻より前に抜けた馬。g_cards.cards と同じ扱い）
JRA_BASES = ("1", "2")             # 所属が美浦・栗東（g_cards.cards と同じ）


def load_strategy() -> ModuleType:
    """交流重賞の strategy.py を、ほかの対象の同じ名前の部品と取り違えない名前で読み込む。"""
    spec = importlib.util.spec_from_file_location("graded_strategy", GRADED / "strategy.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


strategy = load_strategy()


def races() -> pd.DataFrame:
    """3つの期間の交流重賞（race_id・race_date・period）。中止のレースも入っている。"""
    table = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    table = table[table["target"] == TARGET].rename(columns={"date": "race_date"})
    table["period"] = [base.period_of(TARGET, day) for day in table["race_date"]]
    return table.loc[table["period"].isin(list(base.PERIODS[TARGET])), ["race_id", "race_date", "period"]].reset_index(drop=True)


def snapshot(ids: list[str], tag: str) -> pd.DataFrame:
    """発走 14 分前の発表の、単勝と複勝の下限（race_id・horse_no・win・place_low）。odds.live と同じ読み方で、古すぎる発表のレースは入れない。"""
    raw = pd.read_parquet(base.DATA / f"raw-0B41{tag}.parquet", filters=[("which", "==", f"K{MINUTES}"), ("race_id", "in", ids)]).sort_values("race_id").reset_index(drop=True)
    raw = raw[raw["minutes_before"] - MINUTES <= base.STALE_MINUTES].reset_index(drop=True)
    parsed = raw_odds.parse_o1(raw["raw"])
    row, column = np.nonzero(np.isfinite(parsed["win"]))
    return pd.DataFrame({"race_id": raw["race_id"].to_numpy()[row], "horse_no": column + 1, "win": parsed["win"][row, column], "place_low": parsed["place_low"][row, column]})


@lru_cache(maxsize=None)
def params(year: str) -> dict[str, object]:
    """その年より前だけで決めた、複勝の確率と値段の係数（c08_board.params_for が保存したもの。読むだけ）。"""
    return json.loads((g.DATA / f"params-{year}.json").read_text(encoding="utf-8"))


def saved_model(year: str) -> dict[str, object]:
    """その年より前だけで学んだ、保存済みのモデル（g_shift.model_of が保存したもの。読むだけで、ここでは学習しない）。"""
    model = pickle.loads((g.DATA / f"model-{year}.pkl").read_bytes())
    if model["before"] != f"{year}-01-01":
        raise ValueError(f"model-{year}.pkl は {model['before']} より前で学んだもので、{year} 年のレースに当てるものではない")
    return model


def mixed(snap: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """市場と材料を合わせた勝つ確率（race_id・horse_no・p）。c08_board.py と同じ手順（買う時刻の単勝のある馬に、その年のモデルを当てる）。"""
    rows = snap[[*KEY, "win"]].merge(table, on=KEY, how="inner")
    parts = [shift.apply(saved_model(year), some, "win")[[*KEY, "p"]] for year, some in rows.groupby(rows["race_date"].str[:4])]
    return pd.concat(parts, ignore_index=True)


def mix_of(tag: str, snap: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """研究の期間は保存した表の p、「最後」は保存済みのモデルを当てた p。"""
    if tag:
        return mixed(snap, table)
    return pd.read_parquet(g.DATA / f"horses-{MINUTES}.parquet", columns=[*KEY, "p"])


def cards(entered: pd.DataFrame, own: pd.DataFrame, snap: pd.DataFrame, sold: dict[str, tuple[str, ...]]) -> dict[str, Card]:
    """g_cards.cards と同じ作り方の、買う時刻に見えている表。発走の直前に除外になる馬は、買う時刻には分からないので残す。"""
    fresh = set(snap["race_id"])
    part = entered.loc[entered["abnormal"] != SCRATCHED, [*KEY, "frame", "is_jra"]].merge(own, on=KEY, how="left").merge(snap, on=KEY, how="left")
    return {race: Card(race, rows.drop(columns="race_id"), sold.get(race, ()), params(race[:4]), race in fresh) for race, rows in part.groupby("race_id")}


def marks(found: dict[str, Card]) -> pd.DataFrame:
    """決めた方式の印（race_id・horse_no・live_mark）。買い目を作れないレース（中止）には印が無い。"""
    rows = []
    for race, card in found.items():
        try:
            made = strategy.decide(card)
        except strategy.NoTicket:
            continue
        rows += [(race, number, mark) for number, mark in made.marks.items()]
    return pd.DataFrame(rows, columns=[*KEY, "live_mark"])


def paid(rows: pd.DataFrame, ticket: str, book: money.Book, name: str) -> pd.DataFrame:
    """その券種を1頭ずつ 100 円買ったときの払戻（race_id・horse_no・``name``）。発売の無いレースは入らない（欠損になる）。c13_backtest.mark_table と同じ精算。"""
    on_sale = set(book.sold.loc[(book.sold["ticket"] == ticket) & (book.sold["sold"] == 1), "race_id"])
    bets = rows[rows["race_id"].isin(on_sale)].assign(ticket=ticket, a=lambda d: d["horse_no"], b=0, c=0, stake=100)[["race_id", "ticket", "a", "b", "c", "stake"]]
    done = money.settle(bets, book)
    return pd.DataFrame({"race_id": done["race_id"], "horse_no": done["a"], name: done["paid"].where(~done["refunded"])})


def part(tag: str, listed: pd.DataFrame, entered: pd.DataFrame, sold: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    """1つの出どころ（研究の期間、または「最後」）の馬の表。走った馬だけ。確率は、まだ足して 1 にしていない。"""
    mine = entered[entered["race_id"].isin(set(listed["race_id"]))]
    snap, table = snapshot(list(listed["race_id"]), tag), pd.read_parquet(g.DATA / f"ability{tag}.parquet")
    own = table[[*KEY, "p_own"]]
    mark = marks(cards(mine, own, snap, sold))
    out = mine.loc[~mine["abnormal"].isin(money.NOT_RUN), [*KEY, "finish"]].merge(listed, on="race_id")
    out = out.merge(snap[[*KEY, "win"]].rename(columns={"win": "odds"}), on=KEY, how="left").merge(own, on=KEY, how="left")
    return out.merge(mix_of(tag, snap, table).rename(columns={"p": "p_mix"}), on=KEY, how="left").merge(mark, on=KEY, how="left")


def unscaled() -> pd.DataFrame:
    """馬の表。確率は保存してあったまま（走らなかった馬の分が抜けて、足して 1 にならないレースがある）。"""
    listed, book = races(), money.Book.read()
    listed = listed[listed["race_id"].isin(set(book.payouts["race_id"]))]          # 中止のレースには払戻が無い
    entered = pd.read_parquet(base.DATA / "entries.parquet", filters=[("race_id", "in", list(listed["race_id"]))]).assign(is_jra=lambda d: d["base_code"].isin(JRA_BASES))
    on_sale = book.sold[(book.sold["sold"] == 1) & book.sold["race_id"].isin(set(listed["race_id"]))]
    sold = {race: tuple(tickets) for race, tickets in on_sale.groupby("race_id")["ticket"]}
    out = pd.concat([part(tag, listed[listed["period"].isin(periods)], entered, sold) for tag, periods in SOURCES], ignore_index=True)
    out["finish"] = out["finish"].where(out["finish"] > 0).astype(float)
    out["p_market"] = 1.0 / out["odds"]
    out["live_mark"] = out["live_mark"].fillna("")
    for ticket, name in (("単勝", "win_pay"), ("複勝", "place_pay")):
        out = out.merge(paid(out, ticket, book, name), on=KEY, how="left")
    return out.sort_values(["race_date", *KEY]).reset_index(drop=True)


def scaled(table: pd.DataFrame) -> pd.DataFrame:
    """3つの確率を、レースの中（表に残った馬）で足して 1 にして、決まった列だけにする。"""
    out = table.copy()
    for column in PROBABILITIES:
        out[column] = out[column] / out.groupby("race_id")[column].transform("sum")
    return out[list(top_pick.COLUMNS)]


def horses() -> pd.DataFrame:
    return scaled(unscaled())


def lacking(table: pd.DataFrame, column: str) -> int:
    """その列の欠けた馬がいるレースの数。"""
    return int(table.loc[table[column].isna(), "race_id"].nunique())


def show_counts(table: pd.DataFrame) -> None:
    """確かめ 1・4: 期間ごとのレース数・頭数・欠けているレース数、勝ち馬と払戻のあるレースの割合。"""
    for period, rows in [*table.groupby("period", sort=False), ("合計", table)]:
        winners = (rows["finish"] == 1).groupby(rows["race_id"]).sum()
        paying = (rows["win_pay"] > 0).groupby(rows["race_id"]).any()
        print(f"{period}: {rows['race_id'].nunique()} レース・{len(rows):,} 頭。欠けた馬のいるレース", {name: lacking(rows, name) for name in ("odds", *PROBABILITIES, "win_pay", "place_pay")},
              f"着順の欠けた馬 {int(rows['finish'].isna().sum())} 頭・勝ち馬のいないレース {int((winners == 0).sum())}・勝ち馬が1頭のレース {(winners == 1).mean():.1%}・単勝の払戻のあるレース {paying.mean():.1%}")


def show_sums(raw: pd.DataFrame, table: pd.DataFrame) -> None:
    """確かめ 2: レースごとの確率の合計（足して 1 にする前と後）。全部の馬に値があるレースで見る。

    足す前の p_market は単勝オッズの逆数のまま（控除の分だけ 1 を超える）なので、前の合計は p_own・p_mix だけ見る。
    """
    for column in PROBABILITIES:
        whole = raw[column].notna().groupby(raw["race_id"]).transform("all")
        before, after = raw[whole].groupby("race_id")[column].sum(), table[whole].groupby("race_id")[column].sum()
        short = "" if column == "p_market" else f"・足して 1 にする前に 1 でなかったレース {int(((before - 1).abs() > 1e-9).sum())}（ずれの最大 {(before - 1).abs().max():.4f}）"
        print(f"{column}: 値のそろったレース {len(before)}{short}・足して 1 にしたあとのずれの最大 {(after - 1).abs().max():.2e}")


def show_top_mark(table: pd.DataFrame) -> None:
    """確かめ 3: 決めた方式の ◎ と、1番人気の成績（graded/10-印と推奨度.md・最後の評価.md の ◎ の行と比べる）。"""
    ranked = top_pick.ranked(table)
    for title, rows in (("決めた方式の◎", ranked[ranked["live_mark"] == top_pick.TOP_MARK]), ("1番人気（オッズのあるレース）", ranked[(ranked["pop"] == 1) & ranked["odds"].notna()])):
        for period, some in rows.groupby("period", sort=False):
            rates = [(some["finish"] <= line).mean() for line in (1, 2, 3)]
            print(f"{title}・{period}: {len(some)} 頭・勝率 {rates[0]:.1%}・連対率 {rates[1]:.1%}・3着以内率 {rates[2]:.1%}・単勝の回収率 {some['win_pay'].mean() / 100:.1%}・複勝の回収率 {some['place_pay'].mean() / 100:.1%}")


def show_same_as_saved(raw: pd.DataFrame) -> None:
    """確かめ 3 の続き: 保存済みの研究の表と同じか（買った馬 = ◎・買う時刻の単勝・市場と材料を合わせた確率）。"""
    bought = pd.concat([pd.read_parquet(base.DATA / f"bets-{TARGET}-{period}-K{MINUTES}.parquet", columns=["race_id", "a"]) for period in base.PERIODS[TARGET]])
    top = raw.loc[raw["live_mark"] == top_pick.TOP_MARK, ["race_id", "horse_no"]].merge(bought, on="race_id", how="outer")
    print(f"◎ と保存済みの買い目の馬: {len(top)} レースのうち、同じ {int((top['horse_no'] == top['a']).sum())}・違う {int((top['horse_no'] != top['a']).sum())}")
    saved = pd.read_parquet(g.DATA / f"horses-{MINUTES}.parquet", columns=[*KEY, "win", "p", "race_date"])
    both = saved.merge(raw[[*KEY, "odds", "p_mix"]], on=KEY, how="inner")
    print(f"horses-{MINUTES}.parquet と重なる {len(both):,} 頭: 単勝のずれの最大 {(both['win'] - both['odds']).abs().max():.2e}・p のずれの最大 {(both['p'] - both['p_mix']).abs().max():.2e}")
    again = mixed(saved[[*KEY, "win"]], pd.read_parquet(g.DATA / "ability.parquet")).merge(saved[[*KEY, "p"]], on=KEY, suffixes=("_again", ""))
    print(f"保存済みのモデルを当て直した p（「最後」で使う手順）と、保存した p: {len(again):,} 頭・ずれの最大 {(again['p_again'] - again['p']).abs().max():.2e}")


def main() -> None:
    raw = unscaled()
    table = scaled(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)
    print(f"{OUT.name}: {table['race_id'].nunique()} レース・{len(table):,} 頭")
    show_counts(table)
    show_sums(raw, table)
    show_top_mark(table)
    show_same_as_saved(raw)


if __name__ == "__main__":
    main()
