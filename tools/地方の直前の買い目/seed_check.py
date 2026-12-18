"""地方の直前の買い目: 学習の乱数の種だけを変えると、勝負のレースの数・的中・回収率がどれだけ動くかを、過去のレースで確かめる。

    uv run python tools/地方の直前の買い目/seed_check.py                             # 本番の種と、別の種 2組（1組 15〜20分。3組で約1時間）
    uv run python tools/地方の直前の買い目/seed_check.py --seeds 100,101,102 400,401,402

組ごとに、check.py と同じ手順（3か月ごとに、それより前のレースだけで学び直す。``LateWalkForward``）で値を付け、同じ決まり（``LateFlow``）で
買い目を決めて、確定の払戻で数える。違うのは乱数の種だけ。表は、組ごとの成績と、基準の組（先頭。本番と同じ種）の買い目を
「全部の組でそろったレース」と「組で割れたレース」に分けた成績。結果は標準出力と reports/地方の直前の買い目/seed-check.md。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[1]
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import pandas as pd  # noqa: E402

from 共通 import cli, db, render  # noqa: E402

from 地方の直前の買い目.late_columns import RACE_DATE, RACE_ID  # noqa: E402
from 地方の直前の買い目.late_flow import LateFlow  # noqa: E402
from 地方の直前の買い目.late_models import SEEDS, LateModels  # noqa: E402
from 地方の直前の買い目.late_payouts import LatePayouts  # noqa: E402
from 地方の直前の買い目.late_pick import LatePick  # noqa: E402
from 地方の直前の買い目.late_settlement import LateSettlement  # noqa: E402
from 地方の直前の買い目.late_training_table import DEFAULT_PATH, LateTrainingTable  # noqa: E402
from 地方の直前の買い目.late_walk_forward import LateWalkForward  # noqa: E402
from 地方の直前の買い目.seed_spread_table import SeedSpreadTable  # noqa: E402

DEFAULT_OUT = _TOOLS.parent / "reports" / "地方の直前の買い目" / "seed-check.md"
#: 比べる種の組（先頭が本番と同じ種）。
DEFAULT_SEEDS: tuple[tuple[int, ...], ...] = (SEEDS, (200, 201, 202), (300, 301, 302))


def main(args: argparse.Namespace) -> None:
    rows = LateTrainingTable(args.table).load()
    flow = LateFlow()
    picks = {_name(seeds): _picks(rows, flow, seeds) for seeds in args.seeds}
    with db.open_db(args.db, default=db.LOCAL) as con:
        payouts = LatePayouts.load(con, f"{rows[RACE_DATE].min():%Y%m%d}", f"{rows[RACE_DATE].max():%Y%m%d}")
    settlement = LateSettlement(payouts)
    note = ("組ごとに、3か月ごとに前のレースだけで学び直して値を付け、今の決まりで買い目を決めた。違うのは学習の乱数の種だけ。"
            "「そろった」は、全部の組が勝負と見て、軸の馬も同じだったレース。合計は 6つの券種（1点 100円）。")
    text = render.render(SeedSpreadTable().table({name: settlement.settle(part) for name, part in picks.items()}, note), "markdown")
    render.write(text, args.out, fmt="markdown")
    print(text)


def _picks(rows: pd.DataFrame, flow: LateFlow, seeds: tuple[int, ...]) -> list[tuple[str, LatePick]]:
    """その種で学び直して値を付け、買い目を決める。"""
    scored = LateWalkForward(fit=lambda train: LateModels.fit(train, seeds)).run(rows)
    return [(str(rid), pick) for rid, race in scored.groupby(RACE_ID) for pick in flow.decide(race).picks]


def _name(seeds: tuple[int, ...]) -> str:
    return "種 " + "・".join(str(seed) for seed in seeds)


def _seeds(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(","))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--table", type=Path, default=DEFAULT_PATH, help=f"学習用の表（既定: {DEFAULT_PATH}）")
    parser.add_argument("--seeds", type=_seeds, nargs="+", default=list(DEFAULT_SEEDS), metavar="種,種,種",
                        help="比べる種の組（1組はコンマ区切り。先頭が基準。既定: 本番の種と 200,201,202 と 300,301,302）")
    parser.add_argument("--db", type=Path, default=None, help="地方の元DB のパス（既定: ../nvdata-store/nvdata.duckdb か環境変数 YOSOU_LOCAL_DB）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"結果を書く先（既定: {DEFAULT_OUT}）")
    return parser


if __name__ == "__main__":
    cli.run(build_parser(), main)
