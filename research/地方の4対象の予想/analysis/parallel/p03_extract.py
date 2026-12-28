"""元DB の写しから、レース・出走馬・払戻・返還・発売の有無を取り出し直す（b01_extract.py・a04_extract.py と同じ部品を、作業の置き場で使う）。

- 確定オッズは枠連・枠単だけを取り出し直す（発売の取りやめを見分けるのに使う。予想と買い目には使わない）。
- 結果がまだそろっていない開催日（取り込みの前に流した日）は、作業/結果待ちの日.json に書く。その日のレースは、今回は台帳に入れず、結果が入ったあとの回で入れる
  （予想の材料は確定した成績の表から作るので、結果の無い日のレースは、材料がそろわない）。
"""

from __future__ import annotations

import json

import places
import a04_extract
import b01_extract
import base
import common
import duckdb
import pandas as pd

CANCELLED = "9"


def pending_days(races: pd.DataFrame, paid: set[str], first: str, end: str) -> list[str]:
    """結果がまだそろっていない開催日。

    対象のレース（中止を除く）に、払戻の無いものが残っている日。ただし、結果の入っているいちばん新しい日より前の日は、抜けがあっても待たない
    （取り込みはもう先の日へ進んでいるので、そのレースの結果は入らないものとして扱う）。
    """
    part = races[(races["target"] != base.OTHER) & (races["date"] >= first) & (races["date"] < end) & (races["stage"] != CANCELLED)]
    done = part["race_id"].isin(paid)
    newest = part.loc[done, "date"].max() if done.any() else ""
    complete = done.groupby(part["date"]).all()
    return sorted(day for day, whole in complete.items() if not whole and day >= newest)


def main() -> None:
    end = places.must_be_parallel()
    common.lower_priority()
    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    con.execute("SET threads = 4")
    races = b01_extract.races(con)
    races.to_parquet(base.DATA / "races.parquet", index=False)
    chosen = races[races["target"] != base.OTHER]
    for name, build in (("entries", b01_extract.entries), ("payouts", b01_extract.payouts), ("refunds", b01_extract.refunds), ("sold", b01_extract.sold)):
        table = build(con)
        table[table["race_id"].isin(set(chosen["race_id"]))].reset_index(drop=True).to_parquet(base.DATA / f"{name}.parquet", index=False)
    b01_extract.final_odds(con, chosen, base.FRAME_TICKETS)
    a04_extract.races(con).to_parquet(common.DATA / "races.parquet", index=False)
    con.close()
    waiting = pending_days(races, set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"]), places.START, end)
    places.PENDING.write_text(json.dumps(waiting, ensure_ascii=False), encoding="utf-8")
    new = chosen[(chosen["date"] >= places.START) & (chosen["date"] < end)]
    print(f"記録する期間のレース: {new.groupby('target').size().to_dict()}・結果待ちの日: {waiting or 'なし'}", flush=True)


if __name__ == "__main__":
    main()
