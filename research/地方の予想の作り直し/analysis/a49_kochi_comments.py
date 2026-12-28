"""高知の「レース後の騎手コメント」を、次のレースの材料にできるか（市場が見落としているか）を確かめる。

    uv run python "research/地方の予想の作り直し/analysis/a49_kochi_comments.py" 12

- 元は a46 が集めた本文（reports/…/外部の情報/高知/comments）。1レース・1頭につき1つのコメントを読み、下の TOPICS（結果を見る前に決めた語の決まり）で印を付ける。
- 材料は「高知で走った前のレース（LAST_DAYS 日以内）のコメントの印」。コメントは当日に公開されるので、前の開催日までのものだけを使う。
- 物差しは a44 と同じ: いちばん良い予想（学びを移した予想）に印を足したときの、勝ち馬の対数尤度の差 ÷ 標準誤差。
  重みは作る期間だけで決め、選ぶ期間にそのまま当てる。採る決まりも同じ（作る期間で 2 超、選ぶ期間でも同じ向き）。まとめて足した形を先に見る。
最後の評価の期間は読まない。出力は data/kochi-comments.parquet と reports/地方の予想の作り直し/49-高知の騎手コメント-K<K>.md。
"""

from __future__ import annotations

import gzip
import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a21_softmax  # noqa: E402
import a43_final_pools as final_pools  # noqa: E402
import a46_kochi_pages as pages  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

LAST_DAYS = 60
RIDGE = 5.0
TOPICS = {
    "スタートの失敗": r"出遅|立ち遅|躓|つまず|(?:スタート|ゲート|一歩目|出)(?:が|は|も|の出が)?[^。、けど]{0,6}(?:悪|遅|良くな(?!っ|り)|よくな(?!っ|り)|イマイチ|いまいち|もっさり|失敗|うるさ)|(?:スタート|ゲート)で(?!も)[^。、]{0,8}(?:トモ|落と|滑|暴)|立ち上が",
    "道中の不利": r"(?<!を受けず)不利(?!なく|なし)|挟ま|狭くな|ぶつ|当てられ|当たられ|寄られ|接触|どん詰|詰ま|包まれ|進路(?:が|を誤|も)|壁にな|落鉄|ブレーキ",
    "砂・揉まれ": r"砂を(?:被った|被って|被り|かぶ|嫌)|砂をかなり嫌|揉まれ(?!ず)|もまれ(?!ず)|キックバック",
    "展開が合わない": r"(?:展開|流れ|ペース)[^。、]{0,6}(?:厳し|速|早|合わ|向か|きつ|苦し)|前(?:が|は)(?:止まら|止まってくれな|残)|外を回|外々",
    "距離が合わない": r"距離(?:が|は|も)?[^。、]{0,4}(?:長(?!い脚)|短|合わ|忙)|\d{3,4}(?:m|ｍ|メートル)(?:は|が|だと|では)?[^。、]{0,4}(?:長|短|忙|合わ)|距離(?:が|は)?(?:もう少し|もっと)",
    "馬場が合わない": r"馬場[^。、]{0,8}(?:合わ|合ってな|重|厳し|苦|ダメ|向か|嫌|苦手)|この馬場で[^。]{0,12}(?:行けな|いけな)",
    "体の調子が悪い": r"疲れ|硬[いかさ]|太(?:い|め|か)|重さが|息が(?:入|持|も|でき|出来)|休み明け|元気が|状態(?:が|は|も)?(?:悪|良くな(?!っ|り)|よくな(?!っ|り)|イマイチ)|夏バテ|具合が(?:悪|良くな)",
    "上向き": r"(?:良|よ)くな(?:って|り|った|りそう)|状態(?:は|が|も)?(?:良(?!くな)|いい|上)|上向|変わってき|成長|順調|慣れて|覚えて",
    "強い・余裕": r"(?<!相手が)(?<!相手も)(?<!メンバーが)(?<!メンバーも)(?<!馬が)(?:強い|強かった)|余裕|楽に(?:勝|抜|走|行)|楽勝|力が(?:ある|違|上|抜け)|能力(?:が|は)(?:高|ある|上|違)|いい馬|良い馬|手応えが良|完勝",
    "相手が強い": r"(?:相手|メンバー|勝った馬|勝ち馬|上位|前の馬)(?:が|も|は)[^。、]{0,4}(?:強|速|早)|みんな(?:速|強)|力負け|スピード負け",
    "見込みがない": r"ダメ|駄目|反応(?:が|も)(?:な|悪)|(?:進んで|前に)(?:いか|行か)|行きっぷりが悪|手応え(?:が|も)(?:な|悪)|走る気|やめ|こんなもん|現状|足りない|置いて(?:行かれ|いかれ)|ついて(?:行けな|いけな)",
    "恵まれた": r"恵まれ|向いて(?:くれ|い)|向いた|味方|ハマ|はまっ",
}
LINE = re.compile(r"(\d{1,2})番[\s　]+(.+?)[\s　]+(\S+?)騎手[\s　]*(.*?)(?=\d{1,2}番[\s　]|この記事は|$)", re.S)


def parse(text: str) -> list[tuple[int, str]]:
    """本文から（馬番, コメント）を読む。コメントの無い馬は空の文字。"""
    plain = re.sub(r"[ \t\r\n]+", " ", html.unescape(re.sub(r"<[^>]*>", " ", text)))
    plain = plain.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    return [(int(number), re.sub(r"\s+", " ", comment).strip()) for number, _, _, comment in LINE.findall(plain)]


def marks(comment: str) -> dict[str, float]:
    return {name: float(bool(re.search(pattern, comment))) for name, pattern in TOPICS.items()}


def build() -> pd.DataFrame:
    """（日付・レース番号・馬番・コメント・印）の表。"""
    rows = []
    for path in sorted((pages.FOLDER / "comments").glob("*.html.gz")):
        name = path.name[:10]
        if f"{name[:4]}-{name[4:6]}-{name[6:8]}" >= common.TEST_FROM:
            continue
        rows += [{"date": f"{name[:4]}-{name[4:6]}-{name[6:8]}", "race_no": int(name[8:10]), "horse_no": number, "comment": comment, **marks(comment)}
                 for number, comment in parse(gzip.decompress(path.read_bytes()).decode("utf-8"))]
    table = pd.DataFrame(rows)
    table.to_parquet(common.DATA / "kochi-comments.parquet", index=False)
    return table


def attach(table: pd.DataFrame, comments: pd.DataFrame) -> pd.DataFrame:
    """``table``（race_id・horse_no・horse_id・race_date）に、その馬の前のコメントの印（c_*）と、コメントがあるか（c_any）を付ける。"""
    runs = pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", "horse_id"], filters=[("year", ">=", 2024), ("venue_code", "==", pages.KOCHI)])
    runs["date"] = runs["race_id"].str[:4] + "-" + runs["race_id"].str[4:6] + "-" + runs["race_id"].str[6:8]
    runs["race_no"] = runs["race_id"].str[14:16].astype(int)
    past = comments[comments["comment"].str.len() > 0].merge(runs[["date", "race_no", "horse_no", "horse_id"]], on=["date", "race_no", "horse_no"], how="inner")
    past = past[["horse_id", "date", *TOPICS]].rename(columns={name: f"c_{name}" for name in TOPICS})
    past["when"] = pd.to_datetime(past["date"])
    left = table.assign(when=pd.to_datetime(table["race_date"])).sort_values("when")
    out = pd.merge_asof(left, past.drop(columns="date").sort_values("when"), on="when", by="horse_id", allow_exact_matches=False, tolerance=pd.Timedelta(days=LAST_DAYS))
    names = [f"c_{name}" for name in TOPICS]
    out["c_any"] = out[names[0]].notna().astype(float)
    out[names] = out[names].fillna(0.0)
    return out.drop(columns="when").sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)


def score_rows(parts: dict[str, pd.DataFrame], sets: dict[str, list[str]], base: str) -> list[list[str]]:
    starts = {period: a21_softmax.race_starts(part["race_id"]) for period, part in parts.items()}
    won = {period: part["won"].to_numpy(float) for period, part in parts.items()}

    def values(names: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        x = {period: np.column_stack([np.log(part[base].clip(lower=1e-6)), *[part[name] for name in names]]) for period, part in parts.items()}
        weights = final_pools.fit(x["作る"], won["作る"], starts["作る"], ridge=RIDGE)
        return weights, {period: final_pools.per_race(a21_softmax.group_softmax(x[period] @ weights, starts[period]), won[period]) for period in parts}

    _, plain = values(["c_any"])
    rows = []
    for title, names in sets.items():
        weights, found = values(["c_any", *names])
        row = [title, "・".join(f"{name[2:]} {weight:+.2f}" for name, weight in zip(names, weights[2:]))]
        for period in parts:
            gap = found[period] - plain[period]
            row += [f"{gap.mean():+.4f}", f"{gap.mean() / max(gap.std(ddof=1), 1e-9) * len(gap) ** 0.5:+.1f}"]
        rows.append(row)
    return rows


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    comments = build()
    table = frame.deck(offset, "作る＋選ぶ")
    table = table[table["race_id"].str[8:10] == pages.KOCHI]
    table = table.merge(pd.read_parquet(common.DATA / f"transfer-K{offset}-b5.parquet")[["race_id", "horse_no", "p_close"]], on=["race_id", "horse_no"], how="left")
    if "horse_id" not in table:
        table = table.merge(pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", "horse_id"], filters=[("year", ">=", 2024)]), on=["race_id", "horse_no"], how="left")
    table = table[table["ran"] & table["final_odds"].notna()].copy()
    table = table[table.groupby("race_id")["won"].transform("sum") == 1].copy()
    table["p_close"] = frame.normalize_in_race(table.assign(p_close=table["p_close"].fillna(1e-6)), "p_close")
    table = attach(table, comments)
    parts = {period: table[frame.period_mask(table["race_date"], period)].reset_index(drop=True) for period in ("作る", "選ぶ")}
    every = [f"c_{name}" for name in TOPICS]
    sets = {"全部まとめて": every, **{name: [f"c_{name}"] for name in TOPICS}}
    share = [[name, f"{int(comments[name].sum()):,}", common.pct(comments[name].mean()), *[common.pct(part[f"c_{name}"].mean()) for part in parts.values()]] for name in TOPICS]
    out = [f"# 高知の騎手コメントは、次のレースの材料になるか（発走 {offset} 分前）", "",
           f"コメント {len(comments):,} 件（{comments['date'].min()}〜{comments['date'].max()}）。高知のレース: {'・'.join(f'{period} {part.race_id.nunique():,}' for period, part in parts.items())}。"
           f"前のコメントがある馬の割合: {'・'.join(f'{period} {common.pct(part.c_any.mean(), 0)}' for period, part in parts.items())}。最後の評価の期間は含めていない。", "",
           f"採る決まり: 差 ÷ 標準誤差 が作る期間で 2 超、選ぶ期間でも同じ向き。1つずつの行は {len(TOPICS)} 個を同時に見ているので、偶然に 2 を超えるものが出やすい。", "",
           common.table(["足す印", "重み（作る期間で決めた）", *[f"{period}の{what}" for period in parts for what in ("差", "差 ÷ 標準誤差")]], score_rows(parts, sets, "p_close")), "",
           "## 印の付いた割合", "", common.table(["印", "件数", "コメントのうち", *[f"{period}の馬のうち" for period in parts]], share), ""]
    (common.REPORTS / f"49-高知の騎手コメント-K{offset}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
