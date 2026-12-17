"""候補案の比較に入ったレースと、入らなかったレースの件数の表を作る。"""

from __future__ import annotations

from 共通.render import Table

from 今週の予想 import full_field_type_candidate, place_only_candidate
from 今週の予想.candidate_plans import VERSION_KEY

from 候補案の比較.candidate_race import CandidateRace


class CoverageReport:
    """欠けを隠さないための表。通知の記録のある開催日・投稿できた通知のレース・結果の届いたレース（``counts``。``CandidateDays``）と、
    そのうち型を判定できたレース・買い目を出したレース・出走しなかった馬のいたレース・候補案ごとの記録のあるレース・候補案の版ごとのレース。"""

    def build(self, races: list[CandidateRace], counts: dict[str, int]) -> Table:
        versions = sorted({str((race.record.candidates or {}).get(VERSION_KEY, "記録なし")) for race in races})
        rows = [[name, count] for name, count in counts.items()]
        rows += [["型を判定できたレース", sum(1 for race in races if race.record.decision.kind)],
                 ["買い目を出したレース", sum(1 for race in races if race.record.decision.tickets)],
                 ["出走しなかった馬のいたレース", sum(1 for race in races if race.not_ran)]]
        rows += [[f"候補案「{name}」の記録のあるレース", sum(1 for race in races if race.candidate(name) is not None)]
                 for name in (full_field_type_candidate.NAME, place_only_candidate.NAME)]
        rows += [[f"候補案の版 {version} のレース", sum(1 for race in races if str((race.record.candidates or {}).get(VERSION_KEY, "記録なし")) == version)]
                 for version in versions]
        return Table(["項目", "件数"], rows, title="比べたレースの件数",
                     note="候補案は、通知の内容を変えずに、通知のときと同じ入力で並べて記録したもの。版の違うレースは、分けて読む")
