// 予測値を条件に、全馬の位置を一緒に決める。途中の間隔とペースの効果は表示用の仮定。
const PACE = ["スロー", "平均", "ハイ"];
const mix = (a, b, t) => a + (b - a) * t;
function randomStream(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state + 0.5) / 4294967296;
  };
}
function choose(weights, u) {
  let rest = u * weights.reduce((sum, p) => sum + p, 0);
  for (let i = 0; i < weights.length; i++) {
    rest -= weights[i];
    if (rest < 0) return i;
  }
  return weights.length - 1;
}
function scenario(race, seed, paceChoice, leaderChoice) {
  const rand = randomStream(seed);
  const horses = race.horses;
  const n = horses.length;
  // 条件を固定した場合も同じ数だけ乱数を使い、比較時に各馬の調子をそろえる。
  const autoPace = choose(race.pace, rand());
  const pace = paceChoice < 0 ? autoPace : paceChoice;
  const autoLeader = horses[choose(horses.map(h => h.leader), rand())].no;
  const leader = leaderChoice || autoLeader;
  const runners = horses.map(h => {
    // 先団の確率には先頭も入っている。残りの馬は先頭分を引いてから位置を抽選。
    const group = choose([Math.max(0, h.front - h.leader), h.middle, h.back], rand());
    const drawnEarly = group + rand();
    const early = h.no === leader ? -1 : drawnEarly;
    const turnNoise = (rand() + rand() - 1) * 0.28;
    const form = -Math.log(-Math.log(rand()));
    return {h, early, turnNoise, form};
  });
  function rankBy(key, name) {
    runners.sort((a, b) => a[key] - b[key] || a.h.no - b.h.no);
    runners.forEach((r, i) => { r[name] = i; });
  }
  rankBy("early", "startRank");
  for (const r of runners) {
    const position = r.startRank / (n - 1);
    // 速い展開で前を追うほど、後半の余力が少なくなるという仮説を比較する。
    const load = (pace - 1) * (0.5 - position);
    r.turn = mix(r.h.corner4, position, 0.38) + r.turnNoise + 0.17 * load;
    r.mid = mix(position, r.turn, 0.36);
    r.load = load;
  }
  rankBy("mid", "midRank");
  rankBy("turn", "turnRank");
  for (const r of runners) {
    // 基準は既存モデルの勝率。確率の再推定ではなく、一例の着順を作るためのスコア。
    const burst = 0.5 - r.h.closing;
    const front = 0.5 - r.turnRank / (n - 1);
    r.finish = -(Math.log(Math.max(1e-8, r.h.win)) + r.form
                 + 0.52 * burst + 0.48 * front - 1.28 * r.load);
  }
  rankBy("finish", "finishRank");
  const distance = race.distance;
  const early = Math.min(distance * 0.38, distance % 200 ? distance % 200 + 400 : 600);
  const turn = distance - race.straight;
  const points = [0, early, mix(early, turn, 0.50), turn, distance];
  let gap = 0;
  for (const r of runners) {
    if (r.finishRank) gap += 0.35 + 1.95 * rand();
    // 順位を模式図上の距離差に変換。短い区間にも収まるよう上限を設ける。
    const spread = (1.25 + pace * 0.66) * Math.min(1, distance / 1600);
    r.gaps = [0, r.startRank * spread, r.midRank * spread * 1.07,
              r.turnRank * (1.2 + 0.3 * pace), gap];
  }
  return {pace, leader, runners, points};
}
function positions(run, meters) {
  const p = run.points;
  let i = 0;
  while (i < p.length - 2 && p[i + 1] < meters) i++;
  const fraction = Math.min(1, Math.max(0, (meters - p[i]) / (p[i + 1] - p[i])));
  const t = fraction * fraction * (3 - 2 * fraction);
  const result = run.runners.map(r => ({...r, gap: mix(r.gaps[i], r.gaps[i + 1], t)}));
  // 首位が交替する瞬間もシークバーは先頭の通過距離に合わせる。
  result.sort((a, b) => a.gap - b.gap || a.h.no - b.h.no);
  const first = result[0].gap;
  for (const r of result) r.gap -= first;
  return result;
}
