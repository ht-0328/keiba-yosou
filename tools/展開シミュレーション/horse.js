// 左向きの競走馬。鼻先の真下を原点、鼻先から尻までを100とする。
function drawRunner(ctx, x, y, length, phase, silk, number, coatIndex, moving) {
  const ink = "#201b25", white = "#fffdf4";
  const [coat, shade, light, mane] = [
    ["#955135", "#5c2f25", "#c47a47", "#241c20"],
    ["#4c3531", "#32242a", "#82594a", "#201922"],
    ["#bf6431", "#803b24", "#e59452", "#76351e"],
    ["#43414a", "#262431", "#68626c", "#1d1c25"],
    ["#dcd7d0", "#8b8589", "#fffdf2", "#625e64"],
    ["#783927", "#44272a", "#ab6044", "#211c23"],
  ][Math.abs(coatIndex) % 6];
  const paths = drawRunner.paths ??= new Map();
  function paint(d, color, line, width = 1.2) {
    if (!paths.has(d)) paths.set(d, new Path2D(d));
    const p = paths.get(d);
    if (color) { ctx.fillStyle = color; ctx.fill(p); }
    if (line) { ctx.lineWidth = width; ctx.strokeStyle = line; ctx.stroke(p); }
  }

  ctx.save();
  ctx.translate(x, y);
  ctx.scale(length / 100, length / 100);
  ctx.lineCap = ctx.lineJoin = "round";
  const angle = 2 * Math.PI * phase;
  const bob = moving ? 1.8 * Math.sin(2 * angle - 1.1) : 0;
  ctx.fillStyle = "rgba(18,35,23,.24)";
  ctx.beginPath();
  ctx.ellipse(60, 0, 43, 3, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.translate(0, bob);

  // 1完歩を8分割した肘（後肢は膝）、手根（飛節）、蹄の座標。
  // 左右の接地に時間差を設け、着地中の蹄は胴体が上下しても地面に置く。
  const fore = [[35,-29,25,-16,17,0], [38,-28,34,-16,33,0], [42,-28,44,-15,49,0],
    [43,-29,45,-18,59,-9], [40,-31,37,-21,54,-18], [33,-32,24,-24,40,-19],
    [29,-30,17,-21,25,-8], [29,-31,15,-21,5,-8]];
  const hind = [[69,-31,73,-16,58,0], [72,-29,82,-16,74,0], [78,-28,92,-16,90,0],
    [84,-31,99,-20,109,-7], [87,-33,102,-26,116,-19], [82,-32,97,-24,106,-11],
    [73,-31,85,-22,81,-7], [66,-32,73,-21,59,-11]];
  function leg(back, near) {
    const cycle = back ? hind : fore;
    const t = ((phase + (back ? 1 : 0.60) + (near ? 0 : 0.11)) % 1) * cycle.length;
    const i = Math.floor(t), u = t - i;
    const a = cycle[i], b = cycle[(i + 1) % cycle.length];
    const step = near ? 0 : 7;
    const [jointX, jointY, kneeX, kneeY, hoofX, hoofY] = moving
      ? a.map((v, j) => v + u * (b[j] - v))
      : back ? [76,-29,86+step,-17,82+step,0] : [38,-29,33+step,-17,31+step,0];
    const heel = hoofY - bob - 3;
    function bend(x1, y1, x2, y2, radius, endRadius, color) {
      const angle = Math.atan2(y2 - y1, x2 - x1);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x1, y1, radius, angle + Math.PI / 2, angle + 3 * Math.PI / 2);
      ctx.arc(x2, y2, endRadius, angle - Math.PI / 2, angle + Math.PI / 2);
      ctx.fill();
    }
    bend(back ? 88 : 37, -38, jointX, jointY, back ? 9 : 7, back ? 5 : 4, near ? coat : shade);
    bend(jointX, jointY, kneeX, kneeY, back ? 5 : 4, 2, near ? coat : shade);
    bend(kneeX, kneeY, hoofX, heel, 1.9, 1.4, near ? shade : ink);
    if (near && (coatIndex + Number(back)) % 3 === 0) {
      bend((kneeX + hoofX * 2) / 3, (kneeY + 2 * heel) / 3, hoofX, heel, 1.6, 1.5, white);
    }
    ctx.save();
    ctx.translate(hoofX, heel);
    paint("M-1.4 -1L-4 2.2Q-3 3 2 3L1.5 -.5Z", ink);
    ctx.restore();
  }
  leg(true, false);
  leg(false, false);

  // 尾、胴、近い側の脚と肩・臀部の筋肉。
  ctx.save();
  ctx.translate(95, -47);
  ctx.rotate(moving ? 0.15 * Math.sin(angle + 1) : 0.75);
  paint("M0 0C9 -2 14 6 24 3Q20 8 14 7L22 10C12 12 8 5 2 6Z", mane);
  ctx.restore();
  paint("M26 -45Q32 -55 47 -51C65 -47 77 -54 88 -52Q103 -50 99 -34Q96 -26 85 -29C69 -37 66 -22 44 -27Q22 -26 26 -45Z", coat, shade);
  paint("M36 -34Q51 -24 76 -33Q58 -20 36 -29Z", shade);
  leg(true, true);
  leg(false, true);
  paint("M77 -44Q86 -56 96 -44Q86 -48 77 -44M31 -35Q30 -46 43 -46Q34 -42 31 -35", light);

  // 首の付け根を軸に頭を振る。額の白斑、鼻革、手綱は首と一緒に動く。
  ctx.save();
  ctx.translate(35, -47);
  ctx.rotate(moving ? 0.055 * Math.sin(angle) : 0.12);
  ctx.translate(-35, 47);
  paint("M13 -59Q20 -65 36 -55L45 -52L40 -49L25 -53Z", mane);
  paint("M43 -50C33 -53 22 -64 14 -59L11 -64L10 -57L1 -44Q-2 -39 4 -38L15 -44Q21 -47 20 -51Q27 -34 35 -32", coat);
  paint("M13 -57L8 -46L2 -42L10 -56Z", coatIndex % 2 ? light : white);
  paint("M1 -44L7 -43L5 -38Q-2 -37 1 -44", shade);
  paint("M12 -54a1.6 1.6 0 1 0 .1 0", ink);
  paint("M16 -58L8 -43L4 -47M7 -43Q12 -39 30 -50", null, ink, 1.4);
  paint("M8 -44L4 -47", null, white, 1.2);
  ctx.restore();

  // 白いゼッケンと、前傾した騎手。上体の揺れを鞍より小さくする。
  paint("M47 -51H77L80 -33Q80 -31 77 -31H47Z", white, ink);
  paint("M42 -52Q54 -56 74 -52L77 -48H45Z", ink);
  ctx.fillStyle = "#161924";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "900 15px Arial, sans-serif";
  ctx.fillText(String(number), 68, -39, 20);
  paint("M63 -63Q76 -59 65 -54L50 -48L44 -52Z", white, ink);
  paint("M45 -53L53 -51L58 -39L53 -36L46 -36L48 -40L53 -41Z", ink);
  ctx.save();
  ctx.translate(0, -0.6 * bob);
  paint("M37 -66Q49 -74 69 -62L62 -55L41 -58Z", silk, ink);
  paint("M48 -65L45 -54L29 -48L27 -51L39 -58L41 -64", silk, ink);
  paint("M35 -55L38 -51M53 -67L49 -58", null, white, 2.5);
  paint("M26 -52L31 -52L32 -48L27 -47Z", ink);
  paint("M28 -70L39 -71L41 -65L33 -60Z", "#e6a679", ink);
  paint("M25 -70H29Q31 -80 40 -76Q44 -74 43 -68Z", silk, ink);
  paint("M29 -69L40 -68L32 -65Z", ink);
  ctx.restore();
  ctx.restore();
}
