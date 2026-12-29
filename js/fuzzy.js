/* A small Takagi-Sugeno controller flying a ship. Written for this site:
   it illustrates the technique and is not the XFC competition agent. */
(() => {
  const root = document.querySelector("[data-fuzzy]");
  if (!root) return;

  const W = 640, H = 360;
  const canvas = root.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const css = getComputedStyle(document.documentElement);
  const color = (n) => css.getPropertyValue("--" + n).trim();
  const C = { near: color("near"), mid: color("mid"), far: color("far"), ink: color("fig-ink"), muted: color("fig-muted") };

  /* Membership functions and rules */
  const gauss = (x, c, s) => Math.exp(-0.5 * ((x - c) / s) ** 2);
  const GAP = { min: 0, max: 300, sets: { near: [0, 45], mid: [130, 45], far: [290, 70] } };
  const SPEED = { min: -80, max: 120, sets: { passing: [-45, 40], closing: [75, 40] } };
  const RULES = [
    ["near", "closing", -1.0], ["near", "passing", -0.5],
    ["mid", "closing", -0.6], ["mid", "passing", 0.0],
    ["far", "closing", 0.0], ["far", "passing", 0.35],
  ];
  function infer(gap, speed) {
    const g = Math.min(Math.max(gap, GAP.min), GAP.max);
    const v = Math.min(Math.max(speed, SPEED.min), SPEED.max);
    const w = RULES.map(([a, b]) => gauss(g, ...GAP.sets[a]) * gauss(v, ...SPEED.sets[b]));
    const total = w.reduce((s, x) => s + x, 1e-6);
    return { g, v, w: w.map((x) => x / total), thrust: w.reduce((s, x, i) => s + x * RULES[i][2], 0) / total };
  }

  /* World */
  const rand = (a, b) => a + Math.random() * (b - a);
  const wrap = (d, size) => d - size * Math.round(d / size);
  const turnTo = (a) => Math.atan2(Math.sin(a), Math.cos(a));
  let ship, rocks, shots, cooldown, last;
  function spawn() {
    const side = Math.random() < 0.5;
    const a = rand(0, Math.PI * 2), s = rand(25, 60);
    return { x: side ? 0 : rand(0, W), y: side ? rand(0, H) : 0, vx: Math.cos(a) * s, vy: Math.sin(a) * s, r: rand(16, 27) };
  }
  function reset() {
    ship = { x: W / 2, y: H / 2, vx: 0, vy: 0, a: 0, safe: 1.5 };
    rocks = Array.from({ length: 6 }, spawn);
    shots = [];
    cooldown = 0;
  }

  function step(dt) {
    let threat = null;
    for (const r of rocks) {
      const dx = wrap(r.x - ship.x, W), dy = wrap(r.y - ship.y, H), d = Math.hypot(dx, dy) || 1;
      const speed = -((r.vx - ship.vx) * dx + (r.vy - ship.vy) * dy) / d;
      const gap = Math.max(0, d - r.r - 9);
      const score = gap - 0.8 * speed;
      if (!threat || score < threat.score) threat = { r, dx, dy, d, gap, speed, score };
    }
    const out = infer(threat.gap, threat.speed);

    /* Aim where the rock will be, then let the rules choose thrust */
    const t = threat.d / 420;
    const aim = Math.atan2(threat.dy + threat.r.vy * t, threat.dx + threat.r.vx * t);
    const err = turnTo(aim - ship.a);
    ship.a += Math.max(-4.5 * dt, Math.min(4.5 * dt, err));
    ship.vx += Math.cos(ship.a) * out.thrust * 260 * dt;
    ship.vy += Math.sin(ship.a) * out.thrust * 260 * dt;
    const drag = Math.exp(-1.3 * dt);
    ship.vx *= drag; ship.vy *= drag;
    ship.x = (ship.x + ship.vx * dt + W) % W;
    ship.y = (ship.y + ship.vy * dt + H) % H;
    ship.safe -= dt;

    cooldown -= dt;
    if (cooldown <= 0 && Math.abs(err) < 0.07 && threat.gap < 230) {
      shots.push({ x: ship.x, y: ship.y, vx: Math.cos(ship.a) * 420, vy: Math.sin(ship.a) * 420, life: 0.75 });
      cooldown = 0.4;
    }
    for (const s of shots) { s.x += s.vx * dt; s.y += s.vy * dt; s.life -= dt; }
    const born = [];
    for (const r of rocks) {
      r.x = (r.x + r.vx * dt + W) % W;
      r.y = (r.y + r.vy * dt + H) % H;
      for (const s of shots) {
        if (s.life > 0 && Math.hypot(wrap(s.x - r.x, W), wrap(s.y - r.y, H)) < r.r + 2) {
          s.life = 0; r.dead = true;
          if (r.r > 15) for (const k of [-1, 1]) born.push({ x: r.x, y: r.y, vx: r.vx - k * r.vy * 0.7, vy: r.vy + k * r.vx * 0.7, r: r.r * 0.58 });
          break;
        }
      }
    }
    rocks = rocks.filter((r) => !r.dead).concat(born);
    shots = shots.filter((s) => s.life > 0);
    while (rocks.length < 6) rocks.push(spawn());
    if (ship.safe < 0 && rocks.some((r) => Math.hypot(wrap(r.x - ship.x, W), wrap(r.y - ship.y, H)) < r.r + 6)) {
      Object.assign(ship, { x: W / 2, y: H / 2, vx: 0, vy: 0, safe: 1.5 });
    }
    last = { ...out, threat };
  }

  /* Drawing */
  function mix() {
    const g = last.w;
    const s = { near: g[0] + g[1], mid: g[2] + g[3], far: g[4] + g[5] };
    return C[Object.keys(s).reduce((a, b) => (s[b] > s[a] ? b : a))];
  }
  function draw() {
    const scale = canvas.width / W;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const { threat } = last, hot = mix();
    ctx.lineWidth = 1.5;
    for (const r of rocks) {
      ctx.strokeStyle = r === threat.r ? hot : C.muted;
      ctx.globalAlpha = r === threat.r ? 1 : 0.6;
      ctx.beginPath(); ctx.arc(r.x, r.y, r.r, 0, 7); ctx.stroke();
    }
    ctx.globalAlpha = 0.75;
    ctx.strokeStyle = hot;
    ctx.setLineDash([3, 5]);
    ctx.beginPath(); ctx.moveTo(ship.x, ship.y); ctx.lineTo(ship.x + threat.dx, ship.y + threat.dy); ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    ctx.fillStyle = C.ink;
    for (const s of shots) { ctx.beginPath(); ctx.arc(s.x, s.y, 2, 0, 7); ctx.fill(); }
    ctx.save();
    ctx.translate(ship.x, ship.y); ctx.rotate(ship.a);
    if (Math.abs(last.thrust) > 0.05) {
      const back = last.thrust > 0 ? -9 : 13;
      ctx.strokeStyle = hot; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(back, 0); ctx.lineTo(back - last.thrust * 18, 0); ctx.stroke();
    }
    ctx.beginPath(); ctx.moveTo(12, 0); ctx.lineTo(-8, 7.5); ctx.lineTo(-4, 0); ctx.lineTo(-8, -7.5); ctx.closePath(); ctx.fill();
    ctx.restore();
    readout();
  }

  const PW = 280, PH = 70;
  function plot(sel, def, tints) {
    const host = root.querySelector(sel);
    const X = (x) => ((x - def.min) / (def.max - def.min)) * PW;
    let svg = `<svg viewBox="0 0 ${PW} ${PH + 20}" aria-hidden="true"><path d="M0 ${PH}H${PW}" stroke="${color("fig-line")}"/>`;
    for (const [name, [c, s]] of Object.entries(def.sets)) {
      let d = "";
      for (let i = 0; i <= 70; i++) {
        const x = def.min + ((def.max - def.min) * i) / 70;
        d += `${i ? "L" : "M"}${X(x).toFixed(1)} ${(PH - gauss(x, c, s) * (PH - 6)).toFixed(1)}`;
      }
      const lx = Math.min(Math.max(X(c), 0), PW);
      const anchor = lx < 20 ? "start" : lx > PW - 30 ? "end" : "middle";
      svg += `<path d="${d}L${PW} ${PH}L0 ${PH}Z" fill="${tints[name]}" fill-opacity=".14"/><path d="${d}" fill="none" stroke="${tints[name]}" stroke-width="2"/>`;
      svg += `<text x="${lx}" y="${PH + 16}" fill="${tints[name]}" font-size="13" text-anchor="${anchor}">${name}</text>`;
    }
    svg += `<line data-mark y1="0" y2="${PH}" stroke="${C.ink}" stroke-width="1.5"/></svg>`;
    host.insertAdjacentHTML("beforeend", svg);
    const mark = host.querySelector("[data-mark]");
    return (x) => { mark.setAttribute("x1", X(x)); mark.setAttribute("x2", X(x)); };
  }
  const markGap = plot("[data-gap]", GAP, C);
  const markSpeed = plot("[data-speed]", SPEED, { passing: C.muted, closing: C.ink });
  const list = root.querySelector(".rules");
  const say = (t) => (t <= -0.3 ? "back away" : t >= 0.3 ? "approach" : "hold");
  list.innerHTML = RULES.map(([a, b, t]) => `<li><span>${a} and ${b}: ${say(t)}</span><span class="bar"><i style="--c:var(--${a})"></i></span></li>`).join("");
  const bars = [...list.querySelectorAll("i")];
  const outGap = root.querySelector("[data-gap] output"), outSpeed = root.querySelector("[data-speed] output");
  function readout() {
    markGap(last.g); markSpeed(last.v);
    bars.forEach((b, i) => b.style.setProperty("--v", last.w[i].toFixed(3)));
    outGap.textContent = `${Math.round(last.g)} px`;
    outSpeed.textContent = `${Math.round(last.v)} px/s`;
  }

  /* Loop: pausable, stops off screen, starts paused for reduced motion */
  const button = root.querySelector("button");
  let running = !matchMedia("(prefers-reduced-motion: reduce)").matches, visible = true, frame = 0, prev = 0;
  function tick(now) {
    frame = 0;
    if (!running || !visible) return;
    step(Math.min((now - prev) / 1000, 0.033));
    prev = now;
    draw();
    frame = requestAnimationFrame(tick);
  }
  function kick() {
    button.textContent = running ? "Pause" : "Play";
    if (running && visible && !frame) { prev = performance.now(); frame = requestAnimationFrame(tick); }
  }
  button.addEventListener("click", () => { running = !running; kick(); });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; kick(); }).observe(root);
  new ResizeObserver(() => {
    const w = Math.round(canvas.clientWidth * Math.min(devicePixelRatio || 1, 2));
    if (w && w !== canvas.width) { canvas.width = w; canvas.height = Math.round((w * H) / W); draw(); }
  }).observe(canvas);

  reset();
  for (let i = 0; i < 90; i++) step(0.03);
  draw();
  kick();
})();
