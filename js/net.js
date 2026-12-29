/* A 2-8-8-1 network trained in the browser with hand-written backprop:
   He/Xavier init, binary cross-entropy, mini-batch SGD with momentum. */
(() => {
  const root = document.querySelector("[data-net]");
  if (!root) return;
  const canvas = root.querySelector("canvas"), ctx = canvas.getContext("2d");
  const css = getComputedStyle(document.documentElement);
  const color = (n) => css.getPropertyValue("--" + n).trim();
  const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const A = rgb(color("near")), B = rgb(color("far")), BASE = rgb(color("fig"));
  const MAX = 400, LR = 0.03, MOMENTUM = 0.9, BATCH = 32;

  const noise = (s) => (Math.random() + Math.random() + Math.random() - 1.5) * s;
  const DATA = {
    moons: (i) => {
      const y = i % 2, t = Math.random() * Math.PI;
      return y ? [0.27 + 0.52 * Math.cos(t) + noise(0.12), 0.18 - 0.6 * Math.sin(t) + noise(0.12), 1]
               : [-0.27 + 0.52 * Math.cos(t) + noise(0.12), -0.18 + 0.6 * Math.sin(t) + noise(0.12), 0];
    },
    rings: (i) => {
      const y = i % 2, t = Math.random() * Math.PI * 2, r = (y ? 0.28 : 0.75) + noise(0.14);
      return [r * Math.cos(t), r * Math.sin(t), y];
    },
    xor: (i) => {
      const a = i & 1, b = (i >> 1) & 1, p = (s) => (s ? 1 : -1) * (0.12 + Math.random() * 0.7);
      return [p(a), p(b), a ^ b];
    },
  };

  let layers, points, epoch, losses;
  function dense(nIn, nOut, relu) {
    const lim = Math.sqrt(6 / (relu ? nIn : nIn + nOut));
    const n = nIn * nOut;
    return {
      nIn, nOut, relu,
      W: Float64Array.from({ length: n }, () => (Math.random() * 2 - 1) * lim), b: new Float64Array(nOut),
      vW: new Float64Array(n), vb: new Float64Array(nOut), dW: new Float64Array(n), db: new Float64Array(nOut),
    };
  }
  function forward(x) {
    for (const l of layers) {
      const out = new Float64Array(l.nOut);
      for (let j = 0; j < l.nOut; j++) {
        let z = l.b[j];
        for (let i = 0; i < l.nIn; i++) z += x[i] * l.W[i * l.nOut + j];
        out[j] = l.relu ? Math.max(0, z) : 1 / (1 + Math.exp(-z));
      }
      l.x = x; l.out = out; x = out;
    }
    return x[0];
  }
  function backward(p, y) {
    let grad = null;
    for (let k = layers.length - 1; k >= 0; k--) {
      const l = layers[k], below = new Float64Array(l.nIn);
      for (let j = 0; j < l.nOut; j++) {
        /* Sigmoid with cross-entropy simplifies to p - y */
        const d = grad ? (l.out[j] > 0 ? grad[j] : 0) : p - y;
        l.db[j] += d;
        for (let i = 0; i < l.nIn; i++) {
          l.dW[i * l.nOut + j] += d * l.x[i];
          below[i] += d * l.W[i * l.nOut + j];
        }
      }
      grad = below;
    }
  }
  function update(size) {
    for (const l of layers) for (const [w, v, d] of [[l.W, l.vW, l.dW], [l.b, l.vb, l.db]])
      for (let i = 0; i < w.length; i++) { v[i] = MOMENTUM * v[i] - (LR * d[i]) / size; w[i] += v[i]; d[i] = 0; }
  }
  function train() {
    for (let i = points.length - 1; i > 0; i--) { const j = (Math.random() * (i + 1)) | 0; [points[i], points[j]] = [points[j], points[i]]; }
    let loss = 0;
    for (let s = 0; s < points.length; s += BATCH) {
      const batch = points.slice(s, s + BATCH);
      for (const [a, b, y] of batch) {
        const p = forward([a, b]);
        const q = Math.min(Math.max(p, 1e-9), 1 - 1e-9);
        loss -= y ? Math.log(q) : Math.log(1 - q);
        backward(p, y);
      }
      update(batch.length);
    }
    losses.push(loss / points.length);
    epoch++;
  }

  const N = 48, tile = document.createElement("canvas");
  tile.width = tile.height = N;
  const line = root.querySelector("[data-loss]"), status = root.querySelector("[data-status]");
  function draw() {
    const g = tile.getContext("2d"), img = g.createImageData(N, N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const p = forward([((c + 0.5) / N) * 2 - 1, 1 - ((r + 0.5) / N) * 2]);
      const m = Math.abs(p - 0.5) * 1.1, to = p > 0.5 ? A : B, i = (r * N + c) * 4;
      for (let k = 0; k < 3; k++) img.data[i + k] = BASE[k] + (to[k] - BASE[k]) * m;
      img.data[i + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    const S = canvas.width;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(tile, 0, 0, S, S);
    ctx.lineWidth = S / 400;
    ctx.strokeStyle = color("fig");
    for (const [x, y, c] of points) {
      const px = ((x + 1) / 2) * S, py = ((1 - y) / 2) * S, q = S / 90;
      ctx.fillStyle = color(c ? "near" : "far");
      ctx.beginPath();
      c ? ctx.arc(px, py, q, 0, 7) : ctx.rect(px - q * 0.9, py - q * 0.9, q * 1.8, q * 1.8);
      ctx.fill(); ctx.stroke();
    }
    line.setAttribute("d", losses.map((v, i) => `${i ? "L" : "M"}${((i / MAX) * 280).toFixed(1)} ${(100 - Math.min(v / 0.8, 1) * 96).toFixed(1)}`).join(""));
    status.textContent = losses.length ? `Epoch ${epoch} of ${MAX}, loss ${losses[losses.length - 1].toFixed(3)}` : "Not trained yet";
  }

  const go = root.querySelector("[data-go]"), again = root.querySelector("[data-reset]"), pick = root.querySelector("select");
  let running = false;
  const label = () => { go.textContent = running ? "Pause" : epoch >= MAX ? "Train again" : "Train"; };
  function reset() {
    layers = [dense(2, 8, true), dense(8, 8, true), dense(8, 1, false)];
    epoch = 0; losses = [];
  }
  const fresh = () => { points = Array.from({ length: 240 }, (_, i) => DATA[pick.value](i)); running = false; reset(); draw(); label(); };
  function loop() {
    if (!running) return;
    for (let i = 0; i < 2 && epoch < MAX; i++) train();
    draw();
    if (epoch >= MAX) { running = false; label(); return; }
    requestAnimationFrame(loop);
  }
  go.addEventListener("click", () => {
    if (!running && epoch >= MAX) reset();
    running = !running; label();
    if (running) requestAnimationFrame(loop);
  });
  again.addEventListener("click", () => { running = false; reset(); draw(); label(); });
  pick.addEventListener("change", fresh);
  new ResizeObserver(() => {
    const w = Math.round(canvas.clientWidth * Math.min(devicePixelRatio || 1, 2));
    if (w && w !== canvas.width) { canvas.width = canvas.height = w; draw(); }
  }).observe(canvas);
  fresh();
})();
