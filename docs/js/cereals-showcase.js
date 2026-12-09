/* Cereals Editorial Showcase — interactive stepping video players, tabbed concept explorer,
   pipelined 3x3 Small Cereals simulator, PPA toy, and interactive benchmark SVG charts.
   Zero external dependencies; runs only when showcase elements exist on the page. */
(function () {
  "use strict";

  const C = {
    fg: "#0D0F12",
    muted: "#333842",
    faint: "#4A505C",
    rule: "#D8DCE2",
    grid: "#E6E9EE",
    panel: "#F7F8FA",
    blue: "#1D4E89",      /* Primary academic accent (45 nm / links) */
    orange: "#C8641B",    /* Secondary academic accent (FPGA) */
    teal: "#1D4E89",
    purple: "#5B4B8A",
    gold: "#B2841D",
    rose: "#C8641B",
    green: "#2F6F4E",
    slate: "#646A73",
    border: "#B0B6BF",
    zero: "#EFF1F4",
  };
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function svgTxt(parent, x, y, s, attrs) {
    const t = svgEl("text", Object.assign({ x, y, "font-size": 12, fill: C.fg }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }
  function svgTip(node, s) {
    svgEl("title", {}, node).textContent = s;
  }

  function hidpi(cv, minRatio = 1) {
    const w = cv.width;
    const h = cv.height;
    const r = Math.max(minRatio, Math.min(window.devicePixelRatio || 1, 2));
    cv.width = w * r;
    cv.height = h * r;
    cv.style.width = w + "px";
    cv.style.aspectRatio = w + " / " + h;
    const ctx = cv.getContext("2d");
    ctx.scale(r, r);
    return { ctx, w, h };
  }
  function grey(v) {
    v = Math.max(0, Math.min(255, Math.round(v)));
    return `rgb(${v},${v},${v})`;
  }
  function signedColour(v, scale) {
    const t = Math.max(-1, Math.min(1, v / scale));
    if (t >= 0) return `rgb(${Math.round(250 - 50 * t)},${Math.round(251 - 151 * t)},${Math.round(252 - 222 * t)})`;
    return `rgb(${Math.round(250 + 216 * t)},${Math.round(251 + 149 * t)},${Math.round(252 + 76 * t)})`;
  }
  function cellAt(cv, ev, n) {
    const r = cv.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(n - 1, Math.floor(((ev.clientX - r.left) / r.width) * n))),
      y: Math.max(0, Math.min(n - 1, Math.floor(((ev.clientY - r.top) / r.height) * n))),
    };
  }

  /* ================================================================== 1. Stepping Video Players */
  function initPlayers() {
    const FPS = 30;
    const fmtT = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
    document.querySelectorAll("figure.cs-player").forEach((fig) => {
      if (fig.dataset.csReady) return;
      fig.dataset.csReady = "1";
      const v = fig.querySelector("video");
      if (!v) return;
      const chapters = fig.dataset.chapters ? JSON.parse(fig.dataset.chapters) : [];
      v.removeAttribute("controls");
      const bar = document.createElement("div");
      bar.className = "cs-pbar";
      bar.innerHTML =
        (chapters.length ? `<button type="button" data-a="prev" title="Previous step (Page Up)">⏮ step</button>` : "") +
        `<button type="button" data-a="fb" title="Back one frame (,)">‹</button>` +
        `<button type="button" class="primary" data-a="play" title="Play or pause (space)">Play</button>` +
        `<button type="button" data-a="ff" title="Forward one frame (.)">›</button>` +
        (chapters.length ? `<button type="button" data-a="next" title="Next step (Page Down)">step ⏭</button>` : "") +
        `<input type="range" min="0" max="1000" value="0" aria-label="Position in animation">` +
        `<span class="ptime">0:00</span>` +
        `<select aria-label="Playback speed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>`;
      v.after(bar);

      let list = null;
      if (chapters.length) {
        list = document.createElement("ol");
        list.className = "cs-psteps";
        list.innerHTML = chapters
          .map((c, i) => `<li><button type="button" data-i="${i}"><span class="k">${i + 1}</span>${c.label}</button></li>`)
          .join("");
        bar.after(list);
      }

      const play = bar.querySelector('[data-a="play"]');
      const range = bar.querySelector("input");
      const time = bar.querySelector(".ptime");
      const speed = bar.querySelector("select");
      const cur = () => {
        let i = -1;
        chapters.forEach((c, k) => { if (v.currentTime + 0.02 >= c.t) i = k; });
        return i;
      };
      const seek = (t) => { v.currentTime = Math.max(0, Math.min((v.duration || 1e9) - 0.01, t)); };
      const OFF = Math.max(1.5 / FPS, +(fig.dataset.stepOffset || 0));
      const goStep = (i) => {
        if (i < 0) return seek(0);
        const end = i + 1 < chapters.length ? chapters[i + 1].t : (v.duration || chapters[i].t + 2 * OFF);
        seek(chapters[i].t + Math.min(OFF, (end - chapters[i].t) / 2));
      };
      function sync() {
        play.textContent = v.paused ? "Play" : "Pause";
        if (v.duration) range.value = Math.round((v.currentTime / v.duration) * 1000);
        time.textContent = fmtT(v.currentTime) + (v.duration ? " / " + fmtT(v.duration) : "");
        if (list) {
          const i = cur();
          list.querySelectorAll("button").forEach((b, k) => b.classList.toggle("on", k === i));
        }
      }
      function act(a) {
        fig.dataset.user = "1";
        if (a === "play") {
          if (v.paused) { v.preload = "auto"; v.play().catch(() => {}); }
          else v.pause();
        } else if (a === "fb" || a === "ff") {
          v.pause();
          seek(v.currentTime + (a === "ff" ? 1 : -1) / FPS);
        } else if (a === "prev" || a === "next") {
          v.pause();
          const i = cur();
          const t = v.currentTime;
          if (a === "next") {
            const n = chapters.findIndex((c) => c.t > t + 0.1);
            if (n >= 0) goStep(n);
          } else {
            const back = i >= 0 && t - chapters[i].t > 0.6 ? i : i - 1;
            goStep(back);
          }
        }
        sync();
      }
      bar.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) act(b.dataset.a); });
      if (list) {
        list.addEventListener("click", (e) => {
          const b = e.target.closest("button");
          if (!b) return;
          fig.dataset.user = "1";
          v.pause();
          v.preload = "auto";
          goStep(+b.dataset.i);
          sync();
        });
      }
      range.addEventListener("input", () => {
        fig.dataset.user = "1";
        v.preload = "auto";
        if (v.duration) seek((range.value / 1000) * v.duration);
      });
      speed.addEventListener("change", () => { v.playbackRate = +speed.value; });
      v.addEventListener("click", () => act("play"));
      fig.tabIndex = -1;
      fig.addEventListener("keydown", (e) => {
        if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
        const a = { " ": "play", ",": "fb", ".": "ff", PageUp: "prev", PageDown: "next" }[e.key];
        if (a && (chapters.length || (a !== "prev" && a !== "next"))) { e.preventDefault(); act(a); }
      });
      ["timeupdate", "play", "pause", "loadedmetadata", "seeked"].forEach((ev) => v.addEventListener(ev, sync));
      sync();
    });

    if ("IntersectionObserver" in window && !reduced) {
      const io = new IntersectionObserver(
        (entries) =>
          entries.forEach((e) => {
            const v = e.target;
            const fig = v.closest("figure");
            const pane = v.closest(".cs-ws__pane");
            if (!fig || fig.classList.contains("is-hidden") || (pane && pane.classList.contains("is-hidden")) || fig.dataset.user) return;
            if (e.isIntersecting) { v.preload = "auto"; v.play().catch(() => {}); }
            else v.pause();
          }),
        { threshold: 0.35 }
      );
      document.querySelectorAll("figure.cs-player video[data-auto]").forEach((v) => io.observe(v));
    }
  }

  /* ================================================================== 2. Concept Explorer Tabs */
  function initConceptExplorer() {
    const root = $("cs-explorer");
    if (!root || root.dataset.csReady) return;
    root.dataset.csReady = "1";
    const tabs = Array.from(root.querySelectorAll(".cs-explorer__tab"));
    const figs = Array.from(root.querySelectorAll(".cs-explorer__stage figure"));

    function select(name, autoplay) {
      tabs.forEach((t) => {
        const active = t.dataset.concept === name;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", String(active));
      });
      figs.forEach((f) => {
        const active = f.dataset.concept === name;
        f.classList.toggle("is-hidden", !active);
        const v = f.querySelector("video");
        if (!v) return;
        if (!active) {
          v.pause();
        } else if (autoplay && !reduced) {
          v.preload = "auto";
          v.currentTime = 0;
          v.play().catch(() => {});
        }
      });
    }
    tabs.forEach((t) => t.addEventListener("click", () => select(t.dataset.concept, true)));
  }

  /* ================================================================== 2b. Single-Panel Workload Switcher */
  function initWorkloadSwitcher() {
    const root = $("cs-ws");
    if (!root || root.dataset.csReady) return;
    root.dataset.csReady = "1";
    const tabs = Array.from(root.querySelectorAll(".cs-ws__btn"));
    const panes = Array.from(root.querySelectorAll(".cs-ws__pane"));

    function select(wl, autoplay) {
      tabs.forEach((b) => {
        const active = b.dataset.wl === wl;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      panes.forEach((p) => {
        const active = p.dataset.wl === wl;
        p.classList.toggle("is-hidden", !active);
        const v = p.querySelector("video");
        if (!v) return;
        if (!active) {
          v.pause();
        } else if (autoplay && !reduced) {
          v.preload = "auto";
          v.currentTime = 0;
          v.play().catch(() => {});
        }
      });
    }
    tabs.forEach((b) => b.addEventListener("click", () => select(b.dataset.wl, true)));
  }

  /* ================================================================== 3. Main Figure: Edge Scatter + In-Sensor Chips */
  function initHeroScatter() {
    const svg = $("cs-teaser-svg");
    if (!svg || svg.dataset.csReady) return;
    svg.dataset.csReady = "1";
    const seg = $("cs-teaser-mode");
    const cap = $("cs-teaser-cap");

    // Exact geometric means over the 6 core workloads (A53 x4 = 1.0), 375 MHz 45 nm system with host + sensor
    const PTS = [
      { n: "A53 ×4",        s: 1.000, ei: 1.000, et: 1.000, k: "b", dxi: 9,  dyi: 14, dxt: -10, dyt: 16, at: "end" },
      { n: "Nano 5 W",      s: 1.480, ei: 1.213, et: 0.617, k: "b", dxi: 9,  dyi: 14, dxt: 9,   dyt: 14 },
      { n: "Nano 10 W",     s: 2.121, ei: 1.711, et: 0.633, k: "b", dxi: -8, dyi: -10, ai: "end", dxt: 9, dyt: 4 },
      { n: "Orin 15 W",     s: 4.099, ei: 0.647, et: 0.455, k: "b", dxi: 10, dyi: 4,  dxt: 10,  dyt: 4 },
      { n: "Cereals (FPGA)",s: 2.609, ei: 0.930, et: 0.506, k: "f", dxi: 11, dyi: 4,  dxt: 11,  dyt: 4 },
      { n: "Cereals 45 nm*",s: 4.777, ei: 0.255, et: 0.067, k: "a", dxi: 11, dyi: 4,  dxt: 11,  dyt: 4 },
    ];

    function render(mode) {
      svg.innerHTML = "";
      const isIdle = mode === "idle";
      const W = 540, H = 340, m = { l: 50, r: 22, t: 22, b: 48 };
      const xMax = isIdle ? 1.9 : 1.15;
      const X = (v) => m.l + (v / xMax) * (W - m.l - m.r);
      const Y = (v) => H - m.b - (v / 5.7) * (H - m.t - m.b);
      const g = svgEl("g", {}, svg);

      // Subtle neutral "better than A53" quadrant (faster and lower energy)
      svgEl("rect", {
        x: m.l, y: m.t, width: X(1.0) - m.l, height: Y(1.0) - m.t,
        fill: "#F4F7FB",
      }, g);

      for (let v = 0; v <= 5; v++) {
        svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: v === 1 ? "#BFC6D0" : C.grid, "stroke-dasharray": v === 1 ? "4 3" : "" }, g);
        svgTxt(g, m.l - 8, Y(v) + 4, v + "×", { "text-anchor": "end", fill: C.muted, "font-size": 11 });
      }
      const xTicks = isIdle ? [0, 0.5, 1.0, 1.5] : [0, 0.25, 0.5, 0.75, 1.0];
      xTicks.forEach((v) => {
        svgEl("line", { x1: X(v), x2: X(v), y1: m.t, y2: Y(0), stroke: v === 1 ? "#BFC6D0" : C.grid, "stroke-dasharray": v === 1 ? "4 3" : "" }, g);
        svgTxt(g, X(v), Y(0) + 17, v.toFixed(v % 1 === 0 ? 1 : 2) + "×", { "text-anchor": "middle", fill: C.muted, "font-size": 11 });
      });
      svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: C.fg }, g);
      svgEl("line", { x1: m.l, x2: m.l, y1: m.t, y2: Y(0), stroke: C.fg }, g);

      svgTxt(g, (m.l + W - m.r) / 2, H - 8,
        isIdle ? "Normalised energy per output, above idle (A53 ×4 = 1.0, lower is better)"
               : "Normalised total energy per output (A53 ×4 = 1.0, lower is better)",
        { "text-anchor": "middle", "font-size": 11, fill: C.muted });
      const cy0 = (m.t + Y(0)) / 2;
      svgTxt(g, 14, cy0, "Geomean speed-up (higher is better)", {
        "text-anchor": "middle", "font-size": 11, fill: C.muted, transform: `rotate(-90 14 ${cy0})`,
      });

      const defs = svgEl("defs", {}, svg);
      const mk = svgEl("marker", { id: "cs-arr", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
      svgEl("path", { d: "M0 0 L10 5 L0 10 z", fill: C.blue }, mk);
      const ax1 = isIdle ? 0.56 : 0.37, ay1 = 2.65, ax2 = isIdle ? 0.31 : 0.20, ay2 = 3.65;
      svgEl("path", { d: `M${X(ax1)} ${Y(ay1)} L${X(ax2)} ${Y(ay2)}`, stroke: C.blue, "stroke-width": 1.3, fill: "none", "marker-end": "url(#cs-arr)" }, g);
      svgTxt(g, X(ax1) + 4, Y(ay1) + 14, "faster & lower energy", { "text-anchor": "middle", fill: C.blue, "font-size": 10.5, "font-style": "italic" });

      PTS.forEach((p) => {
        const e = isIdle ? p.ei : p.et;
        const cx = X(e), cy = Y(p.s);
        const gg = svgEl("g", { style: "cursor:pointer" }, g);
        if (p.k === "b") {
          svgEl("circle", { cx, cy, r: 5, fill: C.slate, stroke: "#FFFFFF", "stroke-width": 1.5 }, gg);
        } else if (p.k === "f") {
          svgEl("rect", { x: cx - 5.5, y: cy - 5.5, width: 11, height: 11, rx: 1.5, fill: C.orange, stroke: "#FFFFFF", "stroke-width": 1.4 }, gg);
        } else {
          svgEl("circle", { cx, cy, r: 6.5, fill: C.blue, stroke: "#FFFFFF", "stroke-width": 1.6 }, gg);
        }
        const dx = isIdle ? p.dxi : p.dxt;
        const dy = isIdle ? p.dyi : p.dyt;
        const anchor = (isIdle ? p.ai : p.at) || "start";
        svgTxt(gg, cx + dx, cy + dy, p.n, {
          "text-anchor": anchor,
          "font-size": 11.5,
          "font-weight": p.k === "b" ? 500 : 700,
          fill: p.k === "b" ? C.muted : C.fg,
        });
        svgEl("circle", { cx, cy, r: 14, fill: "transparent" }, gg);
        svgTip(gg, `${p.n}: ${p.s.toFixed(2)}× speed-up, ${e.toFixed(2)}× A53 ${isIdle ? "above-idle" : "total"} energy`);
      });

      if (cap) {
        cap.innerHTML = isIdle
          ? "<strong>Panel (a):</strong> 6-workload geometric mean (DIP, PyrLK, GBP-DFF, PixelRNN, fViT-6, fViT-3) normalised to Arm A53 ×4, above-idle energy (KV260 idle = empty PL, charging ~1.1 W static FPGA power to Cereals). <strong>Panel (b):</strong> Speed-up of Cereals over each in-sensor chip on its published/measured workload (log scale; right of 1× = Cereals faster). *45 nm is a post-layout system model at 375 MHz including modelled host and sensor; SCAMP-5/7 (180 nm) and RETINE (130 nm) use older process nodes."
          : "<strong>Panel (a):</strong> Total module supply energy per output (6-workload geometric mean, A53 ×4 = 1.0): even the FPGA prototype uses ~2× less total energy than A53 ×4 and 1.25× less than Nano 10 W. <strong>Panel (b):</strong> Head-to-head speed-up against SCAMP-7, SCAMP-5, CEA RETINE, and Sony IMX500 on matched workloads. *45 nm is a post-layout system model at 375 MHz.";
      }
    }

    if (seg) {
      seg.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        seg.querySelectorAll("button").forEach((x) => x.classList.toggle("is-active", x === b));
        render(b.dataset.mode);
      });
    }
    render("idle");
  }

  /* ================================================================== 3b. Main Figure Panel (b): In-Sensor Chips */
  function initInSensorChart() {
    const svg = $("cs-insensor-svg");
    if (!svg || svg.dataset.csReady) return;
    svg.dataset.csReady = "1";

    // Exact speed-ups from figure_values.csv (baseline_time / cereals_time)
    const ROWS = [
      { chip: "SCAMP-5",    wl: "PixelRNN (16 fr)",     fpga: 56.0 / 0.3108,    p45: 56.0 / 0.1808,    note: "56 ms vs. 0.31 / 0.18 ms" },
      { chip: "CEA RETINE", wl: "LeNet-5 CNN",          fpga: 3774.7 / 64.711,  p45: 3774.7 / 32.777,  note: "3.77 ms vs. 65 / 33 µs" },
      { chip: "Sony IMX500",wl: "PixelRNN (16 fr)",     fpga: 10.484 / 0.3108,  p45: 10.484 / 0.1808,  note: "10.5 ms vs. 0.31 / 0.18 ms (12.4× less energy)" },
      { chip: "SCAMP-5",    wl: "MNIST CNN (2-L)",      fpga: 272.0 / 66.591,   p45: 272.0 / 33.689,   note: "272 µs vs. 67 / 34 µs (10× less energy)" },
      { chip: "SCAMP-7",    wl: "DIP (240² vs 256²)",   fpga: 0.321 / 0.247162, p45: 0.321 / 0.12862,  note: "0.321 ms vs. 0.247 / 0.129 ms" },
      { chip: "Sony IMX500",wl: "MobileNet v1 (CNN)",   fpga: 4.80 / 14.7973,   p45: 4.80 / 9.9705,    note: "4.80 ms (224²) vs. 14.8 / 9.97 ms (160²)" },
    ];

    const W = 540, H = 340, m = { l: 152, r: 58, t: 24, b: 46 };
    const logMin = Math.log10(0.10), logMax = Math.log10(600);
    const X = (v) => m.l + ((Math.log10(v) - logMin) / (logMax - logMin)) * (W - m.l - m.r);
    const plotH = H - m.t - m.b;
    const stepY = plotH / ROWS.length;
    const x1 = X(1);
    const g = svgEl("g", {}, svg);

    // Subtle alternating row bands for clean visual scanning
    ROWS.forEach((_, i) => {
      if (i % 2 === 0) {
        svgEl("rect", { x: m.l, y: m.t + i * stepY, width: W - m.l - m.r, height: stepY, fill: "#FAFBFD" }, g);
      }
      if (i > 0) {
        svgEl("line", { x1: m.l, x2: W - m.r, y1: m.t + i * stepY, y2: m.t + i * stepY, stroke: C.grid, "stroke-width": 1 }, g);
      }
    });

    // Subtle shaded zone left of 1x (baseline faster)
    svgEl("rect", { x: m.l, y: m.t, width: x1 - m.l, height: plotH, fill: "rgba(100,106,115,0.06)" }, g);

    // Directional header above plot area
    svgTxt(g, x1 - 6, m.t - 8, "← baseline faster", { "text-anchor": "end", fill: C.muted, "font-size": 10.5, "font-style": "italic" });
    svgTxt(g, x1 + 6, m.t - 8, "Cereals faster →", { "text-anchor": "start", fill: C.blue, "font-size": 10.5, "font-weight": 600 });

    // Vertical log grid lines
    [0.2, 1, 5, 25, 100, 400].forEach((v) => {
      const x = X(v);
      const isOne = v === 1;
      svgEl("line", {
        x1: x, x2: x, y1: m.t, y2: m.t + plotH,
        stroke: isOne ? C.fg : C.grid,
        "stroke-width": isOne ? 1.4 : 1,
        "stroke-dasharray": isOne ? "4 3" : "",
      }, g);
      svgTxt(g, x, m.t + plotH + 17, v < 1 ? v.toFixed(1) + "×" : v + "×", {
        "text-anchor": "middle", fill: isOne ? C.fg : C.muted, "font-size": 11, "font-weight": isOne ? 700 : 400,
      });
    });

    svgEl("line", { x1: m.l, x2: W - m.r, y1: m.t + plotH, y2: m.t + plotH, stroke: C.fg }, g);
    svgTxt(g, (m.l + W - m.r) / 2, H - 8, "Speed-up over in-sensor baseline (log scale, > 1× = Cereals faster)", {
      "text-anchor": "middle", "font-size": 11.5, fill: C.muted,
    });

    const fmtX = (v) => (v >= 10 ? Math.round(v) + "×" : v >= 1 ? v.toFixed(1) + "×" : v.toFixed(2) + "×");
    const barH = 10;

    ROWS.forEach((r, i) => {
      const cy = m.t + (i + 0.5) * stepY;

      // Left workload/chip label
      svgTxt(g, m.l - 10, cy - 2, r.chip, { "text-anchor": "end", "font-size": 12, "font-weight": 600, fill: C.fg });
      svgTxt(g, m.l - 10, cy + 12, r.wl, { "text-anchor": "end", "font-size": 10.5, fill: C.muted });

      // Top bar: Cereals FPGA (crimson)
      const xf = X(r.fpga);
      const yf = cy - barH - 1.5;
      const gf = svgEl("g", { style: "cursor:pointer" }, g);
      svgEl("rect", {
        x: Math.min(x1, xf), y: yf,
        width: Math.max(2, Math.abs(xf - x1)), height: barH,
        rx: 2, fill: C.orange,
      }, gf);
      svgTxt(gf, r.fpga >= 1 ? xf + 6 : xf - 6, yf + barH - 1.5, fmtX(r.fpga), {
        "text-anchor": r.fpga >= 1 ? "start" : "end",
        "font-size": 11, "font-weight": 600, fill: C.orange,
      });
      svgTip(gf, `Cereals FPGA vs. ${r.chip} (${r.wl}): ${fmtX(r.fpga)} (${r.note})`);

      // Bottom bar: Cereals 45 nm* (navy)
      const xa = X(r.p45);
      const ya = cy + 1.5;
      const ga = svgEl("g", { style: "cursor:pointer" }, g);
      svgEl("rect", {
        x: Math.min(x1, xa), y: ya,
        width: Math.max(2, Math.abs(xa - x1)), height: barH,
        rx: 2, fill: C.blue,
      }, ga);
      svgTxt(ga, r.p45 >= 1 ? xa + 6 : xa - 6, ya + barH - 1.5, fmtX(r.p45), {
        "text-anchor": r.p45 >= 1 ? "start" : "end",
        "font-size": 11, "font-weight": 700, fill: C.blue,
      });
      svgTip(ga, `Cereals 45 nm* vs. ${r.chip} (${r.wl}): ${fmtX(r.p45)} (${r.note})`);
    });
  }

  /* ================================================================== 4. Per-Workload Explorer */
  function initBenchmarkExplorer() {
    const svg = $("cs-bench-svg");
    if (!svg || svg.dataset.csReady) return;
    svg.dataset.csReady = "1";
    const seg = $("cs-bench-mode");
    const tbody = $("cs-bench-tbody");

    // Exact per-workload values (KV260 200 MHz measured; 375 MHz 45 nm system with modelled host + sensor;
    // competing in-sensor chips included where published/measured implementations exist)
    const WL = [
      {
        id: "DIP", size: "240 × 240 frame",
        a53:   { ms: 1.482, mJ: 2.501 },
        n5:    { ms: 0.455, mJ: 1.027 },
        n10:   { ms: 0.335, mJ: 1.392 },
        o15:   { ms: 0.167, mJ: 0.577 },
        scamp: { ms: 0.321, mJ: 0.321, name: "SCAMP-7 (180 nm, 256²)" },
        fpga:  { ms: 0.247, mJ: 0.764 },
        p45:   { ms: 0.129, mJ: 0.244 },
      },
      {
        id: "PyrLK", size: "180² → 60² flow",
        a53:  { ms: 1.815, mJ: 1.879 },
        n5:   { ms: 1.211, mJ: 2.155 },
        n10:  { ms: 0.879, mJ: 2.995 },
        o15:  { ms: 0.421, mJ: 1.291 },
        fpga: { ms: 0.526, mJ: 1.411 },
        p45:  { ms: 0.285, mJ: 0.294 },
        compNote: "new on PPA",
      },
      {
        id: "GBP-DFF", size: "32 × 120² depth",
        a53:  { ms: 5.281, mJ: 6.617 },
        n5:   { ms: 1.950, mJ: 4.633 },
        n10:  { ms: 1.388, mJ: 6.432 },
        o15:  { ms: 0.832, mJ: 2.453 },
        fpga: { ms: 1.519, mJ: 4.655 },
        p45:  { ms: 0.806, mJ: 1.575 },
        compNote: "new on PPA",
      },
      {
        id: "PixelRNN", size: "16 × 64² seq",
        a53:   { ms: 0.482, mJ: 0.473 },
        n5:    { ms: 0.783, mJ: 1.197 },
        n10:   { ms: 0.531, mJ: 1.723 },
        o15:   { ms: 0.371, mJ: 0.955 },
        scamp: { ms: 56.0,  mJ: 28.0,  name: "SCAMP-5 (180 nm)" },
        imx:   { ms: 10.484, mJ: 8.90, name: "Sony IMX500 (measured)" },
        fpga:  { ms: 0.311, mJ: 0.717 },
        p45:   { ms: 0.181, mJ: 0.340 },
      },
      {
        id: "fViT-6", size: "100 tokens, 6 passes",
        a53:  { ms: 3.020, mJ: 2.870 },
        n5:   { ms: 2.622, mJ: 5.582 },
        n10:  { ms: 1.744, mJ: 8.020 },
        o15:  { ms: 0.762, mJ: 2.247 },
        fpga: { ms: 1.743, mJ: 4.579 },
        p45:  { ms: 0.952, mJ: 0.838 },
        compNote: "first PPA ViT",
      },
      {
        id: "fViT-3", size: "100 tokens, 3 passes",
        a53:  { ms: 1.551, mJ: 1.486 },
        n5:   { ms: 1.382, mJ: 2.925 },
        n10:  { ms: 0.930, mJ: 4.259 },
        o15:  { ms: 0.410, mJ: 1.177 },
        fpga: { ms: 0.951, mJ: 2.466 },
        p45:  { ms: 0.530, mJ: 0.534 },
        compNote: "first PPA ViT",
      },
    ];

    const PLATFORMS = [
      { k: "a53",   name: "A53 ×4",          col: "#9CA3AF" },
      { k: "n10",   name: "Nano 10 W",       col: "#6B7280" },
      { k: "o15",   name: "Orin 15 W",       col: "#374151" },
      { k: "scamp", name: "SCAMP-5/7",       col: "#B57614", labeled: true },
      { k: "imx",   name: "Sony IMX500",     col: "#2A7B76", labeled: true },
      { k: "fpga",  name: "Cereals (FPGA)",  col: C.orange,  labeled: true },
      { k: "p45",   name: "Cereals 45 nm*",  col: C.blue,    hollow: true, labeled: true },
    ];

    if (tbody) {
      tbody.innerHTML = WL.map((w) => {
        const spFpga = (w.a53.ms / w.fpga.ms).toFixed(2) + "×";
        const spNano = (w.n10.ms / w.fpga.ms).toFixed(2) + "×";
        const sp45 = (w.o15.ms / w.p45.ms).toFixed(2) + "×";
        let compCell = `<span style="color:var(--cs-muted)">— (${w.compNote || "none"})</span>`;
        if (w.scamp && w.imx) {
          compCell = `IMX500: ${w.imx.ms.toFixed(2)} ms / ${w.imx.mJ.toFixed(2)} mJ<br>` +
            `<span style="color:var(--cs-muted)">SCAMP-5: ${w.scamp.ms.toFixed(1)} ms / ${w.scamp.mJ.toFixed(1)} mJ</span>`;
        } else if (w.scamp) {
          compCell = `SCAMP-7: ${w.scamp.ms.toFixed(2)} ms<br><span style="color:var(--cs-muted)">${w.scamp.mJ.toFixed(2)} mJ (chip)</span>`;
        }
        return `<tr>
          <td><strong>${w.id}</strong><br><span style="color:var(--cs-muted);font-size:0.82em">${w.size}</span></td>
          <td class="r">${w.a53.ms.toFixed(2)} ms<br><span style="color:var(--cs-muted)">${w.a53.mJ.toFixed(2)} mJ</span></td>
          <td class="r">${w.n10.ms.toFixed(2)} ms<br><span style="color:var(--cs-muted)">${w.n10.mJ.toFixed(2)} mJ</span></td>
          <td class="r">${w.o15.ms.toFixed(2)} ms<br><span style="color:var(--cs-muted)">${w.o15.mJ.toFixed(2)} mJ</span></td>
          <td class="r">${compCell}</td>
          <td class="r"><strong>${w.fpga.ms.toFixed(2)} ms</strong><br><span style="color:var(--cs-muted)">${w.fpga.mJ.toFixed(2)} mJ</span></td>
          <td class="r win">${spFpga} vs A53<br><span style="color:var(--cs-muted);font-weight:400">${spNano} vs Nano</span></td>
          <td class="r"><strong>${w.p45.ms.toFixed(2)} ms</strong><br><span style="color:var(--cs-muted)">${w.p45.mJ.toFixed(2)} mJ (${sp45} Orin)</span></td>
        </tr>`;
      }).join("");
    }

    function render(mode) {
      svg.innerHTML = "";
      const W = 1020, H = 340, m = { l: 58, r: 20, t: 36, b: 56 };
      const plotW = W - m.l - m.r;
      const plotH = H - m.t - m.b;
      const grpW = plotW / WL.length;

      const vals = (w, pk) => {
        if (mode === "speedup") return w.a53.ms / w[pk].ms;
        if (mode === "ms") return w[pk].ms;
        return w[pk].mJ;
      };

      const yMax = mode === "speedup" ? 12 : mode === "ms" ? 6 : 9;
      const Y = (v) => H - m.b - (Math.min(v, yMax) / yMax) * plotH;
      const g = svgEl("g", {}, svg);

      const step = mode === "speedup" ? 2 : mode === "ms" ? 1 : 2;
      for (let v = 0; v <= yMax; v += step) {
        svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: v === 0 ? C.fg : C.grid }, g);
        const lab = mode === "speedup" ? v + "×" : mode === "ms" ? v + " ms" : v + " mJ";
        svgTxt(g, m.l - 8, Y(v) + 4, lab, { "text-anchor": "end", fill: C.muted, "font-size": 11.5 });
      }
      if (mode === "speedup") {
        svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(1), y2: Y(1), stroke: C.muted, "stroke-dasharray": "4 3" }, g);
        svgTxt(g, W - m.r, Y(1) - 5, "A53 ×4 baseline (1×)", { "text-anchor": "end", fill: C.muted, "font-size": 11 });
      }
      svgEl("line", { x1: m.l, x2: m.l, y1: m.t, y2: Y(0), stroke: C.fg }, g);

      const yTitle = mode === "speedup" ? "Speed-up over A53 ×4 (higher is better)"
                   : mode === "ms" ? "Median time per output, ms (lower is better)"
                   : "Energy per output above idle, mJ (lower is better)";
      svgTxt(g, 16, m.t + plotH / 2, yTitle, {
        "text-anchor": "middle", "font-size": 12, fill: C.muted, transform: `rotate(-90 16 ${m.t + plotH / 2})`,
      });

      const fmtBar = (v) => {
        if (mode === "speedup") return v >= 10 ? v.toFixed(1) + "×" : v >= 1 ? v.toFixed(1) + "×" : v.toFixed(2) + "×";
        return v >= 10 ? Math.round(v) + "" : v >= 1 ? v.toFixed(1) : v.toFixed(2);
      };

      WL.forEach((w, gi) => {
        const groupPlats = PLATFORMS.filter((p) => (mode !== "speedup" || p.k !== "a53") && w[p.k]);
        const maxBars = mode === "speedup" ? 6 : 7;
        const bw = (grpW * 0.84) / maxBars;
        const totalW = groupPlats.length * bw;
        const gx = m.l + gi * grpW + (grpW - totalW) / 2;

        if (gi > 0) {
          svgEl("line", { x1: m.l + gi * grpW, x2: m.l + gi * grpW, y1: m.t, y2: Y(0), stroke: "#EAEEF3" }, g);
        }

        // Track placed label boxes to prevent any horizontal/vertical overlap
        const placed = [];

        groupPlats.forEach((p, pi) => {
          const val = vals(w, p.k);
          const clipped = val > yMax;
          const x = gx + pi * bw + 1.5;
          const barW = Math.max(bw - 3, 7);
          const y = Y(val);
          const h = Math.max(Y(0) - y, 2);
          const rect = svgEl("rect", {
            x, y, width: barW, height: h, rx: 1.5,
            fill: p.hollow ? "#E6EEF7" : p.col,
            stroke: p.hollow ? p.col : "none",
            "stroke-width": p.hollow ? 1.6 : 0,
          }, g);
          if (clipped) {
            // Diagonal white scale-break slash near top of clipped bar
            const by = y + 14;
            svgEl("path", {
              d: `M${x - 1} ${by + 4} L${x + barW + 1} ${by - 2} M${x - 1} ${by + 9} L${x + barW + 1} ${by + 3}`,
              stroke: "#FFFFFF", "stroke-width": 2.2, fill: "none",
            }, g);
          }
          const pName = w[p.k].name || p.name;
          const fmtVal = mode === "speedup" ? val.toFixed(2) + "×" : mode === "ms" ? val.toFixed(3) + " ms" : val.toFixed(2) + " mJ";
          svgTip(rect, `${w.id} — ${pName}: ${fmtVal}`);

          if (p.labeled) {
            const lx = x + barW / 2;
            const txt = fmtBar(val);
            let ly = y - 5;
            // Stagger upwards if colliding with a previously placed label in this group
            for (let tries = 0; tries < 4; tries++) {
              const clash = placed.some((b) => Math.abs(b.x - lx) < 28 && Math.abs(b.y - ly) < 13);
              if (!clash) break;
              ly -= 13;
            }
            if (ly < y - 9) {
              svgEl("line", { x1: lx, x2: lx, y1: ly + 2, y2: y - 1, stroke: p.col, "stroke-width": 0.9, opacity: 0.55 }, g);
            }
            svgTxt(g, lx, ly, txt, {
              "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: p.col,
            });
            placed.push({ x: lx, y: ly });
          }
        });
        svgTxt(g, m.l + (gi + 0.5) * grpW, Y(0) + 19, w.id, { "text-anchor": "middle", "font-size": 13, "font-weight": 600, fill: C.fg });
        svgTxt(g, m.l + (gi + 0.5) * grpW, Y(0) + 35, w.size, { "text-anchor": "middle", "font-size": 10.5, fill: C.muted });
      });
    }

    if (seg) {
      seg.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        seg.querySelectorAll("button").forEach((x) => x.classList.toggle("is-active", x === b));
        render(b.dataset.mode);
      });
    }
    render("speedup");
  }

  /* ================================================================== 5. Cycle Breakdown Chart */
  function initBreakdown() {
    const svg = $("cs-breakdown-svg");
    const key = $("cs-breakdown-key");
    if (!svg || svg.dataset.csReady) return;
    svg.dataset.csReady = "1";

    const cats = [
      ["Bit-serial arithmetic", C.blue],
      ["Copies & constants", C.orange],
      ["Neighbour moves (NEWS)", C.teal],
      ["Predication", C.gold],
      ["I/O store (LDG, STG)", C.rose],
      ["MAC lanes", C.green],
      ["Layout conversion", C.purple],
      ["Other", C.slate],
    ];
    // Exact values from the 60x60 RTL-exact cycle model
    const rows = [
      ["DIP",      [46.43, 27.71, 11.41, 7.533, 4.432, 0,    0,     2.48]],
      ["PyrLK",    [43.76, 28.45, 22.11, 3.984, 1.168, 0,    0,     0.5352]],
      ["GBP-DFF",  [69.86, 16.09, 6.255, 2.613, 4.279, 0,    0,     0.9]],
      ["PixelRNN", [69.67, 8.072, 15.95, 2.827, 2.436, 0,    0,     1.044]],
      ["fViT-6",   [2.874, 3.844, 1.092, 0.861, 36.83, 29.9, 22.43, 2.173]],
    ];

    if (key) {
      key.innerHTML = cats.map((c) => `<span><i style="background:${c[1]}"></i>${c[0]}</span>`).join("");
    }
    const W = 680, m = { l: 74, r: 12, t: 6 }, bh = 28, gap = 10;
    const X = (p) => m.l + (p / 100) * (W - m.l - m.r);
    const g = svgEl("g", {}, svg);
    const yb = m.t + rows.length * (bh + gap) - gap;

    [0, 20, 40, 60, 80, 100].forEach((p) => {
      svgEl("line", { x1: X(p), x2: X(p), y1: m.t, y2: yb + 4, stroke: p === 0 ? C.fg : C.grid }, g);
      svgTxt(g, X(p), yb + 18, p + "%", { "text-anchor": "middle", fill: C.muted, "font-size": 11 });
    });
    svgTxt(g, (X(0) + X(100)) / 2, yb + 36, "Share of array cycles (60 × 60 RTL-exact cycle model)", {
      "text-anchor": "middle", "font-size": 11.5, fill: C.muted,
    });

    rows.forEach((r, i) => {
      const y = m.t + i * (bh + gap);
      let acc = 0;
      const tot = r[1].reduce((a, b) => a + b, 0);
      svgTxt(g, m.l - 9, y + bh / 2 + 4, r[0], { "text-anchor": "end", "font-size": 12, "font-weight": 600, fill: C.fg });
      r[1].forEach((v, j) => {
        if (v <= 0) return;
        const x = X((acc / tot) * 100);
        const w = X(((acc + v) / tot) * 100) - x;
        const rc = svgEl("rect", { x, y, width: Math.max(w - 1, 0.5), height: bh, rx: 2, fill: cats[j][1] }, g);
        svgTip(rc, `${r[0]} — ${cats[j][0]}: ${v.toFixed(1)}%`);
        if (w > 28) {
          svgTxt(g, x + w / 2, y + bh / 2 + 4, Math.round(v) + "%", {
            "text-anchor": "middle", "font-size": 10.5, "font-weight": 600,
            fill: j === 3 ? C.fg : "#FFFFFF", "pointer-events": "none",
          });
        }
        acc += v;
      });
    });
  }

  /* ================================================================== 6. Pipelined Small Cereals (#cm) */
  function initSmallCereals() {
    const chipCv = $("cscm-chip");
    const DATA = window.CEREALS_EDGES_DATA;
    if (!chipCv || !DATA || chipCv.dataset.csReady) return;
    chipCv.dataset.csReady = "1";

    const N = 18, S = 6, NP = N * N, PXC = N / S, DEPTH = 37;
    const IMG = DATA.image.flat();
    const R = DATA.layout;
    const CH = hidpi(chipCv, 2), MEM = hidpi($("cscm-mem"), 2);

    const reg = (n, off = 0, bits = null) => ({ name: n, a: R[n][0] + off, b: bits ?? R[n][1] - off });
    const I = reg("I"), P8 = reg("P", 0, 8), P = reg("P"), T8 = reg("T", 0, 8), T = reg("T"), E = reg("E"), MK = reg("M");
    const PROG = [
      { op: "SETP", py: "b.setp()", txt: "SETP", why: "Every pixel is switched on, so the lines that follow run in all of them." },
      { py: "b.load_u8(I)", op: "LDG", d: I, txt: "LDG I", why: "The frame is loaded into register I, one bit plane at a time." },
      { py: "b.news(P.view(0, 8), I, EAST)", op: "NEWS", d: P8, s: I, txt: "NEWS.E P ← I", why: "Every pixel copies its west neighbour's value into P. The copy crosses patch borders." },
      { py: "b.mov(T.view(0, 8), I)", op: "MOV", d: T8, s: I, txt: "MOV T ← I", why: "The pixel is copied into the working register T." },
      { py: "b.sub(T, P)", op: "SUB", d: T, s: P, txt: "SUB T −= P", why: "T = pixel − west neighbour, computed one bit per cycle. The result is signed." },
      { py: "b.abs(T, T)", op: "ABS", d: T, s: T, txt: "ABS T", why: "T becomes its absolute value: the size of the difference." },
      { py: "b.subi(T, 24)", op: "SUBI", d: T, imm: 24, txt: "SUBI T −= 24", why: "Subtract the threshold 24. T is now negative where the difference is small." },
      { py: "b.predicate_from(T, bit=9)", op: "MOVP", s: reg("T", 9, 1), txt: "MOVP p ← T[9]", why: "The sign bit of T becomes each pixel's predicate flag: 1 where there is no edge." },
      { py: "b.invp()", op: "INVP", txt: "INVP", why: "The flag is inverted: it is now 1 on the edges." },
      { py: "b.movi(E, 255)", op: "MOVI", d: E, imm: 255, txt: "MOVI E ← 255", why: "255 is written to E, but only in the pixels whose flag is 1: the edges." },
      { py: "b.store_predicate(M)", op: "STP", d: MK, txt: "STP M ← p", why: "The flag is saved as the one-bit edge mask M." },
      { py: "b.reduce(SUM, M)", op: "REDUCE", s: MK, txt: "REDUCE.SUM M", why: "The reducer adds up M over the whole array: the number of edge pixels." },
      { py: "b.setp().store_u8(E)", op: "STG", s: E, txt: "STG E", why: "The edge image E leaves the array through the capture buffer." },
    ];
    const planes = (ins) => ({ LDG: 8, STG: 8, SETP: 1, INVP: 1, MOVP: 1, STP: 1, REDUCE: 1 })[ins.op] ?? ins.d.b;
    const stepCost = (ins) => ({ LDG: 10, STG: 9, REDUCE: 10 })[ins.op] ?? 1;
    const CLS = { LDG: "io", STG: "io", MOV: "mv", MOVI: "mv", NEWS: "mv", SUB: "ar", SUBI: "ar", ABS: "ar", SETP: "pr", INVP: "pr", MOVP: "pr", STP: "pr", REDUCE: "rd" };
    const CLSCOL = { io: "#D3EEE8", mv: "#E9E1F3", ar: "#D9E7F6", pr: "#FBE0C8", rd: "#E1EFD6" };
    const CLSINK = { io: "#0E6F5E", mv: "#5E3C85", ar: "#1F5797", pr: "#9A4A12", rd: "#3E6B22" };
    const short = (ins) => ({ REDUCE: "SUM" })[ins.op] ?? ins.txt.split(" ")[0];
    const VIEWS = [["I", I], ["P", P], ["T", T], ["E", E], ["p", null]];

    const micro = [], startPc = [];
    let clock = 0;
    PROG.forEach((ins, pc) => {
      startPc[pc] = micro.length;
      const n = planes(ins), c = stepCost(ins);
      for (let k = 0; k < n; k++) { micro.push({ pc, k, start: clock, end: clock + c }); clock += c; }
      if (ins.op === "ABS") { micro.push({ pc, k: n, start: clock, end: clock + 1, idle: true }); clock += 1; }
    });
    startPc[PROG.length] = micro.length;
    const T_PROG = clock, T_END = T_PROG;
    const pcStart = (pc) => (pc < PROG.length ? micro[startPc[pc]].start : T_PROG);

    let mem = new Uint8Array(NP * DEPTH), pred = new Uint8Array(NP), res = null, red = null, stored = 0;
    const bitOf = (m, pe, a) => m[pe * DEPTH + a];
    const valOf = (m, pe, r, signed = false) => {
      let v = 0;
      for (let k = 0; k < r.b; k++) v |= m[pe * DEPTH + r.a + k] << k;
      if (signed && (v >> (r.b - 1)) & 1) v -= 1 << r.b;
      return v;
    };
    function compute(ins) {
      const out = new Int32Array(NP);
      for (let pe = 0; pe < NP; pe++) {
        const x = pe % N;
        switch (ins.op) {
          case "LDG": out[pe] = IMG[pe]; break;
          case "MOV": out[pe] = valOf(mem, pe, ins.s); break;
          case "MOVI": out[pe] = ins.imm; break;
          case "NEWS": out[pe] = x > 0 ? valOf(mem, pe - 1, ins.s) : 0; break;
          case "SUB": out[pe] = valOf(mem, pe, ins.d) - valOf(mem, pe, ins.s); break;
          case "SUBI": out[pe] = valOf(mem, pe, ins.d) - ins.imm; break;
          case "ABS": out[pe] = Math.abs(valOf(mem, pe, ins.s, true)); break;
        }
      }
      return out;
    }
    const snaps = [{ mem: mem.slice(), pred: pred.slice(), red, stored }];
    micro.forEach((m) => {
      const ins = PROG[m.pc];
      let w = -1, r = [];
      if (m.k === 0 && !m.idle) res = compute(ins);
      if (!m.idle) {
        switch (ins.op) {
          case "SETP": pred.fill(1); break;
          case "INVP": for (let i = 0; i < NP; i++) pred[i] ^= 1; break;
          case "MOVP": for (let i = 0; i < NP; i++) pred[i] = bitOf(mem, i, ins.s.a); r = [ins.s.a]; break;
          case "STP": for (let i = 0; i < NP; i++) if (pred[i]) mem[i * DEPTH + ins.d.a] = 1; w = ins.d.a; break;
          case "REDUCE": { let s = 0; for (let i = 0; i < NP; i++) if (pred[i]) s += valOf(mem, i, ins.s); red = s; r = [ins.s.a]; break; }
          case "STG": stored = m.k + 1; r = [ins.s.a + m.k]; break;
          default: {
            const a = ins.d.a + m.k;
            for (let i = 0; i < NP; i++) if (pred[i]) mem[i * DEPTH + a] = (res[i] >> m.k) & 1;
            w = a;
            if (ins.s) r.push(ins.s.a + m.k);
            if (["SUB", "SUBI", "ABS"].includes(ins.op)) r.push(a);
          }
        }
      }
      m.w = w; m.r = r;
      snaps.push({ mem: mem.slice(), pred: pred.slice(), red, stored });
    });

    const fin = snaps[snaps.length - 1];
    let okPEs = 0;
    for (let pe = 0; pe < NP; pe++) {
      const y = (pe / N) | 0, x = pe % N, F = DATA.final;
      if (valOf(fin.mem, pe, I) === F.I[y][x] && valOf(fin.mem, pe, P) === F.P[y][x] && valOf(fin.mem, pe, T, true) === F.T[y][x] &&
          valOf(fin.mem, pe, E) === F.E[y][x] && valOf(fin.mem, pe, MK) === F.M[y][x]) okPEs++;
    }
    const checkOK = okPEs === NP && fin.red === DATA.edges;

    const ends = micro.map((m) => m.end);
    function done(tau) {
      let lo = 0, hi = micro.length;
      while (lo < hi) { const md = (lo + hi) >> 1; if (ends[md] <= tau) lo = md + 1; else hi = md; }
      return lo;
    }
    const running = (tau) => (tau < 0 || tau >= T_PROG ? -1 : done(tau));

    let t = 0, view = "I", follow = true, sel = { x: 8, y: 7 }, timer = null;
    const colOf = (x) => Math.floor(x / S);
    const stateAt = () => snaps[done(t)];
    const execIn = () => running(t - 1);

    const ax = 118, ay = 104, cs = 18, pitch = S * cs + 6;
    function boxC(c, x, y, w, h, on, l1, l2) {
      c.fillStyle = on ? "#E3EEF8" : "#FFFFFF";
      c.strokeStyle = on ? C.blue : "#9AA5B4";
      c.lineWidth = on ? 2 : 1.2;
      c.beginPath(); c.roundRect(x, y, w, h, 4); c.fill(); c.stroke();
      c.fillStyle = C.fg; c.textAlign = "center"; c.font = "600 11.5px IBM Plex Sans, sans-serif";
      if (l1) c.fillText(l1, x + w / 2, y + (l2 ? h / 2 - 2 : h / 2 + 4));
      if (l2) { c.font = "10.5px IBM Plex Sans, sans-serif"; c.fillStyle = C.muted; c.fillText(l2, x + w / 2, y + h / 2 + 12); }
      c.textAlign = "left";
    }
    function arrow(c, pts, on, col = C.blue) {
      c.strokeStyle = on ? col : "#C3CAD4";
      c.fillStyle = c.strokeStyle;
      c.lineWidth = on ? 2.2 : 1.2;
      c.setLineDash(on ? [6, 4] : []);
      c.beginPath(); c.moveTo(pts[0][0], pts[0][1]);
      pts.slice(1).forEach((p) => c.lineTo(p[0], p[1]));
      c.stroke(); c.setLineDash([]);
      const [x1, y1] = pts[pts.length - 1], [x0, y0] = pts[pts.length - 2];
      const L = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / L, uy = (y1 - y0) / L;
      c.beginPath();
      c.moveTo(x1, y1);
      c.lineTo(x1 - 7 * ux + 3.5 * uy, y1 - 7 * uy - 3.5 * ux);
      c.lineTo(x1 - 7 * ux - 3.5 * uy, y1 - 7 * uy + 3.5 * ux);
      c.fill();
    }
    const peColour = (st, pe) => {
      if (view === "p") return st.pred[pe] ? C.orange : "#F6F7F9";
      if (view === "T") return signedColour(valOf(st.mem, pe, T, true), 120);
      return grey(valOf(st.mem, pe, VIEWS.find((v) => v[0] === view)[1]));
    };

    function drawChip() {
      const c = CH.ctx; c.clearRect(0, 0, CH.w, CH.h);
      const i = execIn(), ins = i >= 0 ? PROG[micro[i].pc] : null, op = ins ? ins.op : null, k = ins ? CLS[op] : null;
      const busCol = ins ? CLSINK[k] : "#C3CAD4";
      const aw = PXC * pitch - 6, ab = ay + aw;
      boxC(c, 8, 8, 100, 46, op === "LDG" || op === "STG", "Host", "Arm A53 cores");
      boxC(c, 150, 8, 300, 46, !!ins, "Sequencer",
        ins ? `${ins.txt}${planes(ins) > 1 && !micro[i].idle ? ` · bit ${micro[i].k}` : micro[i].idle ? " (+1)" : ""}` : t >= T_PROG ? "program complete" : "press Run or step");
      // Synchronous SIMD instruction broadcast to all patch columns
      const busY = 76, x0 = ax + (S * cs) / 2, xLast = ax + (PXC - 1) * pitch + (S * cs) / 2, midX = ax + aw / 2;
      c.save();
      c.strokeStyle = busCol; c.lineWidth = ins ? 2.2 : 1.2;
      c.setLineDash(ins ? [6, 4] : []);
      c.beginPath();
      c.moveTo(midX, 54); c.lineTo(midX, busY);
      c.moveTo(x0, busY); c.lineTo(xLast, busY);
      c.stroke();
      c.restore();
      c.font = "10px IBM Plex Sans, sans-serif"; c.fillStyle = C.muted;
      c.fillText("SIMD broadcast", ax, busY - 6);
      for (let col = 0; col < PXC; col++) {
        const cxCol = ax + col * pitch + (S * cs) / 2;
        arrow(c, [[cxCol, busY], [cxCol, ay - 2]], ins !== null, busCol);
      }
      const st = stateAt();
      for (let pe = 0; pe < NP; pe++) {
        const x = pe % N, y = (pe / N) | 0, col = colOf(x);
        const px = ax + col * pitch + (x % S) * cs, py = ay + Math.floor(y / S) * pitch + (y % S) * cs;
        c.fillStyle = t === 0 ? grey(IMG[pe]) : peColour(st, pe);
        if (t === 0) c.globalAlpha = 0.25;
        c.fillRect(px, py, cs - 1, cs - 1);
        c.globalAlpha = 1;
      }
      for (let a = 0; a < PXC; a++) for (let b = 0; b < PXC; b++) {
        c.strokeStyle = "#9AA5B4"; c.lineWidth = 1.5;
        c.strokeRect(ax + a * pitch - 1.5, ay + b * pitch - 1.5, S * cs + 2, S * cs + 2);
      }
      c.strokeStyle = C.orange; c.lineWidth = 2.5;
      c.strokeRect(ax + colOf(sel.x) * pitch + (sel.x % S) * cs, ay + Math.floor(sel.y / S) * pitch + (sel.y % S) * cs, cs - 1, cs - 1);
      if (op === "NEWS") {
        for (let col = 0; col < PXC - 1; col++) {
          const xb = ax + (col + 1) * pitch - 3;
          for (let b = 0; b < PXC; b++) arrow(c, [[xb - 9, ay + b * pitch + (S * cs) / 2], [xb + 9, ay + b * pitch + (S * cs) / 2]], true, CLSINK.mv);
        }
      }
      const ldg = op === "LDG", stg = op === "STG", rdc = op === "REDUCE";
      boxC(c, 14, ay, 72, aw, ldg, "", "");
      c.save(); c.translate(50, ay + aw - 10); c.rotate(-Math.PI / 2); c.font = "600 11px IBM Plex Sans, sans-serif"; c.fillStyle = C.fg; c.fillText("input buffer", 0, 0); c.restore();
      for (let pe = 0; pe < NP; pe++) { c.fillStyle = grey(IMG[pe]); c.fillRect(23 + (pe % N) * 3, ay + 10 + ((pe / N) | 0) * 3, 3, 3); }
      c.font = "9.5px IBM Plex Sans, sans-serif"; c.fillStyle = C.muted; c.fillText("the frame", 23, ay + 78);
      arrow(c, [[86, ay + aw / 2], [ax - 4, ay + aw / 2]], ldg, CLSINK.io);
      const cx = ax + aw + 26;
      boxC(c, cx, ay, 66, aw - 70, stg, "", "");
      c.save(); c.translate(cx + 40, ay + aw - 80); c.rotate(-Math.PI / 2); c.font = "600 11px IBM Plex Sans, sans-serif"; c.fillStyle = C.fg; c.fillText("capture buffer", 0, 0); c.restore();
      c.font = "9.5px IBM Plex Sans, sans-serif"; c.fillStyle = C.muted; c.fillText(`${st.stored} / 8 planes`, cx + 6, ay + 16);
      arrow(c, [[ax + aw + 2, ay + aw / 2 - 40], [cx - 2, ay + aw / 2 - 40]], stg, CLSINK.io);
      boxC(c, cx - 64, ab + 18, 130, 44, rdc, "Central reducer", st.red !== null ? `sum = ${st.red}` : "SUM · AND · OR · XOR");
      arrow(c, [[ax + aw + 2, ab - 20], [cx + 13, ab - 20], [cx + 13, ab + 16]], rdc, CLSINK.rd);
      arrow(c, [[cx - 64, ab + 40], [8, ab + 40], [8, 56]], false);
      c.font = "10px IBM Plex Sans, sans-serif"; c.fillStyle = C.muted;
      c.fillText("3 × 3 patches of 6 × 6 PEs (the FPGA prototype has 10 × 10)", ax, ab + 14);
    }

    function drawMem() {
      const m = MEM.ctx, col = colOf(sel.x), py = Math.floor(sel.y / S), st = stateAt(), i = execIn();
      const topY = 26, lab = 126, cw = 9.0, rh = 11.2;
      m.clearRect(0, 0, MEM.w, MEM.h);

      // Column headers
      m.font = "600 10.5px IBM Plex Sans, sans-serif";
      m.fillStyle = C.muted;
      m.textAlign = "left";
      m.fillText("Register", 12, 16);
      m.textAlign = "right";
      m.fillText("Addr", lab - 7, 16);
      m.textAlign = "center";
      m.fillText("36 PEs in patch (PE 0 → PE 35)", lab + (36 * cw) / 2, 16);
      m.strokeStyle = "#C9CFD8";
      m.lineWidth = 1;
      m.beginPath(); m.moveTo(6, 22); m.lineTo(lab + 36 * cw + 2, 22); m.stroke();

      const w = i >= 0 ? micro[i].w : -1, rr = i >= 0 ? micro[i].r : [];
      const REG_META = [
        ["I", "pixel", "#1D4E89"],
        ["P", "west",  "#5B4B8A"],
        ["T", "diff",  "#B57614"],
        ["E", "edge",  "#1E6B47"],
        ["M", "mask",  "#C8641B"],
      ];

      // Draw rows, active read/write highlights, numeric SRAM addresses, and bit cells
      for (let a = 0; a < DEPTH; a++) {
        const y0 = topY + a * rh;
        const isW = a === w, isR = rr.includes(a);
        if (isW) { m.fillStyle = "#F6C9A5"; m.fillRect(lab - 34, y0 - 0.5, 36 * cw + 38, rh); }
        else if (isR) { m.fillStyle = "#C8DBF0"; m.fillRect(lab - 34, y0 - 0.5, 36 * cw + 38, rh); }

        m.fillStyle = isW || isR ? C.fg : C.muted;
        m.font = (isW || isR ? "700 " : "500 ") + "10px IBM Plex Mono, monospace";
        m.textAlign = "right";
        m.fillText(String(a).padStart(2, "0"), lab - 7, y0 + 8.5);

        for (let j = 0; j < 36; j++) {
          const pe = (py * S + ((j / S) | 0)) * N + col * S + (j % S);
          m.fillStyle = bitOf(st.mem, pe, a) ? C.fg : "#E4E8EE";
          m.fillRect(lab + j * cw + 0.6, y0 + 1.0, cw - 1.2, rh - 2.2);
        }
      }

      // Draw bold register bands + address ranges on the left + crisp dividers between registers
      const activeReg = view === "p" ? "M" : view;
      REG_META.forEach(([name, role, accent], idx) => {
        const [start, bits] = R[name];
        const yTop = topY + start * rh;
        const hBand = bits * rh;
        const isCur = name === activeReg;

        if (idx > 0) {
          m.strokeStyle = "#CBD1DA";
          m.lineWidth = 1;
          m.beginPath(); m.moveTo(6, yTop - 0.5); m.lineTo(lab + 36 * cw + 2, yTop - 0.5); m.stroke();
        }
        // Left vertical accent bar
        m.fillStyle = accent;
        m.fillRect(6, yTop + 1, 3.5, Math.max(hBand - 2, 7));

        const rangeStr = bits > 1 ? `${start}–${start + bits - 1}` : `${start}`;
        m.textAlign = "left";
        if (bits === 1) {
          m.font = "700 10.5px IBM Plex Mono, monospace";
          m.fillStyle = isCur ? accent : C.fg;
          m.fillText(`${name}`, 14, yTop + 8.5);
          m.font = "500 9.5px IBM Plex Sans, sans-serif";
          m.fillStyle = C.muted;
          m.fillText(`(${role})`, 26, yTop + 8.5);
        } else {
          const cy = yTop + hBand / 2;
          m.font = "700 12.5px IBM Plex Mono, monospace";
          m.fillStyle = isCur ? accent : C.fg;
          m.fillText(name, 14, cy - 3);
          m.font = "600 10.5px IBM Plex Sans, sans-serif";
          m.fillStyle = C.fg;
          m.fillText(role, 28, cy - 3);
          m.font = "600 10px IBM Plex Mono, monospace";
          m.fillStyle = C.muted;
          m.fillText(`addr ${rangeStr}`, 14, cy + 11);
        }
      });

      m.textAlign = "left";
      const jSel = (sel.y % S) * S + (sel.x % S);
      m.strokeStyle = C.orange; m.lineWidth = 2;
      m.strokeRect(lab + jSel * cw - 0.5, topY - 1, cw + 1, DEPTH * rh + 2);
      $("cscm-mem-title").textContent = `Memory of patch (${col}, ${py}): bits 0–36 of 1,024`;
    }

    function draw() {
      const i = execIn(), ins = i >= 0 ? PROG[micro[i].pc] : null;
      if (follow && t > 0) {
        if (ins && ins.d && ins.op !== "STP") view = { I: "I", P: "P", T: "T", E: "E" }[ins.d.name] ?? view;
        if (ins && ["MOVP", "INVP", "STP"].includes(ins.op)) view = "p";
      }
      drawChip(); drawMem();
      const col = colOf(sel.x);
      const curPc = t >= T_END ? PROG.length : (i >= 0 ? micro[i].pc : -1);
      $("cscm-prog").innerHTML = PROG.map((pIns, k) => {
        const n = planes(pIns) * stepCost(pIns) + (pIns.op === "ABS" ? 1 : 0);
        const st = k < curPc ? "done" : k === curPc ? "now" : "";
        return `<li class="${st}" data-pc="${k}" title="${pIns.why ?? ""}"><span><span class="py">${pIns.py}</span><small>${pIns.txt}</small></span><span class="cost">${n}</span></li>`;
      }).join("");
      document.querySelectorAll("#cs-pycode .cs-line").forEach((el) => {
        const k = +el.dataset.pc;
        el.classList.toggle("now", k === curPc);
        el.classList.toggle("done", k < curPc);
      });
      const usFpga = (t / 200).toFixed(2);
      const lineNo = Math.min(curPc, PROG.length - 1) + 1;
      $("cscm-step").innerHTML = t === 0 ? "Ready"
        : t >= T_END ? "Finished"
        : `Line <b>${lineNo}</b> of ${PROG.length} <code>${ins ? ins.py : ""}</code>`;
      $("cscm-status").textContent = t === 0
        ? "Press Autopilot to watch the 13 lines run, or step through them one line at a time."
        : t >= T_END
        ? `The edge image is back in the capture buffer and the reducer has counted the edge pixels.`
        : (ins && ins.why ? ins.why : "");
      $("cscm-meta").innerHTML = `clock cycle <b>${t}</b> of ${T_END} · <b>${usFpga} µs</b> at 200 MHz` +
        (ins && t > 0 && t < T_END && planes(ins) > 1 && !micro[i].idle ? ` · bit ${micro[i].k} of ${planes(ins)}` : "") +
        (t >= T_END ? " · 69 cycles of computing, 152 of loading and returning the frame" : "");
      document.querySelectorAll("#cscm-views button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === view)));
      const sl = $("cscm-time"); sl.max = T_END; sl.value = t;
      $("cscm-back").disabled = $("cscm-backi").disabled = t === 0;
      $("cscm-cycle").disabled = $("cscm-instr").disabled = t >= T_END;
      const pe = sel.y * N + sel.x, stS = stateAt();
      const bin = (r) => Array.from({ length: r.b }, (_, k) => bitOf(stS.mem, pe, r.a + r.b - 1 - k)).join("");
      $("cscm-pe").textContent =
        `PE (${sel.x}, ${sel.y}) in patch (${col}, ${Math.floor(sel.y / S)}), col ${(sel.y % S) * S + (sel.x % S)}\n` +
        `I [00–07] = ${bin(I)}  ${String(valOf(stS.mem, pe, I)).padStart(4)}  pixel\n` +
        `P [08–17] = ${bin(P)}  ${String(valOf(stS.mem, pe, P)).padStart(4)}  west neighbour\n` +
        `T [18–27] = ${bin(T)}  ${String(valOf(stS.mem, pe, T, true)).padStart(4)}  difference (signed)\n` +
        `E [28–35] = ${bin(E)}  ${String(valOf(stS.mem, pe, E)).padStart(4)}  edge output\n` +
        `M [36]    = ${bin(MK)}          p = ${stS.pred[pe]}`;
      const ck = $("cscm-check");
      ck.className = "check" + (t >= T_END && checkOK ? " ok" : "");
      ck.textContent = t < T_END ? "" : checkOK
        ? `Verified: all ${NP} PEs match the Python simulator bit for bit; reducer counted ${fin.red} edge pixels.`
        : `Mismatch: ${okPEs} of ${NP} PEs match.`;
    }

    function go(nt) { t = Math.max(0, Math.min(T_END, nt)); draw(); }
    function stop() { if (timer) clearInterval(timer); timer = null; $("cscm-run").textContent = "▶ Autopilot"; }
    /* Autopilot: every line of the program gets about the same time on screen, however many cycles it
       takes; at the end it waits, then starts again. Any other control stops it. */
    function run() {
      if (timer) { stop(); return; }
      if (t >= T_END) go(0);
      $("cscm-run").textContent = "❚❚ Pause";
      follow = true;
      let wait = 0, frac = 0;
      timer = setInterval(() => {
        if (wait > 0) { if (--wait === 0 && t >= T_END) go(0); return; }
        if (t >= T_END) { wait = 80; return; }                       // hold the result for 4 s
        const ticks = +$("cscm-speed").value;                          // 50 ms ticks per line
        const p = Math.min(pcAt0(), PROG.length - 1);
        const len = Math.max(1, (p + 1 < PROG.length ? pcStart(p + 1) : T_END) - pcStart(p));
        frac += len / ticks;
        if (frac >= 1) { const n = Math.floor(frac); frac -= n; go(t + n); }
      }, 50);
    }
    const pcAt0 = () => { const i = running(t); return i >= 0 ? micro[i].pc : (t >= T_PROG ? PROG.length : 0); };
    $("cscm-run").addEventListener("click", run);
    $("cscm-cycle").addEventListener("click", () => { stop(); go(t + 1); });
    $("cscm-back").addEventListener("click", () => { stop(); go(t - 1); });
    $("cscm-instr").addEventListener("click", () => { stop(); const p = pcAt0(); go(p >= PROG.length ? T_END : pcStart(p + 1)); });
    $("cscm-backi").addEventListener("click", () => {
      stop(); const p = Math.min(pcAt0(), PROG.length);
      go(t > pcStart(Math.min(p, PROG.length - 1)) && p < PROG.length ? pcStart(p) : pcStart(Math.max(0, p - 1)));
    });
    $("cscm-reset").addEventListener("click", () => { stop(); follow = true; view = "I"; go(0); });
    $("cscm-time").addEventListener("input", (e) => { stop(); go(+e.target.value); });
    $("cscm-prog").addEventListener("click", (e) => { const li = e.target.closest("li"); if (!li) return; stop(); go(pcStart(+li.dataset.pc) + 1); });
    const pyCode = document.getElementById("cs-pycode");
    if (pyCode) pyCode.addEventListener("click", (e) => { const ln = e.target.closest(".cs-line"); if (!ln) return; stop(); go(pcStart(+ln.dataset.pc) + 1); });
    if ("IntersectionObserver" in window && !(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches)) {
      let started = false;                                             // start once, when the simulation is first in view
      new IntersectionObserver((es, ob) => {
        if (!started && es.some((e) => e.isIntersecting)) { started = true; ob.disconnect(); if (!timer && t === 0) run(); }
      }, { threshold: 0.5 }).observe($("cscm-chip"));
    }
    const vb = $("cscm-views");
    vb.innerHTML = VIEWS.map(([n]) => `<button type="button" data-v="${n}" aria-pressed="false">${n === "p" ? "predicate p" : n}</button>`).join("");
    vb.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; view = b.dataset.v; follow = false; draw(); });
    chipCv.addEventListener("click", (e) => {
      const r = chipCv.getBoundingClientRect(), k = CH.w / r.width, x = (e.clientX - r.left) * k - ax, y = (e.clientY - r.top) * k - ay;
      const pc = Math.floor(x / pitch), pr = Math.floor(y / pitch), lx = Math.floor((x - pc * pitch) / cs), ly = Math.floor((y - pr * pitch) / cs);
      if (pc >= 0 && pc < PXC && pr >= 0 && pr < PXC && lx < S && ly < S) { sel = { x: pc * S + lx, y: pr * S + ly }; draw(); }
    });
    chipCv.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (d) { e.preventDefault(); sel = { x: Math.max(0, Math.min(N - 1, sel.x + d[0])), y: Math.max(0, Math.min(N - 1, sel.y + d[1])) }; draw(); }
    });
    $("cscm").addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target === chipCv) return;
      if (e.key === ".") { e.preventDefault(); $("cscm-cycle").click(); }
      if (e.key === ",") { e.preventDefault(); $("cscm-back").click(); }
    });
    draw();
  }

  /* ================================================================== 7. PPA Toy (#toy) */
  function initPpaToy() {
    const cv = $("cstoy-cv");
    const DATA = window.CEREALS_EDGES_DATA;
    if (!cv || !DATA || cv.dataset.csReady) return;
    cv.dataset.csReady = "1";

    const N = 18, NP = N * N, IMG = DATA.image.flat();
    const { ctx } = hidpi(cv, 2), CH = hidpi($("cstoy-chip"), 2), PE = hidpi($("cstoy-pe"), 2);
    const chipCv = $("cstoy-chip");
    const steps = [
      { code: "A ← pixel", cyc: 1, why: "every processor reads its photodiode (get_image)", show: "A", use: ["diode-A"] },
      { code: "B ← east(A)", cyc: 1, why: "each processor receives its west neighbour's pixel", show: "B", use: ["west-B", "B-east"] },
      { code: "A ← A − B", cyc: 1, why: "horizontal difference in one analogue cycle", show: "A", use: ["A-alu", "B-alu", "alu-A"] },
      { code: "A ← |A|", cyc: 3, why: "magnitude of edge response (where; neg; mov)", show: "A", use: ["A-alu", "alu-A"] },
      { code: "FLAG ← A ≥ 24", cyc: 3, why: "compare with threshold (in 24; sub; where)", show: "FLAG", use: ["A-alu", "alu-flag"] },
      { code: "where FLAG: OUT ← 255", cyc: 1, why: "only flagged processors write edge output", show: "OUT", use: ["flag-out", "alu-out"] },
      { code: "count ← sum(FLAG)", cyc: 1, why: "global count of edge pixels (= 54, same as Cereals)", show: "OUT", use: ["flag-out"] },
    ];
    const TOTAL_CYC = steps.reduce((a, s) => a + s.cyc, 0);
    let at = 0, sel = { x: 8, y: 7 };
    function state(upto) {
      const A = Int16Array.from(IMG), B = new Int16Array(NP), F = new Uint8Array(NP), O = new Uint8Array(NP);
      if (upto >= 1) { for (let i = 0; i < NP; i++) B[i] = (i % N) > 0 ? A[i - 1] : 0; }
      let count = null;
      for (let i = 0; i < NP; i++) {
        if (upto >= 2) A[i] = A[i] - B[i];
        if (upto >= 3) A[i] = Math.abs(A[i]);
        if (upto >= 4) F[i] = A[i] >= 24 ? 1 : 0;
        if (upto >= 5) O[i] = F[i] ? 255 : 0;
      }
      if (upto >= 6) { count = 0; for (let i = 0; i < NP; i++) count += F[i]; }
      return { A, B, FLAG: F, OUT: O, count };
    }
    function colourOf(st, show, i) {
      if (show === "FLAG") return st.FLAG[i] ? C.orange : "#F6F7F9";
      if (show === "OUT") return st.OUT[i] ? "#FFFFFF" : C.fg;
      if (show === "A" && at === 2) return signedColour(st.A[i], 120);
      if (show === "A" && at >= 3) return grey(255 - Math.min(255, st.A[i] * 3));
      return grey(st[show][i]);
    }
    const G = { x0: 150, y0: 34, c: 12.5 };
    function drawChip(st) {
      const c = CH.ctx; c.clearRect(0, 0, CH.w, CH.h);
      c.fillStyle = "#FAFBFC"; c.fillRect(1, 1, CH.w - 2, CH.h - 2);
      c.strokeStyle = C.fg; c.lineWidth = 1.5; c.strokeRect(1, 1, CH.w - 2, CH.h - 2);
      c.fillStyle = C.fg; c.font = "600 12.5px IBM Plex Sans, Arial"; c.textAlign = "left"; c.fillText("SCAMP-style analogue PPA", 10, 20);
      c.fillStyle = "#EDE8F7"; c.strokeStyle = C.purple; c.lineWidth = 1.2;
      c.fillRect(12, 104, 112, 70); c.strokeRect(12, 104, 112, 70);
      c.fillStyle = C.fg; c.font = "600 12px IBM Plex Sans, Arial"; c.textAlign = "center"; c.fillText("controller", 68, 124);
      c.font = "11.5px IBM Plex Mono, monospace"; c.fillStyle = C.purple;
      c.fillText(steps[at].code.length > 13 ? steps[at].code.slice(0, 13) + "…" : steps[at].code, 68, 146);
      c.font = "11px IBM Plex Sans, Arial"; c.fillStyle = C.muted; c.fillText(`${steps[at].cyc} clock ${steps[at].cyc === 1 ? "cycle" : "cycles"}`, 68, 163);
      c.strokeStyle = C.purple; c.lineWidth = 2; c.beginPath(); c.moveTo(124, 139); c.lineTo(G.x0 - 6, 139); c.stroke();
      c.beginPath(); c.moveTo(G.x0 - 12, 134); c.lineTo(G.x0 - 5, 139); c.lineTo(G.x0 - 12, 144); c.fillStyle = C.purple; c.fill();
      for (let i = 0; i < NP; i++) {
        const x = G.x0 + (i % N) * G.c, y = G.y0 + ((i / N) | 0) * G.c;
        c.fillStyle = colourOf(st, steps[at].show, i); c.fillRect(x + 1, y + 1, G.c - 2, G.c - 2);
        c.fillStyle = "rgba(255,255,255,0.55)"; c.fillRect(x + 2, y + 2, 3, 3);
      }
      c.strokeStyle = C.orange; c.lineWidth = 2; c.strokeRect(G.x0 + sel.x * G.c, G.y0 + sel.y * G.c, G.c, G.c);
      c.fillStyle = C.muted; c.font = "11px IBM Plex Sans, Arial"; c.textAlign = "left";
      c.fillText("18 × 18 analogue PEs, each with a photodiode", G.x0, G.y0 + N * G.c + 18);
      c.fillStyle = st.count !== null ? C.green : C.muted;
      c.font = st.count !== null ? "600 11.5px IBM Plex Mono, monospace" : "11px IBM Plex Sans, Arial";
      c.fillText(st.count !== null ? `count = ${st.count}` : "readout of flags", 14, 196);
      c.font = "11px IBM Plex Sans, Arial"; c.fillStyle = C.muted;
      c.fillText(st.count !== null ? "edge pixels" : "and values", 14, 210);
    }
    function drawPE(st) {
      const c = PE.ctx, i = sel.y * N + sel.x, use = new Set(steps[at].use);
      c.clearRect(0, 0, PE.w, PE.h);
      c.fillStyle = "#FFFFFF"; c.fillRect(40, 30, 380, 236);
      c.strokeStyle = C.orange; c.lineWidth = 2; c.strokeRect(40, 30, 380, 236);
      c.fillStyle = C.fg; c.font = "600 12.5px IBM Plex Sans, Arial"; c.textAlign = "left";
      c.fillText(`processing element (${sel.x}, ${sel.y})`, 50, 22);
      const on = (k) => use.has(k);
      const box = (x, y, wd, ht, name, value, active) => {
        c.fillStyle = active ? "#FBE3CF" : C.panel; c.fillRect(x, y, wd, ht);
        c.strokeStyle = active ? C.orange : C.border; c.lineWidth = 1.4; c.strokeRect(x, y, wd, ht);
        c.fillStyle = C.muted; c.font = "11px IBM Plex Sans, Arial"; c.textAlign = "left"; c.fillText(name, x + 6, y + 14);
        c.fillStyle = C.fg; c.font = "600 15px IBM Plex Mono, monospace"; c.textAlign = "right"; c.fillText(String(value), x + wd - 6, y + ht - 8);
      };
      const wire = (pts, active) => {
        c.strokeStyle = active ? C.orange : "#C9D0D9"; c.lineWidth = active ? 2.5 : 1.5;
        c.beginPath(); c.moveTo(pts[0][0], pts[0][1]); for (const p of pts.slice(1)) c.lineTo(p[0], p[1]); c.stroke();
        const [a, b] = [pts[pts.length - 2], pts[pts.length - 1]], ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
        c.fillStyle = c.strokeStyle; c.beginPath(); c.moveTo(b[0], b[1]);
        c.lineTo(b[0] - 8 * Math.cos(ang - 0.45), b[1] - 8 * Math.sin(ang - 0.45));
        c.lineTo(b[0] - 8 * Math.cos(ang + 0.45), b[1] - 8 * Math.sin(ang + 0.45)); c.fill();
      };
      const dx = 92, dy = 74, act = on("diode-A"), col = act ? C.orange : C.fg;
      c.strokeStyle = col; c.fillStyle = col; c.lineWidth = 1.6;
      c.beginPath(); c.moveTo(dx - 26, dy); c.lineTo(dx - 9, dy); c.stroke();
      c.beginPath(); c.moveTo(dx - 9, dy - 10); c.lineTo(dx - 9, dy + 10); c.lineTo(dx + 7, dy); c.closePath(); c.fill();
      c.beginPath(); c.moveTo(dx + 7, dy - 11); c.lineTo(dx + 7, dy + 11); c.stroke();
      c.strokeStyle = "#E0A100"; c.fillStyle = "#E0A100"; c.lineWidth = 1.5;
      for (const ox of [-14, -2]) {
        const x1 = dx + ox - 12, y1 = dy - 30, x2 = dx + ox, y2 = dy - 15, ang = Math.atan2(y2 - y1, x2 - x1);
        c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
        c.beginPath(); c.moveTo(x2, y2); c.lineTo(x2 - 7 * Math.cos(ang - 0.5), y2 - 7 * Math.sin(ang - 0.5));
        c.lineTo(x2 - 7 * Math.cos(ang + 0.5), y2 - 7 * Math.sin(ang + 0.5)); c.fill();
      }
      c.fillStyle = C.muted; c.font = "11px IBM Plex Sans, Arial"; c.textAlign = "center"; c.fillText("photodiode", dx - 6, dy + 28);
      box(150, 52, 92, 44, "A", st.A[i], on("A-B") || on("A-alu") || on("diode-A") || on("alu-A"));
      box(150, 150, 92, 44, "B", st.B[i], on("A-B") || on("west-B") || on("B-alu") || on("B-east"));
      const ax = 290, ay = 92;
      c.beginPath(); c.moveTo(ax, ay); c.lineTo(ax + 50, ay + 22); c.lineTo(ax + 50, ay + 62); c.lineTo(ax, ay + 84);
      c.lineTo(ax, ay + 52); c.lineTo(ax + 12, ay + 42); c.lineTo(ax, ay + 32); c.closePath();
      const aluOn = on("A-alu") || on("alu-out");
      c.fillStyle = aluOn ? "#FBE3CF" : C.panel; c.fill(); c.strokeStyle = aluOn ? C.orange : C.border; c.lineWidth = 1.4; c.stroke();
      c.fillStyle = C.fg; c.font = "600 12px IBM Plex Sans, Arial"; c.textAlign = "center"; c.fillText("ALU", ax + 30, ay + 46);
      box(356, 52, 56, 44, "FLAG", st.FLAG[i], on("alu-flag") || on("flag-out"));
      box(356, 196, 56, 44, "OUT", st.OUT[i], on("flag-out"));
      wire([[dx + 7, dy], [150, dy]], on("diode-A"));
      wire([[196, 96], [196, 150]], on("A-B"));
      wire([[242, 74], [266, 74], [266, 108], [290, 108]], on("A-alu"));
      wire([[242, 172], [266, 172], [266, 160], [290, 160]], on("B-alu"));
      wire([[340, 134], [348, 134], [348, 38], [196, 38], [196, 52]], on("alu-A"));
      wire([[340, 116], [384, 116], [384, 96]], on("alu-flag"));
      wire([[384, 96], [384, 196]], on("flag-out"));
      wire([[4, 172], [150, 172]], on("west-B"));
      c.fillStyle = on("west-B") ? C.orange : C.muted; c.font = "11px IBM Plex Sans, Arial"; c.textAlign = "left";
      c.fillText("west neighbour", 50, 164); c.fillText(at >= 1 ? `sends ${sel.x > 0 ? state(0).A[i - 1] : 0}` : "", 50, 188);
      wire([[242, 184], [266, 184], [266, 290], [448, 290]], on("B-east"));
      c.fillStyle = on("B-east") ? C.orange : C.muted; c.textAlign = "right"; c.fillText("to the east neighbour", 448, 282);
      c.fillStyle = C.muted; c.textAlign = "left"; c.font = "11px IBM Plex Sans, Arial";
      c.fillText("north and south links not used here", 50, 258);
    }
    function draw() {
      const st = state(at), show = steps[at].show, c = 22;
      for (let i = 0; i < NP; i++) { ctx.fillStyle = colourOf(st, show, i); ctx.fillRect((i % N) * c, ((i / N) | 0) * c, c, c); }
      ctx.strokeStyle = "rgba(21,27,38,0.12)"; ctx.lineWidth = 1;
      for (let k = 0; k <= N; k++) {
        ctx.beginPath(); ctx.moveTo(k * c + 0.5, 0); ctx.lineTo(k * c + 0.5, N * c); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, k * c + 0.5); ctx.lineTo(N * c, k * c + 0.5); ctx.stroke();
      }
      ctx.strokeStyle = C.orange; ctx.lineWidth = 2.5; ctx.strokeRect(sel.x * c + 1.5, sel.y * c + 1.5, c - 3, c - 3);
      const cycSoFar = steps.slice(0, at + 1).reduce((a, s) => a + s.cyc, 0);
      const stEl = $("cstoy-status");
      if (stEl) {
        stEl.innerHTML =
          `step <b>${at + 1}</b> of ${steps.length} · cycle <b>${cycSoFar}</b> of ${TOTAL_CYC} ` +
          `(<b>${(cycSoFar / 10).toFixed(2)} µs</b> at the 10 MHz of SCAMP-5 and SCAMP-7) · ` +
          `<b>${steps[at].code}</b> · ${steps[at].why}`;
      }
      $("cstoy-prog").innerHTML = steps.map((s, k) =>
        `<li class="${k < at ? "done" : k === at ? "now" : ""}" data-s="${k}"><span>${s.code}${s.why ? `<span class="why">${s.why}</span>` : ""}</span><span class="cost">${s.cyc} cyc</span></li>`
      ).join("");
      const i = sel.y * N + sel.x;
      $("cstoy-shows").textContent = `showing ${show}`;
      $("cstoy-read").textContent =
        `processor (${sel.x}, ${sel.y})\nA = ${st.A[i]}   B = ${st.B[i]}   FLAG = ${st.FLAG[i]}   OUT = ${st.OUT[i]}` +
        (at === 1 ? `\nB came from processor (${sel.x - 1}, ${sel.y})` : "") +
        (st.count !== null ? `\nglobal edge count = ${st.count} pixels (identical to Ours)` : "");
      $("cstoy-back").disabled = at === 0;
      $("cstoy-next").disabled = at === steps.length - 1;
      drawChip(st); drawPE(st);
    }
    const select = (p) => { sel = p; draw(); };
    $("cstoy-next").addEventListener("click", () => { at = Math.min(steps.length - 1, at + 1); draw(); });
    $("cstoy-back").addEventListener("click", () => { at = Math.max(0, at - 1); draw(); });
    $("cstoy-prog").addEventListener("click", (e) => { const li = e.target.closest("li"); if (li) { at = +li.dataset.s; draw(); } });
    cv.addEventListener("click", (e) => select(cellAt(cv, e, N)));
    chipCv.addEventListener("click", (e) => {
      const r = chipCv.getBoundingClientRect(), sx = CH.w / r.width;
      const x = Math.floor(((e.clientX - r.left) * sx - G.x0) / G.c), y = Math.floor(((e.clientY - r.top) * sx - G.y0) / G.c);
      if (x >= 0 && x < N && y >= 0 && y < N) select({ x, y });
    });
    for (const el of [cv, chipCv]) el.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (d) { e.preventDefault(); select({ x: Math.max(0, Math.min(N - 1, sel.x + d[0])), y: Math.max(0, Math.min(N - 1, sel.y + d[1])) }); }
    });
    draw();
  }

  /* ================================================================== 8. Variable Precision (CIFAR-10) */
  function initPrecisionChart() {
    const svg = $("cs-prec-svg");
    if (!svg || svg.dataset.csReady) return;
    svg.dataset.csReady = "1";

    const DATA = [
      { bits: 16, cyc: 608747, sp: 1.0,  acc: 75.37, uJ: 1251 },
      { bits: 8,  cyc: 203125, sp: 3.0,  acc: 75.37, uJ: 413 },
      { bits: 6,  cyc: 134892, sp: 4.5,  acc: 75.33, uJ: 272 },
      { bits: 5,  cyc: 105595, sp: 5.8,  acc: 74.48, uJ: 212 },
      { bits: 4,  cyc: 78870,  sp: 7.7,  acc: 73.45, uJ: 157 },
      { bits: 3,  cyc: 55304,  sp: 11.0, acc: 71.17, uJ: 109 },
      { bits: 2,  cyc: 35170,  sp: 17.3, acc: 64.49, uJ: 69 },
    ];
    const FP32_ACC = 75.43;

    const W = 680, H = 296, m = { l: 64, r: 60, t: 24, b: 48 };
    const plotW = W - m.l - m.r;
    const plotH = H - m.t - m.b;
    const X = (i) => m.l + ((i + 0.5) / DATA.length) * plotW;
    const logMin = Math.log10(20000), logMax = Math.log10(2200000);
    const Yc = (c) => m.t + plotH - ((Math.log10(c) - logMin) / (logMax - logMin)) * plotH;
    const Ya = (a) => m.t + plotH - ((a - 40) / 42) * plotH;

    const g = svgEl("g", {}, svg);

    // Subtle background grid on accuracy axis (40..80%)
    [40, 50, 60, 70, 80].forEach((a) => {
      svgEl("line", { x1: m.l, x2: W - m.r, y1: Ya(a), y2: Ya(a), stroke: a === 40 ? C.fg : C.grid }, g);
      svgTxt(g, W - m.r + 8, Ya(a) + 4, a + "%", { fill: C.blue, "font-size": 11 });
    });

    // Left axis (log cycles)
    [
      [30000, "30k"],
      [100000, "100k"],
      [300000, "300k"],
      [1000000, "1M"],
    ].forEach(([v, lbl]) => {
      const y = Yc(v);
      svgEl("line", { x1: m.l - 5, x2: m.l, y1: y, y2: y, stroke: C.orange }, g);
      svgTxt(g, m.l - 9, y + 4, lbl, { "text-anchor": "end", fill: C.orange, "font-size": 11 });
    });

    svgEl("line", { x1: m.l, x2: m.l, y1: m.t, y2: m.t + plotH, stroke: C.fg }, g);
    svgEl("line", { x1: W - m.r, x2: W - m.r, y1: m.t, y2: m.t + plotH, stroke: C.fg }, g);

    // Float32 reference dashed line
    const yFp = Ya(FP32_ACC);
    svgEl("line", { x1: m.l, x2: W - m.r, y1: yFp, y2: yFp, stroke: C.slate, "stroke-width": 1.4, "stroke-dasharray": "5 4" }, g);
    svgTxt(g, W - m.r - 4, yFp - 6, "Float32 reference (75.4%)", { "text-anchor": "end", fill: C.muted, "font-size": 10.5, "font-style": "italic" });

    // Polyline: Cycles per inference (orange) & Accuracy (blue)
    const cycPath = DATA.map((d, i) => `${i === 0 ? "M" : "L"}${X(i).toFixed(1)} ${Yc(d.cyc).toFixed(1)}`).join(" ");
    const accPath = DATA.map((d, i) => `${i === 0 ? "M" : "L"}${X(i).toFixed(1)} ${Ya(d.acc).toFixed(1)}`).join(" ");
    svgEl("path", { d: cycPath, fill: "none", stroke: C.orange, "stroke-width": 2.6 }, g);
    svgEl("path", { d: accPath, fill: "none", stroke: C.blue, "stroke-width": 2.6 }, g);

    // Points + labels
    DATA.forEach((d, i) => {
      const x = X(i), yc = Yc(d.cyc), ya = Ya(d.acc);
      svgTxt(g, x, m.t + plotH + 18, d.bits + "-bit", { "text-anchor": "middle", fill: C.fg, "font-size": 12, "font-weight": d.bits === 6 || d.bits === 2 ? 700 : 500 });

      const gc = svgEl("g", { style: "cursor:pointer" }, g);
      svgEl("circle", { cx: x, cy: yc, r: 5.5, fill: C.orange, stroke: "#FFFFFF", "stroke-width": 1.8 }, gc);
      svgTxt(gc, x + 7, yc - 7, d.sp.toFixed(1) + "×", { fill: C.fg, "font-size": 11, "font-weight": 700 });
      svgTxt(gc, x, yc + 18, d.uJ + " µJ", { "text-anchor": "middle", fill: C.muted, "font-size": 10.5 });
      svgTip(gc, `${d.bits}-bit: ${d.cyc.toLocaleString()} cycles (${d.sp.toFixed(1)}× vs 16-bit), ${d.uJ} µJ in 45 nm`);

      const ga = svgEl("g", { style: "cursor:pointer" }, g);
      svgEl("circle", { cx: x, cy: ya, r: 5.5, fill: C.blue, stroke: "#FFFFFF", "stroke-width": 1.8 }, ga);
      if (d.bits === 6 || d.bits === 4 || d.bits === 2) {
        svgTxt(ga, x, ya + (d.bits === 2 ? 17 : -10), d.acc.toFixed(1) + "%", { "text-anchor": "middle", fill: C.blue, "font-size": 10.5, "font-weight": 600 });
      }
      svgTip(ga, `${d.bits}-bit CIFAR-10 accuracy: ${d.acc.toFixed(2)}% (float32: 75.4%)`);
    });

    svgTxt(g, m.l + plotW / 2, H - 8, "Operand bit width set in software (Type-1 instructions)", { "text-anchor": "middle", fill: C.muted, "font-size": 12 });
    const midY = m.t + plotH / 2;
    svgTxt(g, 16, midY, "Cycles per inference (lower is better)", { "text-anchor": "middle", fill: C.orange, "font-size": 11.5, "font-weight": 600, transform: `rotate(-90 16 ${midY})` });
    svgTxt(g, W - 14, midY, "Test accuracy (higher is better)", { "text-anchor": "middle", fill: C.blue, "font-size": 11.5, "font-weight": 600, transform: `rotate(90 ${W - 14} ${midY})` });
  }

  /* ================================================================== 9. PixelRNN Pipeline Widget */
  function initPixelRnnPipeline() {
    const cv = $("cs-pipe-cv");
    if (!cv || cv.dataset.csReady) return;
    cv.dataset.csReady = "1";

    const { ctx, w, h } = hidpi(cv, 2);
    const speedSel = $("cs-pipe-link");
    const clkSel = $("cs-pipe-clk");
    const arrSel = $("cs-pipe-arr");
    const sumEl = $("cs-pipe-sum");
    const barsEl = $("cs-pipe-bars");
    const replayBtn = $("cs-pipe-replay");

    const LIPS = [94,98,97,91,76,70,79,81,86,77,85,150,188,164,164,154,99,98,98,96,92,84,77,85,96,101,130,180,190,177,164,159,103,98,98,96,92,86,79,85,97,128,167,168,170,170,158,144,94,94,98,95,93,85,82,101,110,133,163,160,142,148,154,136,85,86,89,93,96,95,104,121,119,125,177,189,171,147,131,127,80,83,88,103,121,133,149,160,155,169,231,242,236,193,134,118,83,89,105,125,130,126,144,188,202,185,184,175,189,211,183,131,94,109,120,111,90,76,80,95,115,87,70,73,80,99,141,130,93,97,82,73,71,63,57,56,52,49,50,54,54,52,53,56,54,52,58,59,47,43,45,46,48,47,49,39,35,50,58,76,72,58,60,57,43,39,47,50,54,52,45,40,76,97,93,109,88,80,75,82,73,56,52,52,51,54,62,109,139,94,91,91,84,82,72,72,85,86,85,91,98,121,133,139,103,81,83,97,82,88,79,67,70,81,93,104,108,120,113,86,69,77,92,97,79,84,86,78,65,64,69,75,78,76,68,64,71,87,90,81,75,77,86,87,80,71,64,64,63,61,64,72,81,84,80,75];
    const SIZES = [64, 128, 256, 512];
    const DEC = { 64: 0.0168, 128: 0.0684, 256: 0.2716, 512: 1.1493 };
    const MHZ = { "45nm": 375, fpga: 200 };
    const N0 = 64, RAW0 = 65536, OUT0 = 3584, CPU0 = 0.531, CYC = 46628 - 792;   // CPU0: the encoder on a Jetson Nano (10 W) at 64 x 64, ms

    let activeSize = 64;
    let curModel = null;

    const msf = (v) => (v < 1 ? v.toFixed(3) : v < 10 ? v.toFixed(2) : v.toFixed(1)) + " ms";

    function calc(n) {
      const gbps = +speedSel.value;
      const clk = clkSel.value;
      const arr = arrSel.value;
      const k = (n / N0) ** 2;
      const ppe = arr === "proto" ? Math.max(1, k) : 1;
      const linkMs = (b) => (b * 8) / (gbps * 1e9) * 1e3;
      const rawB = RAW0 * k, outB = OUT0 * k;
      const tLinkRaw = linkMs(rawB), tLinkOut = linkMs(outB);
      const tCpu = CPU0 * k;
      const tArr = (CYC / (MHZ[clk] * 1e6)) * 1e3 * ppe;
      const tDec = DEC[n];
      return {
        n, rawB, outB, tLinkRaw, tLinkOut, tCpu, tArr, tDec,
        convTotal: tLinkRaw + tCpu + tDec,
        pixTotal: tArr + tLinkOut + tDec,
      };
    }

    function update() {
      curModel = calc(activeSize);
      const sp = curModel.convTotal / curModel.pixTotal;
      const red = Math.round(curModel.rawB / curModel.outB);
      if (sumEl) {
        sumEl.innerHTML =
          `At <strong>${curModel.n} × ${curModel.n}</strong> (16-frame sequence, ${speedSel.value} Gb/s link), encoding inside the sensor sends ` +
          `<strong>${red}× less data</strong> (${(curModel.outB / 1024).toFixed(1)} KB vs. ${(curModel.rawB / 1024).toFixed(0)} KB) and reaches a decision ` +
          `<strong>${sp.toFixed(1)}× sooner</strong> (<strong>${msf(curModel.pixTotal)}</strong> vs. ${msf(curModel.convTotal)}).`;
      }
      if (barsEl) {
        barsEl.innerHTML = SIZES.map((sz) => {
          const m = calc(sz);
          const mx = Math.max(m.convTotal, m.pixTotal);
          const pct = (v) => Math.max(1, (v / mx) * 100).toFixed(1) + "%";
          return `<div class="cs-pipe-size${sz === activeSize ? " is-active" : ""}" data-sz="${sz}">
            <div class="cs-pipe-size__top"><strong>${sz} × ${sz}</strong><span>${(m.convTotal / m.pixTotal).toFixed(1)}× faster</span></div>
            <div class="cs-pipe-row">
              <div class="cs-pipe-row__lbl"><span>Off-sensor (Jetson Nano)</span><span>${msf(m.convTotal)}</span></div>
              <div class="cs-pipe-track">
                <div class="cs-pipe-seg" style="width:${pct(m.tLinkRaw)};background:#5A85B5" title="MIPI link: ${msf(m.tLinkRaw)}"></div>
                <div class="cs-pipe-seg" style="width:${pct(m.tCpu)};background:${C.orange}" title="Jetson Nano encoder: ${msf(m.tCpu)}"></div>
                <div class="cs-pipe-seg" style="width:${pct(m.tDec)};background:#9CA3AF" title="Host decoder: ${msf(m.tDec)}"></div>
              </div>
            </div>
            <div class="cs-pipe-row">
              <div class="cs-pipe-row__lbl"><span>In-sensor (Cereals)</span><span>${msf(m.pixTotal)}</span></div>
              <div class="cs-pipe-track">
                <div class="cs-pipe-seg" style="width:${pct(m.tArr)};background:${C.blue}" title="Cereals array: ${msf(m.tArr)}"></div>
                <div class="cs-pipe-seg" style="width:${pct(m.tLinkOut)};background:#5A85B5" title="Latent link: ${msf(m.tLinkOut)}"></div>
                <div class="cs-pipe-seg" style="width:${pct(m.tDec)};background:#9CA3AF" title="Host decoder: ${msf(m.tDec)}"></div>
              </div>
            </div>
          </div>`;
        }).join("");
      }
    }

    if (barsEl) {
      barsEl.addEventListener("click", (e) => {
        const card = e.target.closest(".cs-pipe-size");
        if (!card) return;
        activeSize = +card.dataset.sz;
        update();
      });
    }
    [speedSel, clkSel, arrSel].forEach((el) => el && el.addEventListener("change", update));
    update();

    const F = 16, PX = 5.5, FS = F * PX;
    const LAT = ["#2266B0", "#7A4FA0", "#C8641E", "#14907A", "#4393C3", "#B43C3C", "#E08214", "#1A9850"];
    const WORDS = [["one", 0.07], ["two", 0.12], ["three", 0.72], ["four", 0.09]];
    const SER = 3.6, FLY = 0.45, PERIOD = 8.4;
    const T1 = { enc: [SER + FLY, SER + FLY + 0.7], dec: [SER + FLY + 0.9, SER + FLY + 1.6] };
    const T2 = { enc: [0.2, 0.9], fly: [1.0, 1.9], dec: [2.0, 2.7] };
    const X = { sensor: [12, 294], link: [294, 480], proc: [480, 988] };
    const ROWS = [32, 246], rowH = 168;
    const prog = (t, [a, b]) => Math.max(0, Math.min(1, (t - a) / (b - a)));

    function lbl(txt, x, y, opt = {}) {
      ctx.fillStyle = opt.col ?? C.muted;
      ctx.font = opt.font ?? "12px IBM Plex Sans, Arial";
      ctx.textAlign = opt.align ?? "left";
      ctx.fillText(txt, x, y);
    }
    function drawFrames(x0, y0, vis) {
      for (const k of [2, 1]) {
        ctx.fillStyle = "#E6E9EE"; ctx.fillRect(x0 + 4 * k, y0 - 4 * k, FS, FS);
        ctx.strokeStyle = C.border; ctx.lineWidth = 1; ctx.strokeRect(x0 + 4 * k + 0.5, y0 - 4 * k + 0.5, FS - 1, FS - 1);
      }
      for (let i = 0; i < F * F; i++) {
        ctx.fillStyle = vis && !vis(i) ? "#FFFFFF" : grey(LIPS[i]);
        ctx.fillRect(x0 + (i % F) * PX, y0 + ((i / F) | 0) * PX, PX, PX);
      }
      ctx.strokeStyle = C.border; ctx.strokeRect(x0 + 0.5, y0 + 0.5, FS - 1, FS - 1);
    }
    function drawChip(x0, x1, top, name) {
      ctx.fillStyle = "#F8FAFC"; ctx.fillRect(x0, top, x1 - x0, rowH);
      ctx.strokeStyle = "#CBD5E1"; ctx.lineWidth = 1.2; ctx.setLineDash([5, 4]);
      ctx.strokeRect(x0 + 0.5, top + 0.5, x1 - x0 - 1, rowH - 1); ctx.setLineDash([]);
      lbl(name, x0 + 10, top + 17, { col: C.fg, font: "600 12px IBM Plex Sans, Arial" });
    }
    function drawNet(x0, cy, wd, narrow, active, kind) {
      const l = narrow ? 84 : 36, r = narrow ? 36 : 84;
      ctx.beginPath(); ctx.moveTo(x0, cy - l / 2); ctx.lineTo(x0 + wd, cy - r / 2);
      ctx.lineTo(x0 + wd, cy + r / 2); ctx.lineTo(x0, cy + l / 2); ctx.closePath();
      ctx.fillStyle = active ? "#FDF0E6" : "#EEF2F7"; ctx.fill();
      ctx.strokeStyle = active ? C.orange : C.border; ctx.lineWidth = 1.4; ctx.stroke();
      lbl("neural", x0 + wd / 2, cy - 3, { col: C.fg, font: "600 11px IBM Plex Sans, Arial", align: "center" });
      lbl(kind, x0 + wd / 2, cy + 11, { col: C.fg, font: "600 11px IBM Plex Sans, Arial", align: "center" });
    }
    function drawLatent(x, cy, upto = 8) {
      for (let k = 0; k < upto; k++) { ctx.fillStyle = LAT[k]; ctx.fillRect(x, cy - 36 + k * 9, 10, 8); }
    }
    function drawDec(x0, cy, on) {
      WORDS.forEach(([word, p], k) => {
        const y = cy - 34 + k * 18;
        lbl(word, x0 + 36, y + 10, { col: on && word === "three" ? C.fg : C.muted, align: "right", font: (on && word === "three" ? "600 " : "") + "11.5px IBM Plex Sans, Arial" });
        ctx.strokeStyle = C.rule; ctx.lineWidth = 1; ctx.strokeRect(x0 + 42.5, y + 1.5, 84, 11);
        if (on) { ctx.fillStyle = word === "three" ? C.teal : "#CBD5E1"; ctx.fillRect(x0 + 43, y + 2, 83 * p, 10); }
      });
    }
    function drawLink(cy, col, text) {
      ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(X.link[0], cy); ctx.lineTo(X.link[1], cy); ctx.stroke();
      lbl(text, (X.link[0] + X.link[1]) / 2, cy - 13, { col, font: "600 11.5px IBM Plex Sans, Arial", align: "center" });
      lbl("off-chip link (MIPI)", (X.link[0] + X.link[1]) / 2, cy + 23, { align: "center", font: "11px IBM Plex Sans, Arial" });
    }

    let t0 = performance.now();
    if (replayBtn) replayBtn.addEventListener("click", () => { t0 = performance.now(); if (reduced) draw(PERIOD - 0.5); });

    function draw(t) {
      ctx.clearRect(0, 0, w, h);
      lbl("Conventional pipeline: stream all 16 frames to host", 12, 20, { col: C.fg, font: "700 13px IBM Plex Sans, Arial" });
      lbl("Near-sensor Cereals pipeline: encode beside pixels, stream only compact latent", 12, ROWS[1] - 12, { col: C.teal, font: "700 13px IBM Plex Sans, Arial" });

      // Top row
      let top = ROWS[0], cy = top + rowH / 2 + 8, fy = cy - FS / 2;
      drawChip(X.sensor[0], X.sensor[1], top, "image sensor");
      drawChip(X.proc[0], X.proc[1], top, "host processor");
      const sent = Math.min(F * F, Math.floor(Math.max(0, t) / SER * F * F));
      drawFrames(28, fy);
      if (sent < F * F) { ctx.strokeStyle = C.orange; ctx.lineWidth = 2; ctx.strokeRect(28 + (sent % F) * PX, fy + ((sent / F) | 0) * PX, PX, PX); }
      lbl("16 frames in sensor", 28, fy + FS + 18, { font: "11px IBM Plex Sans, Arial" });
      lbl("pixel-by-pixel", 142, cy - 4, { font: "11px IBM Plex Sans, Arial" });
      lbl("serial readout", 142, cy + 10, { font: "11px IBM Plex Sans, Arial" });
      drawLink(cy, C.orange, "every raw pixel");
      for (let i = 0; i < sent; i++) {
        const p = (t - (i / (F * F)) * SER) / FLY;
        if (p >= 0 && p < 1) {
          const x = X.link[0] + p * (X.link[1] - X.link[0] - 8);
          ctx.fillStyle = grey(LIPS[i]); ctx.fillRect(x, cy - 4, 8, 8);
          ctx.strokeStyle = C.orange; ctx.lineWidth = 1; ctx.strokeRect(x, cy - 4, 8, 8);
        }
      }
      drawFrames(498, fy, (i) => t - (i / (F * F)) * SER >= FLY);
      lbl("rebuilt in DRAM", 498, fy + FS + 18, { font: "11px IBM Plex Sans, Arial" });
      const e1 = prog(t, T1.enc), d1 = prog(t, T1.dec);
      drawNet(612, cy, 72, true, e1 > 0 && e1 < 1, "encoder");
      if (e1 >= 1) drawLatent(692, cy);
      drawNet(710, cy, 72, false, d1 > 0 && d1 < 1, "decoder");
      drawDec(802, cy, d1 >= 1);
      lbl("spoken word", 814, cy - 44, { font: "11px IBM Plex Sans, Arial" });
      if (t >= T1.dec[1] && curModel) lbl(`decision: ${msf(curModel.convTotal)}`, 810, fy + FS + 18, { col: C.orange, font: "700 12px IBM Plex Sans, Arial" });

      // Bottom row
      top = ROWS[1]; cy = top + rowH / 2 + 8; fy = cy - FS / 2;
      drawChip(X.sensor[0], X.sensor[1], top, "sensor + Cereals compute layer");
      drawChip(X.proc[0], X.proc[1], top, "host processor");
      const e2 = prog(t, T2.enc), f2 = prog(t, T2.fly), d2 = prog(t, T2.dec);
      drawFrames(28, fy);
      if (e2 > 0 && e2 < 1) { ctx.strokeStyle = C.teal; ctx.lineWidth = 2; ctx.strokeRect(29, fy + 1, FS - 2, FS - 2); }
      lbl("recurrent state stays local", 28, fy + FS + 18, { font: "11px IBM Plex Sans, Arial" });
      drawNet(156, cy, 72, true, e2 > 0 && e2 < 1, "encoder");
      if (e2 >= 1) drawLatent(240, cy, f2 >= 1 ? 0 : 8 - Math.min(8, Math.ceil(f2 * 10.2)));
      drawLink(cy, C.teal, "compact latent only");
      if (f2 > 0 && f2 < 1) {
        for (let k = 0; k < 8; k++) {
          const p = (f2 * 10.2 - k) / 2.2;
          if (p > 0 && p < 1) { ctx.fillStyle = LAT[k]; ctx.fillRect(X.link[0] + p * (X.link[1] - X.link[0] - 10), cy - 5, 10, 10); }
        }
      }
      drawLatent(498, cy, f2 >= 1 ? 8 : Math.max(0, Math.min(8, Math.floor(f2 * 10.2 - 2.2) + 1)));
      lbl("latent", 492, cy + 50, { font: "11px IBM Plex Sans, Arial" });
      drawNet(526, cy, 72, false, d2 > 0 && d2 < 1, "decoder");
      drawDec(618, cy, d2 >= 1);
      lbl("spoken word", 630, cy - 44, { font: "11px IBM Plex Sans, Arial" });
      if (t >= T2.dec[1] && curModel) lbl(`decision: ${msf(curModel.pixTotal)}`, 626, fy + FS + 18, { col: C.teal, font: "700 12px IBM Plex Sans, Arial" });
      lbl("Only the lightweight", 796, cy - 4, { font: "12px IBM Plex Sans, Arial" });
      lbl("decoder runs on host.", 796, cy + 12, { font: "12px IBM Plex Sans, Arial" });
    }

    if (reduced) {
      draw(PERIOD - 0.5);
    } else {
      let running = true;
      const io = "IntersectionObserver" in window ? new IntersectionObserver((es) => { running = es[0].isIntersecting; }, { threshold: 0.05 }) : null;
      if (io) io.observe(cv);
      function tick(now) {
        if (running) draw(((now - t0) / 1000) % PERIOD);
        requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    }
  }

  /* ================================================================== 9b. Interactive fViT Explorer */
  function initFvitExplorer() {
    const pipeSvg = $("cs-fvit-pipe-svg");
    const accSvg = $("cs-fvit-acc-svg");
    const perfSvg = $("cs-fvit-perf-svg");
    if (!pipeSvg || !accSvg || !perfSvg || pipeSvg.dataset.csReady) return;
    pipeSvg.dataset.csReady = "1";

    const passGroup = $("cs-fvit-passes");
    const metGroup = $("cs-fvit-metric");
    const readout = $("cs-fvit-readout");

    // Exact native pass sweep from fvit_accuracy.json (613 COCO, 16,384 SA-1B crops)
    const ACC = [
      { p: 1, cocoFp: 0.5354, cocoI8: 0.5334, saFp: 0.5833, saI8: 0.5682 },
      { p: 2, cocoFp: 0.5589, cocoI8: 0.5530, saFp: 0.6319, saI8: 0.6186 },
      { p: 3, cocoFp: 0.5725, cocoI8: 0.5647, saFp: 0.6593, saI8: 0.6424 },
      { p: 4, cocoFp: 0.5844, cocoI8: 0.5694, saFp: 0.6711, saI8: 0.6524 },
      { p: 5, cocoFp: 0.5846, cocoI8: 0.5718, saFp: 0.6741, saI8: 0.6543 },
      { p: 6, cocoFp: 0.5840, cocoI8: 0.5686, saFp: 0.6745, saI8: 0.6539 },
    ];

    // Exact measured/modelled fViT-3 and fViT-6 from figure_values.csv; linear interpolation for intermediate passes
    const P3 = { a53: [1.551, 1.486], n10: [0.930, 4.259], o15: [0.410, 1.177], fpga: [0.951, 2.466], p45: [0.530, 0.534] };
    const P6 = { a53: [3.020, 2.870], n10: [1.744, 8.020], o15: [0.762, 2.247], fpga: [1.743, 4.579], p45: [0.952, 0.838] };
    const interp = (a, b, p) => a + ((p - 3) / 3) * (b - a);

    let selPass = 6;
    let selMetric = "mJ";

    function renderPipe() {
      pipeSvg.innerHTML = "";
      const g = svgEl("g", {}, pipeSvg);

      // Helper for crisp architectural box
      const box = (x, y, w, h, fill, stroke, rx = 4) =>
        svgEl("rect", { x, y, width: w, height: h, rx, fill, stroke, "stroke-width": 1.3 }, g);
      const arrow = (x1, x2, y, label, col = C.muted) => {
        svgEl("line", { x1, x2: x2 - 7, y1: y, y2: y, stroke: col, "stroke-width": 1.8 }, g);
        svgEl("polygon", { points: `${x2},${y} ${x2 - 8},${y - 4.5} ${x2 - 8},${y + 4.5}`, fill: col }, g);
        if (label) svgTxt(g, (x1 + x2) / 2, y - 8, label, { "text-anchor": "middle", "font-size": 10.5, fill: col, "font-weight": 600 });
      };

      // Stage 1: Foveated 120x120 crop (3 concentric token rings)
      box(12, 20, 140, 134, "#FAFAFB", C.rule);
      svgTxt(g, 82, 38, "1. Foveated Crop", { "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: C.fg });
      const fx = 42, fy = 48, fs = 80;
      svgEl("rect", { x: fx, y: fy, width: fs, height: fs, fill: "#EEF2F6", stroke: "#2F6F4E", "stroke-width": 1.5 }, g);
      for (let k = 1; k < 5; k++) {
        svgEl("line", { x1: fx + k * 16, x2: fx + k * 16, y1: fy, y2: fy + fs, stroke: "#2F6F4E", "stroke-width": 0.8 }, g);
        svgEl("line", { x1: fx, x2: fx + fs, y1: fy + k * 16, y2: fy + k * 16, stroke: "#2F6F4E", "stroke-width": 0.8 }, g);
      }
      svgEl("rect", { x: fx + 16, y: fy + 16, width: 48, height: 48, fill: "#DFE9F5", stroke: C.blue, "stroke-width": 1.4 }, g);
      svgEl("rect", { x: fx + 24, y: fy + 24, width: 32, height: 32, fill: "#FBEBED", stroke: C.orange, "stroke-width": 1.4 }, g);
      for (let k = 1; k < 4; k++) {
        svgEl("line", { x1: fx + 24 + k * 8, x2: fx + 24 + k * 8, y1: fy + 24, y2: fy + 56, stroke: C.orange, "stroke-width": 0.6 }, g);
        svgEl("line", { x1: fx + 24, x2: fx + 56, y1: fy + 24 + k * 8, y2: fy + 24 + k * 8, stroke: C.orange, "stroke-width": 0.6 }, g);
      }
      svgEl("circle", { cx: fx + 40, cy: fy + 40, r: 3.5, fill: C.orange, stroke: "#FFFFFF", "stroke-width": 1.2 }, g);
      svgTxt(g, 82, 144, "120² RGB · 43.2 KB", { "text-anchor": "middle", "font-size": 10.5, fill: C.muted });

      arrow(156, 208, 86, "100 tokens");

      // Stage 2: On-array 10x10 Patch Array + Looped Transformer (Block A + Block B x (P-1))
      box(210, 12, 530, 152, "#F8FAFD", C.blue);
      svgTxt(g, 226, 32, "2. Cereals 10 × 10 Patch Array (1 token/patch · 400 shared int8 MAC lanes)", { "font-size": 12.5, "font-weight": 600, fill: C.fg });

      // Mini 10x10 patch grid on left inside Stage 2
      const gx0 = 228, gy0 = 46, gs = 9.2;
      for (let r = 0; r < 10; r++) {
        for (let c = 0; c < 10; c++) {
          const fine = r >= 1 && r <= 8 && c >= 1 && c <= 8;
          const mid = r === 0 || r === 9 || c === 0 || c === 9;
          svgEl("rect", {
            x: gx0 + c * gs, y: gy0 + r * gs, width: gs - 1.2, height: gs - 1.2, rx: 1,
            fill: fine ? "#D4E3F4" : (mid ? "#E8EDF3" : "#EFF1F4"),
            stroke: C.blue, "stroke-width": 0.4,
          }, g);
        }
      }
      svgTxt(g, gx0 + 46, 152, "100 patches · 82.9 KB int8 weights on-chip", { "text-anchor": "middle", "font-size": 10, fill: C.muted });

      // Looped pass chain on right inside Stage 2
      const bx0 = 348, by0 = 56, bw = 54, bg = 9;
      for (let i = 1; i <= 6; i++) {
        const active = i <= selPass;
        const isA = i === 1;
        const bx = bx0 + (i - 1) * (bw + bg);
        const fill = !active ? "#FFFFFF" : (isA ? C.orange : C.blue);
        const stroke = !active ? C.rule : (isA ? C.orange : C.blue);
        const tcol = !active ? C.faint : "#FFFFFF";
        box(bx, by0, bw, 46, fill, stroke, 3);
        svgTxt(g, bx + bw / 2, by0 + 20, isA ? "Blk A" : "Blk B", { "text-anchor": "middle", "font-size": 11.5, "font-weight": 700, fill: tcol });
        svgTxt(g, bx + bw / 2, by0 + 35, `pass ${i}`, { "text-anchor": "middle", "font-size": 9.5, fill: active ? "rgba(255,255,255,0.85)" : C.faint });
        if (i < 6) {
          svgEl("line", { x1: bx + bw + 1, x2: bx + bw + bg - 2, y1: by0 + 23, y2: by0 + 23, stroke: i < selPass ? C.fg : C.rule, "stroke-width": 1.4 }, g);
        }
      }
      // Cycle split bar below the blocks
      const barX = 348, barY = 120, barW = 370;
      const segs = [
        ["I/O & weights 36%", 0.368, "#646A73"],
        ["MAC lanes 30%", 0.299, C.blue],
        ["Layout 22%", 0.224, C.orange],
        ["Other", 0.109, "#CBD2DB"],
      ];
      let curX = barX;
      segs.forEach(([lbl, frac, col]) => {
        const sw = barW * frac;
        svgEl("rect", { x: curX, y: barY, width: sw - 1, height: 15, rx: 1.5, fill: col }, g);
        if (sw > 60) svgTxt(g, curX + sw / 2, barY + 11, lbl, { "text-anchor": "middle", "font-size": 9.5, "font-weight": 600, fill: "#FFFFFF" });
        curX += sw;
      });
      svgTxt(g, barX + barW / 2, 152, "Array cycle share · 5.6× faster with 4 MAC lanes/patch (+5% die area)", { "text-anchor": "middle", "font-size": 10, fill: C.muted });

      arrow(744, 804, 86, "1.6 KB (27×)", C.orange);

      // Stage 3: Compact 1.6 KB Latent -> Host Decoder
      box(808, 20, 180, 134, "#FAFAFB", C.rule);
      svgTxt(g, 898, 38, "3. Latent → Mask", { "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: C.fg });
      const row = ACC[selPass - 1];
      svgTxt(g, 898, 66, "SA-1B mIoU", { "text-anchor": "middle", "font-size": 10.5, fill: C.muted });
      svgTxt(g, 898, 86, `${row.saI8.toFixed(3)}`, { "text-anchor": "middle", "font-size": 19, "font-weight": 700, fill: C.blue });
      svgTxt(g, 898, 102, `(float32: ${row.saFp.toFixed(3)})`, { "text-anchor": "middle", "font-size": 10.5, fill: C.muted });
      svgTxt(g, 898, 126, `COCO: ${row.cocoI8.toFixed(3)} (fp32 ${row.cocoFp.toFixed(3)})`, { "text-anchor": "middle", "font-size": 10.5, "font-weight": 600, fill: C.fg });
      svgTxt(g, 898, 144, "0 mismatches / 74.3M int8 ops", { "text-anchor": "middle", "font-size": 9.5, fill: C.muted });
    }

    function renderAcc() {
      accSvg.innerHTML = "";
      const W = 490, H = 250, m = { l: 48, r: 18, t: 18, b: 42 };
      const plotW = W - m.l - m.r, plotH = H - m.t - m.b;
      const X = (p) => m.l + ((p - 1) / 5) * plotW;
      const Y = (v) => m.t + plotH - ((v - 0.50) / 0.20) * plotH;
      const g = svgEl("g", {}, accSvg);

      [0.50, 0.55, 0.60, 0.65, 0.70].forEach((v) => {
        svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: v === 0.50 ? C.fg : C.grid }, g);
        svgTxt(g, m.l - 7, Y(v) + 4, v.toFixed(2), { "text-anchor": "end", "font-size": 10.5, fill: C.muted });
      });
      svgEl("line", { x1: m.l, x2: m.l, y1: m.t, y2: m.t + plotH, stroke: C.fg }, g);

      // Selected pass vertical highlight
      svgEl("line", { x1: X(selPass), x2: X(selPass), y1: m.t, y2: m.t + plotH, stroke: "#D4E1F0", "stroke-width": 14 }, g);
      svgEl("line", { x1: X(selPass), x2: X(selPass), y1: m.t, y2: m.t + plotH, stroke: C.blue, "stroke-dasharray": "3 3" }, g);

      const drawSeries = (key, col, dashed) => {
        const d = ACC.map((r, i) => `${i === 0 ? "M" : "L"}${X(r.p).toFixed(1)} ${Y(r[key]).toFixed(1)}`).join(" ");
        svgEl("path", { d, fill: "none", stroke: col, "stroke-width": dashed ? 1.7 : 2.5, "stroke-dasharray": dashed ? "5 3" : "" }, g);
        ACC.forEach((r) => {
          const active = r.p === selPass;
          const pt = svgEl("circle", {
            cx: X(r.p), cy: Y(r[key]), r: active ? 5.2 : 3.2,
            fill: dashed ? "#FFFFFF" : col, stroke: col, "stroke-width": 1.8, style: "cursor:pointer",
          }, g);
          svgTip(pt, `Pass ${r.p}: ${key} = ${r[key].toFixed(3)}`);
          pt.addEventListener("click", () => setPass(r.p));
        });
      };

      drawSeries("saFp", C.blue, true);
      drawSeries("saI8", C.blue, false);
      drawSeries("cocoFp", C.orange, true);
      drawSeries("cocoI8", C.orange, false);

      ACC.forEach((r) => {
        svgTxt(g, X(r.p), m.t + plotH + 17, String(r.p), {
          "text-anchor": "middle", "font-size": 11, "font-weight": r.p === selPass ? 700 : 400, fill: r.p === selPass ? C.blue : C.muted,
        });
      });
      svgTxt(g, m.l + plotW / 2, H - 6, "Looped passes (Block A + Block B × (P−1))", { "text-anchor": "middle", "font-size": 11, fill: C.muted });
      svgTxt(g, 13, m.t + plotH / 2, "Segmentation mIoU", { "text-anchor": "middle", "font-size": 11, fill: C.muted, transform: `rotate(-90 13 ${m.t + plotH / 2})` });

      // Inline series legend
      svgTxt(g, W - m.r - 4, Y(0.684), "SA-1B (16,384 crops): solid = int8, dashed = fp32", { "text-anchor": "end", "font-size": 10, fill: C.blue, "font-weight": 600 });
      svgTxt(g, W - m.r - 4, Y(0.514), "COCO (613 crops): solid = int8, dashed = fp32", { "text-anchor": "end", "font-size": 10, fill: C.orange, "font-weight": 600 });
    }

    function renderPerf() {
      perfSvg.innerHTML = "";
      const isEn = selMetric === "mJ";
      const idx = isEn ? 1 : 0;
      const items = [
        { k: "a53",  n: "Arm A53 ×4",      v: interp(P3.a53[idx],  P6.a53[idx],  selPass), col: "#9CA3AF" },
        { k: "n10",  n: "Jetson Nano 10 W",v: interp(P3.n10[idx],  P6.n10[idx],  selPass), col: "#6B7280" },
        { k: "o15",  n: "Jetson Orin 15 W",v: interp(P3.o15[idx],  P6.o15[idx],  selPass), col: "#374151" },
        { k: "fpga", n: "Cereals (FPGA)",  v: interp(P3.fpga[idx], P6.fpga[idx], selPass), col: C.orange },
        { k: "p45",  n: "Cereals 45 nm*",  v: interp(P3.p45[idx],  P6.p45[idx],  selPass), col: C.blue },
      ];
      const W = 470, H = 250, m = { l: 122, r: 62, t: 16, b: 40 };
      const plotW = W - m.l - m.r, plotH = H - m.t - m.b;
      const maxV = Math.max(...items.map((d) => d.v)) * 1.12;
      const X = (v) => m.l + (v / maxV) * plotW;
      const stepY = plotH / items.length;
      const g = svgEl("g", {}, perfSvg);

      svgEl("line", { x1: m.l, x2: m.l, y1: m.t, y2: m.t + plotH, stroke: C.fg }, g);
      svgEl("line", { x1: m.l, x2: W - m.r, y1: m.t + plotH, y2: m.t + plotH, stroke: C.fg }, g);
      items.forEach((d, i) => {
        const y = m.t + i * stepY + 6;
        const bh = stepY - 12;
        svgTxt(g, m.l - 8, y + bh / 2 + 4, d.n, {
          "text-anchor": "end", "font-size": 11.5,
          "font-weight": d.k === "fpga" || d.k === "p45" ? 600 : 400,
          fill: d.k === "fpga" || d.k === "p45" ? C.fg : C.muted,
        });
        const w = Math.max(2, X(d.v) - m.l);
        const rc = svgEl("rect", {
          x: m.l, y, width: w, height: bh, rx: 2,
          fill: d.k === "p45" ? "#E6EEF7" : d.col,
          stroke: d.k === "p45" ? C.blue : "none",
          "stroke-width": d.k === "p45" ? 1.6 : 0,
        }, g);
        const txt = d.v.toFixed(2) + (isEn ? " mJ" : " ms");
        svgTxt(g, m.l + w + 6, y + bh / 2 + 4, txt, {
          "font-size": 11, "font-weight": d.k === "fpga" || d.k === "p45" ? 700 : 500, fill: d.k === "p45" ? C.blue : (d.k === "fpga" ? C.orange : C.muted),
        });
        svgTip(rc, `${d.n} (${selPass} passes): ${txt}`);
      });
      const note = selPass === 3 || selPass === 6 ? "measured / modelled" : "interpolated between 3 & 6 passes";
      svgTxt(g, m.l + plotW / 2, H - 8, (isEn ? "Energy above idle per crop (mJ, lower is better)" : "Median latency per crop (ms, lower is better)") + ` · ${note}`, {
        "text-anchor": "middle", "font-size": 10.2, fill: C.muted,
      });
    }

    function updateAll() {
      if (passGroup) passGroup.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", +b.dataset.p === selPass));
      if (metGroup) metGroup.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b.dataset.m === selMetric));
      const row = ACC[selPass - 1];
      const ms45 = interp(P3.p45[0], P6.p45[0], selPass);
      const mJ45 = interp(P3.p45[1], P6.p45[1], selPass);
      const msFp = interp(P3.fpga[0], P6.fpga[0], selPass);
      if (readout) {
        readout.textContent = `Pass ${selPass}: ${msFp.toFixed(2)} ms FPGA · ${ms45.toFixed(2)} ms / ${mJ45.toFixed(2)} mJ (45 nm) · SA-1B ${row.saI8.toFixed(3)} mIoU`;
      }
      renderPipe();
      renderAcc();
      renderPerf();
    }

    function setPass(p) { selPass = p; updateAll(); }
    if (passGroup) {
      passGroup.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (b) setPass(+b.dataset.p);
      });
    }
    if (metGroup) {
      metGroup.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        selMetric = b.dataset.m;
        updateAll();
      });
    }
    updateAll();
  }

  function initSimTabs() {
    const seg = $("cs-sim-mode");
    const root = $("cs-sim-tabs");
    if (!seg || !root || seg.dataset.csReady) return;
    seg.dataset.csReady = "1";
    seg.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      const target = b.dataset.sim;
      seg.querySelectorAll("button").forEach((x) => x.classList.toggle("is-active", x === b));
      root.querySelectorAll(".cs-sim-pane").forEach((p) => p.classList.toggle("is-hidden", p.dataset.sim !== target));
    });
  }

  function initAll() {
    initPlayers();
    initWorkloadSwitcher();
    initSimTabs();
    initConceptExplorer();
    initHeroScatter();
    initInSensorChart();
    initBenchmarkExplorer();
    initPrecisionChart();
    initPixelRnnPipeline();
    initFvitExplorer();
    initBreakdown();
    initSmallCereals();
    initPpaToy();
  }

  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(initAll);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initAll);
  else initAll();
})();
