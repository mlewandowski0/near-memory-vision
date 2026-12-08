/* Cereals documentation: chapter links for videos and small interactive widgets.
   Widgets are placed by the {{ widget("name") }} macro (tools/docs/mkdocs_hooks.py) as
   <div class="ll-widget" data-widget="name" data-base="../">. No dependencies. */
(function () {
  "use strict";

  const M = 1024;            // bits of local memory per PE in the evaluated configuration
  const PALETTE = ["#2266B0", "#C8641E", "#14907A", "#7A4FA0", "#B43C3C", "#4393C3",
                   "#D6604D", "#1A9850", "#9970AB", "#E08214", "#5AAE61", "#8C510A",
                   "#3288BD", "#D53E4F", "#66A61E", "#E7298A"];

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "text") node.textContent = v;
      else if (k === "html") node.innerHTML = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v);
    }
    for (const c of [].concat(children || [])) if (c != null) node.append(c);
    return node;
  }

  /* ------------------------------------------------------------------ video chapters */
  function initVideos(root) {
    root.querySelectorAll("figure.ll-video").forEach((fig) => {
      if (fig.dataset.llReady) return;
      fig.dataset.llReady = "1";
      const video = fig.querySelector("video");
      const buttons = Array.from(fig.querySelectorAll(".ll-chapters button"));
      if (!video || !buttons.length) return;
      const times = buttons.map((b) => parseFloat(b.dataset.t));
      buttons.forEach((b, i) => b.addEventListener("click", () => {
        if (video.preload === "none") video.preload = "auto";
        video.currentTime = times[i] + 0.01;
        const p = video.play();
        if (p && p.catch) p.catch(() => {});
      }));
      video.addEventListener("timeupdate", () => {
        let current = 0;
        times.forEach((t, i) => { if (video.currentTime + 0.05 >= t) current = i; });
        buttons.forEach((b, i) => b.classList.toggle("is-current", i === current));
      });
    });
  }

  /* ------------------------------------------------------------------ memory bar */
  function bar(segments, total) {
    // segments: [{label, bits, color, title}] laid out left to right on a bar of `total` bits
    const wrap = el("div", { class: "ll-bar", role: "img",
      "aria-label": segments.map((s) => `${s.label}: ${s.bits} bits`).join(", ") });
    for (const s of segments) {
      if (s.bits <= 0) continue;
      const w = (100 * s.bits) / total;
      wrap.append(el("div", {
        style: `width:${w}%;background:${s.color || "transparent"};` + (s.color ? "" : "border-right:0;"),
        title: s.title || `${s.label}: ${s.bits} bits`,
        text: w > 4 ? s.short || "" : "",
      }));
    }
    return wrap;
  }

  /* ------------------------------------------------------------------ budget widget */
  const BUDGET_PRESETS = {
    dip: {
      label: "Descriptor-in-Pixel at 144 × 144 (production layout)",
      V: 9, reserved: 24, reservedLabel: "register region",
      vars: [["image", 8], ["shifted image", 8], ["zero", 1], ["temporary", 15], ["response", 12],
             ["blob score", 15], ["5 × 5 max", 14], ["patch max", 14], ["descriptor", 8],
             ["image descriptor", 8], ["feature, patch, masks", 6]],
      note: "From hardware/fpga/host/dip_kernels.h: 109 bits per pixel, 9 pixels per PE, 981 of the 1,000 bits outside the register region.",
    },
    image: { label: "One 8-bit image, one pixel per PE", V: 1, reserved: 0, vars: [["image", 8]] },
    conv192: {
      label: "A 3 × 3 filter at 192 × 192 (8-bit input, 12-bit output)",
      V: 16, reserved: 0, vars: [["input", 8], ["shifted input", 8], ["accumulator", 12], ["output", 12]],
      note: "An illustration: 16 pixels per PE leave 64 bits for each pixel.",
    },
    custom: { label: "Your own layout", V: 4, reserved: 0, vars: [["image", 8], ["state", 16], ["temporary", 16]] },
  };

  function initBudget(node) {
    let state = JSON.parse(JSON.stringify(BUDGET_PRESETS.dip));
    const presetSel = el("select", { "aria-label": "Preset" },
      Object.entries(BUDGET_PRESETS).map(([k, p]) => el("option", { value: k, text: p.label })));
    const vSel = el("select", { "aria-label": "Pixels per PE" },
      [1, 4, 9, 16, 25].map((v) => el("option", { value: v, text: `${v} (${48 * Math.sqrt(v)} × ${48 * Math.sqrt(v)})` })));
    const reservedIn = el("input", { type: "number", min: 0, max: M, step: 1, "aria-label": "Reserved bits" });
    const varsTable = el("table", { class: "ll-vars" });
    const out = el("div");
    const addBtn = el("button", { type: "button", text: "+ variable" });

    function render() {
      vSel.value = String(state.V);
      reservedIn.value = state.reserved;
      varsTable.replaceChildren(...state.vars.map((v, i) => el("tr", {}, [
        el("td", {}, el("i", { style: `display:inline-block;width:.7rem;height:.7rem;border-radius:.15rem;background:${PALETTE[i % PALETTE.length]}` })),
        el("td", {}, el("input", { type: "text", value: v[0], size: 16, "aria-label": "Variable name",
          oninput: (e) => { state.vars[i][0] = e.target.value; draw(); } })),
        el("td", {}, el("input", { type: "number", min: 1, max: 32 * 8, value: v[1], "aria-label": "Bits",
          oninput: (e) => { state.vars[i][1] = Math.max(0, parseInt(e.target.value || "0", 10)); draw(); } })),
        el("td", { text: "bits" }),
        el("td", {}, el("button", { type: "button", text: "×", title: "Remove",
          onclick: () => { state.vars.splice(i, 1); render(); } })),
      ])));
      draw();
    }

    function draw() {
      const perPixel = state.vars.reduce((a, v) => a + (v[1] || 0), 0);
      const used = state.V * perPixel + state.reserved;
      const fits = used <= M;
      const side = 48 * Math.sqrt(state.V);
      const segs = [];
      for (let r = 0; r < state.V; r++) {
        state.vars.forEach((v, i) => segs.push({
          label: `pixel ${r + 1}: ${v[0]}`, bits: v[1], color: PALETTE[i % PALETTE.length],
          short: state.V === 1 ? v[0] : "",
        }));
      }
      if (state.reserved) segs.push({ label: state.reservedLabel || "reserved", bits: state.reserved, color: "#8A94A6", short: "" });
      const free = M - Math.min(used, M);
      segs.push({ label: "free", bits: free, color: null });
      const scale = Math.max(M, used);
      out.replaceChildren(
        bar(segs, scale),
        el("div", { class: "ll-bar__axis" }, [el("span", { text: "address 0" }),
          el("span", { text: used > M ? `${used} bits needed` : `address ${M - 1}` })]),
        el("div", { class: "ll-legend" }, state.vars.map((v, i) => el("span", {}, [
          el("i", { style: `background:${PALETTE[i % PALETTE.length]}` }), `${v[0]} (${v[1]})`]))),
        el("p", { html:
          `<b>${state.V}</b> pixel${state.V > 1 ? "s" : ""} per PE × <b>${perPixel}</b> bits` +
          (state.reserved ? ` + <b>${state.reserved}</b> reserved` : "") +
          ` = <b>${used}</b> of ${M} bits: ` +
          (fits ? `<span class="ll-ok">fits</span>, ${M - used} bits free.`
                : `<span class="ll-bad">does not fit</span> — reduce the pixels per PE, the number of variables or their widths.`) +
          `<br>Image: <b>${side} × ${side}</b> on the 48 × 48 array. Every instruction runs once per pixel region: <b>×${state.V}</b> cycles.` +
          ` At most <b>${Math.floor((M - state.reserved) / state.V)}</b> bits per pixel at this resolution.` }),
        state.note ? el("p", { class: "ll-note", text: state.note }) : null,
      );
    }

    presetSel.addEventListener("change", () => {
      state = JSON.parse(JSON.stringify(BUDGET_PRESETS[presetSel.value]));
      render();
    });
    vSel.addEventListener("change", () => { state.V = parseInt(vSel.value, 10); draw(); });
    reservedIn.addEventListener("input", () => { state.reserved = Math.max(0, parseInt(reservedIn.value || "0", 10)); draw(); });
    addBtn.addEventListener("click", () => { state.vars.push(["new", 8]); render(); });

    node.replaceChildren(
      el("h4", { text: "Memory budget of one PE: V · Σ bᵢ ≤ M" }),
      el("div", { class: "ll-row" }, [el("span", {}, [el("label", { text: "Preset" }), presetSel])]),
      el("div", { class: "ll-row" }, [
        el("span", {}, [el("label", { text: "Pixels per PE (V)" }), vSel]),
        el("span", {}, [el("label", { text: "Reserved bits" }), reservedIn]),
      ]),
      varsTable, addBtn, out,
    );
    render();
  }

  /* ------------------------------------------------------------------ bit-plane explorer */
  // The 48 x 48 test image of the animations (docs/assets/widgets/duck48.png), embedded so that the
  // widget also works when the site is opened from local files; 285 of its pixels are below 110.
  const DUCK48 = "3uXi3NjVq5WWra2hlpiboKOlrK+0uLq3tbe6u7y9vry7urm9wmQdoci3ur3AwsPBztLOxcS/tqmZm6SZkZmipKWorK61ubu8vLy6u7u7vLu6uLa4un8uMqrHu7u8u7y9tra2sbGwpJCZjJOSnKOkqKursLW4u7y+vr28u7u6ubm5ube4v4tfIyGGxMW8vLu6usnNyMOzm5WOh5Wepaerra6zuLm9wcHAwL++vby6ubm4ubq4wJ5teigPTZ7Fxb261/L59+SznZyaoKWoq66ytbm8vsDDxMLAv76+vr67ubi4ur26ubhzhaFFDh1bmr7Gq73Euq6qs7i2tba2tbi7vr/CxcfGxMPCvrm8u7q3s7G0ub6+uryjZJu+fjURHlGLw8XGycvMx8HBwcHBv7+/wcLDxsbFxcTCwb27uru6t7eytrm5vLu8k2KaxbJ9Pxgc2NfV0s7Jx8bFw8TFxMPEw8LDwsPFxcTCwr+9uri5v7++vr26uLm7vZNjhrXBto1Wz9DOzMvKycfFxcbExMXFxMPFxMPCwsPDwr6/wL26uru+v7/Av7u5ubyjcXCWtL67zs3NzcvJycnIx8PDxcXExcXGxcTEw8C/v7++vsDBwL++vr29vb2+vru7t5RxdZGszc3NzMrKysjGyMnHxcTExMXExMXFw8C9ubu9v8DAwcHBwcC/vby7vL+/u7y1mnpxzMzNzcvJyMnIx8jJyMXFxMPCw8TDwr+8u7++urq/wMHAwMHCwcC+vbu7vLy7vbmmx8nKysrKysnIyMfGyMrKxsPDw8DBw8HGx8G9wcS+vL2+wsK/v7+/wMC/vLq5ubm7xsbGyMnKysnIx8jIxsfIzMrEwMLDwMeue11bZIi5xbu9vsDBvr2/wMDAwcC8t7e3ysnHxcbIyMjJycfGyMnHxcfKycbCyJpXT01RSUZZp8a/wcC+vLy+vr/BwL++vbq2ycvLysjExsnJyMnKyMbHx8jHyMnLs1ZTVF1eWFVLVLTFwcHCv7u8ury/v8C+vby8yMjJy8vJx8TFyMrIx8fIxsPExsXPg0dNTV5eV1dQQH7JwMLCwb69vby9vb6+v769x8fJycrLycjExMPGyMjGxMrJw765X0RGTV9TTlNMP13OxcPBwb7AwcC/vby8vb2/ycjGx8fIycnIxMPExcPIyKZyYF1gS0JBT1lMR0pGP0ONxMTCv7/AwcG/v769u7q9y8nIxsfHxcTFysrFwMSyaUpHTFFRQD5AT1NHQ0RBPDUzk8e/wMDAwMDCv7/Avry8y83MycfEw8XHyMXGxMRqSVNUWVNPPjQ9SUlAQERBPFiNt8C/v77BwcDBwL+/v7++zs3LysrHx8bDwsTDyq9QVlJTXVRMSzszOzw7P0VAVcHNxsG/v8DBwsLAv766vsK/0c7MysrIysfGxsLCyqhMVFtSWVtPTFZaRDQ0O0FGTLLIwsHEwcDBxMPDwry9w8XE0dLQzsvKyMjMysO/w7VTS1lgWVxeX2VjU0ZCQjo2K5XLw8XCxcTBwsbEwsLBwsXFzdHSz87My8rKy8fCw8ZpQ0pdZF5YWFhVT0tNTEQ/N3rCwMPIx8XJxsLEwcLHx8bG0c7Lz9LPzs3Ny8fIx8qTRUdOXltUUE9NTE5OT0tKRmWZrsDHyczJyMjDwcTFxsfI1dLOzc3O0dDNzc3MxcSpWURHUFlSTUpKSUtLTkxHRl5pgKzEyMfKzMfGxcbIycbI0NHS0MzMzs7P0NHOx8ixZk1IR0hISUpLTU1GSkxBS2RwiqvBxsbHx8jJx8jKysfJ0tLR0tTUzcvLz9POyMvIkVJJSklGQ0JCREhGSElGW22WsMHHxsXExMTJy8vLyMnM0dDS1NTU1NHNzc7Ly8vMypRYRUVHR0VEQ0ZJSUpNXIG3w8nIycbExMPCw8jLy8vL0dLU09PT09HT08rJys3Mysy2flRHQj89Oz5CREdQfLTGxsjIx8jKxMLCwMLGyczN09PT0tHR0NHS0dPRy8XFyMvOxJ+CbFtSTUpPX3WZwMjHyMfIysvJxcbHxMXKycjK0tHT0dLRz9LQ09LS083HxcnIyMzJvK+lnZebrMPNyMbKy8jJy8rHx8fHysvLzM7M0tHU0c7S0s/R0tHS0dPTzMbEw8THx8rLx8bJycnExsvLysnKzMnHyMfGyMvOz8/Q0NLSzc7O0s/S0dHS0dLU1NHPx8fHx8jIxsjMzcnGyMrJycrMzcrJx8XHycnM0dPQ0M/Lz9HR0NLS09LQ1NHT1dPV1M/Mzs3NzdHSzMvOzMvHx8zNysnGx8jLycjLz9DOz87PztHN0dTS0tHRz9PS0dPU1NTT0MzMztHOztHQzs3KzMzJyMjHyszMy8rOzsvM0NHOz9DO0NHS0dTSztTS09LT1dPU1NLNzcvN0dLQz87Oz8vJxsfJzMzLzNDQzcrL09DS0c3Q0M/Pz87Q1dTU1dXU0tPU1NPT1M7Oz9DR0NHQz83JyMnMzc3Nz9LQzs3M0tLR0dHRztDR0dDR0tLT0tbX1NPU1NPW1tbV0c7Q0M/Qz8vKys3Pzc3P0tPPzs7P1dLS0tPQ0dHP0tPQ09LU1dPS0dTS09HV19XV1dPSzs/PzMvNz8/Pzs/S0dDP0dDQ1NLU0tDT1NHS0NHT1dXT1NPN09bU1dPU09XV1NbX1tLMzM7Oz8/R0NLUz87R0dHS09PS0tXU0tLR0dLV0tLS0tLT1tTV1dLR1NLV1tbX1tbX0MzMztHU09PS0NPQztLR1NLT1dXU1dLT1NLT09PS0tbT0NPUztDW2tbU1tbW1tXV1NXQ0NTU0tXQ0tPP0dPQwNTU0tTV09XV1NTT1NHQ0tPT09LU0dXZ19fU1tjU19fS19nT09PS09PR09DS1dLSdqLO1NPU09TX1dXT09HT09HT1NTT0dfU09TW2dfW1dbV19bT09XX1NHSz9HT1dLTbmuDt9HU1dXV1tTU09TU1NPT0tPV0tLU1NTY1tHV1dXX1dTU19bX1tfR0NLS1dLUb3Fsb5zIz9XW1tTU1NXV09XS09DU1tXU1NXT1tLU1NnY1tbW1dXZ19PV2tPU0dDW";

  function initBitplanes(node) {
    const raw = atob(DUCK48);
    const px = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) px[i] = raw.charCodeAt(i);
    buildBitplanes(node, px);
  }

  function buildBitplanes(node, px) {
    const N = 48, S = 6, Z = 6;
    let sel = { x: 22, y: 26 };

    const big = el("canvas", { width: N * Z, height: N * Z, "aria-label": "48 × 48 image; click a pixel" });
    const planes = [];
    const planeGrid = el("div", { class: "ll-bp__planes" });
    for (let k = 0; k < 8; k++) {
      const c = el("canvas", { width: N * 3, height: N * 3 });
      planes.push(c);
      planeGrid.append(el("figure", {}, [c, el("figcaption", { text: `plane ${k} = bit ${k}` })]));
    }
    const colView = el("div", { class: "ll-bp__col" });
    const info = el("p");
    const word = el("div", { class: "ll-bp__word" });

    function drawBig() {
      const ctx = big.getContext("2d");
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const v = px[y * N + x];
        ctx.fillStyle = `rgb(${v},${v},${v})`;
        ctx.fillRect(x * Z, y * Z, Z, Z);
      }
      ctx.strokeStyle = "rgba(34,102,176,.55)";
      ctx.lineWidth = 1;
      for (let i = 0; i <= N; i += S) {
        ctx.beginPath(); ctx.moveTo(i * Z + .5, 0); ctx.lineTo(i * Z + .5, N * Z); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, i * Z + .5); ctx.lineTo(N * Z, i * Z + .5); ctx.stroke();
      }
      const px0 = Math.floor(sel.x / S) * S, py0 = Math.floor(sel.y / S) * S;
      ctx.strokeStyle = "#C8641E"; ctx.lineWidth = 2;
      ctx.strokeRect(px0 * Z + 1, py0 * Z + 1, S * Z - 2, S * Z - 2);
      ctx.strokeStyle = "#B43C3C"; ctx.lineWidth = 2;
      ctx.strokeRect(sel.x * Z + 1, sel.y * Z + 1, Z - 2, Z - 2);
    }

    function drawPlanes() {
      planes.forEach((c, k) => {
        const ctx = c.getContext("2d"), z = c.width / N;
        for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
          ctx.fillStyle = (px[y * N + x] >> k) & 1 ? "#1B2230" : "#FFFFFF";
          ctx.fillRect(x * z, y * z, z, z);
        }
        ctx.strokeStyle = "#B43C3C"; ctx.lineWidth = 2;
        ctx.strokeRect(sel.x * z, sel.y * z, z, z);
      });
    }

    function drawColumn() {
      const v = px[sel.y * N + sel.x];
      colView.replaceChildren(...Array.from({ length: 8 }, (_, k) => {
        const b = (v >> k) & 1;
        return el("span", { class: b ? "is-one" : "", title: `address ${k}: bit ${k}` },
          [String(b), el("small", { text: `addr ${k}` })]);
      }));
      const bits = Array.from({ length: 8 }, (_, k) => (v >> k) & 1);
      info.innerHTML = `PE (${sel.x}, ${sel.y}) holds pixel value <b>${v}</b> = ` +
        bits.map((b, k) => (b ? `2<sup>${k}</sup>` : null)).filter(Boolean).join(" + ") +
        `. Its 8-bit value lives in <b>addresses 0–7</b> of its own column, least-significant bit first.`;
      const pxp = Math.floor(sel.x / S), pyp = Math.floor(sel.y / S);
      const lx = sel.x - pxp * S, ly = sel.y - pyp * S, idx = ly * S + lx;
      const lines = [];
      for (let k = 0; k < 8; k++) {
        let row = "";
        for (let j = 0; j < S * S; j++) {
          const x = pxp * S + (j % S), y = pyp * S + Math.floor(j / S);
          const b = (px[y * N + x] >> k) & 1;
          row += j === idx ? `<b>${b}</b>` : String(b);
          if (j % S === S - 1 && j < S * S - 1) row += " ";
        }
        lines.push(`row ${k}: ${row}`);
      }
      word.innerHTML = `Physical view: the memory of patch (${pxp}, ${pyp}). Each row is one 36-bit word, ` +
        `bit k of all 36 PEs; this PE's bit is highlighted. One read of a row feeds all 36 PEs.\n\n` + lines.join("\n") +
        `\n\n(The 36 PEs are numbered row by row here, for illustration.)`;
    }

    function update() { drawBig(); drawPlanes(); drawColumn(); }
    function pick(e) {
      const r = big.getBoundingClientRect();
      sel = { x: Math.min(N - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * N))),
              y: Math.min(N - 1, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * N))) };
      update();
    }
    big.addEventListener("click", pick);
    big.addEventListener("mousemove", (e) => { if (e.buttons === 1) pick(e); });

    node.replaceChildren(
      el("h4", { text: "Bit-plane explorer: one image, eight planes, one column per PE" }),
      el("div", { class: "ll-bp" }, [
        el("div", {}, [big, el("p", { class: "ll-note", text: "Click a pixel. Blue lines: 6 × 6 patches." })]),
        el("div", {}, [planeGrid, colView, info]),
      ]),
      word,
    );
    update();
  }

  /* ------------------------------------------------------------------ static memory maps */
  // <div class="ll-memmap" data-total="1024" data-segments='[["image",8],["state",16]]'></div>
  function initMemmaps(root) {
    root.querySelectorAll(".ll-memmap[data-segments]").forEach((node) => {
      if (node.dataset.llReady) return;
      node.dataset.llReady = "1";
      let segs;
      try { segs = JSON.parse(node.dataset.segments); } catch (e) { return; }
      const total = parseInt(node.dataset.total || M, 10);
      const repeat = parseInt(node.dataset.repeat || "1", 10);
      const parts = [];
      for (let r = 0; r < repeat; r++) segs.forEach((s, i) => parts.push({
        label: s[0], bits: s[1], color: s[2] || PALETTE[i % PALETTE.length], short: repeat === 1 ? s[0] : "" }));
      const used = parts.reduce((a, s) => a + s.bits, 0);
      parts.push({ label: "free", bits: Math.max(0, total - used), color: null });
      node.replaceChildren(
        bar(parts, Math.max(total, used)),
        el("div", { class: "ll-bar__axis" }, [el("span", { text: "address 0" }), el("span", { text: `address ${total - 1}` })]),
        el("div", { class: "ll-legend" }, segs.map((s, i) => el("span", {}, [
          el("i", { style: `background:${s[2] || PALETTE[i % PALETTE.length]}` }), `${s[0]} (${s[1]})`]))),
      );
    });
  }

  const WIDGETS = { budget: initBudget, bitplanes: initBitplanes };

  function init() {
    initVideos(document);
    initMemmaps(document);
    document.querySelectorAll(".ll-widget[data-widget]").forEach((node) => {
      if (node.dataset.llReady) return;
      node.dataset.llReady = "1";
      const fn = WIDGETS[node.dataset.widget];
      if (fn) fn(node);
      else node.textContent = `Unknown widget: ${node.dataset.widget}`;
    });
  }

  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
