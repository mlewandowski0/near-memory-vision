/* Hero of the landing page: a short guided tour of the array, with a timeline the reader can
   pause, click and drag.

     Array       60 x 60 processing elements showing the name
     Element     one element as a block diagram: memory, 1-bit ALU, four neighbours, shared multipliers
     Resolution  its memory split between 4, 9 or 16 image locations: 120, 180, 240 a side
     Compute     one location's 64 bits: copy the east neighbour, subtract; the array shows the edges
     Tracking    Descriptor-in-Pixel feature tracking (real frames and tracks)
     Flow        pyramidal Lucas-Kanade optical flow of a synthetic scene (the model's flow fields)
     More        pointer to the rest of the page

   Array to Compute are an illustration computed in the browser, not the simulator. Tracking and
   Flow play real data: input frames with the output of the bit-exact models of the array
   (assets/hero/, made by tools/docs/make_hero_dip.py and make_hero_flow.py). */
(function () {
  "use strict";
  var A = 720, W = 1320, MAXR = 240, BITS_PE = 1024;
  var FLOW_GAIN = 120, FLOW_FULL = 0.6;   // stored levels per pixel/frame (as in make_hero_flow.py); pixels/frame drawn at full colour
  var NAVY = [23, 58, 99], ORANGE = [221, 122, 30], OFF = [233, 237, 242];
  var INK = "#14181F", GREY = "#7C8594", RULE = "#C9D0DA";
  var SANS = '"IBM Plex Sans", -apple-system, "Segoe UI", sans-serif', SERIF = '"Source Serif 4", Georgia, serif';

  function rgb(c, a) { return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + (a === undefined ? 1 : a) + ")"; }
  function mix(a, b, f) { return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]; }
  function ease(f) { f = Math.max(0, Math.min(1, f)); return f * f * (3 - 2 * f); }

  function nameImage(R) {                    // the name, white on black, R x R
    var c = document.createElement("canvas");
    c.width = R; c.height = R;
    var g = c.getContext("2d", { willReadFrequently: true });
    g.fillStyle = "#000"; g.fillRect(0, 0, R, R);
    var size = R / 4;
    g.font = "600 " + size + "px " + SERIF;
    size = size * (R * 0.82) / g.measureText("Cereals").width;
    g.font = "600 " + size + "px " + SERIF;
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillStyle = "#fff"; g.fillText("Cereals", R / 2, R / 2 + R / 80);
    var d = g.getImageData(0, 0, R, R).data, img = new Uint8Array(R * R);
    for (var i = 0; i < R * R; i++) img[i] = d[i * 4];
    return img;
  }

  function start(cv, lCaption, lCredit, ui) {
    var g = cv.getContext("2d");
    var layer = document.createElement("canvas"); layer.width = A; layer.height = A;
    var lg = layer.getContext("2d"), pix = lg.createImageData(A, A), buf = pix.data, i;
    for (i = 3; i < buf.length; i += 4) buf[i] = 255;

    var imgs = { 60: nameImage(60), 120: nameImage(120), 180: nameImage(180), 240: nameImage(240) };
    var EDGES = new Uint8Array(240 * 240);                      // |pixel - east neighbour|
    for (var y = 0; y < 240; y++) for (var x = 0; x < 239; x++) EDGES[y * 240 + x] = Math.abs(imgs[240][y * 240 + x] - imgs[240][y * 240 + x + 1]);

    /* The element the diagram magnifies, and one of its 16 pixels: on the right-hand edge of a
       letter near the end of the name, so that pixel and east neighbour differ. */
    var KX = 50, KY = 30, HL = 5, VA = 200, VB = 40;
    (function () {
      var I = imgs[240];
      for (var ex = 57; ex > 30; ex--) for (var ey = 26; ey < 34; ey++) for (var q = 0; q < 16; q++) {
        var px = ex * 4 + q % 4, py = ey * 4 + (q / 4 | 0), a = I[py * 240 + px], b = I[py * 240 + px + 1];
        if (a > 120 && a < 235 && b > 8 && a - b > 60) { KX = ex; KY = ey; HL = q; VA = a; VB = b; return; }
      }
    })();
    var VC = (VA - VB) & 255;

    /* ---- state ---- */
    var R = 60, cur = new Float32Array(MAXR * MAXR), tgt = new Float32Array(MAXR * MAXR);
    var S = {};                                                 // discrete part of the scene
    var KEYS = ["ox", "ring", "mem", "alu", "news", "mul", "block", "card", "photo", "tint"];
    var P = {}, G = {}, pulse = 0;                  // eased values and their goals
    KEYS.forEach(function (k) { P[k] = 0; G[k] = 0; });
    var dip = null, flow = null;

    function setR(nr) {
      if (nr === R) return;
      var old = cur.slice(0, R * R), oR = R; R = nr;
      for (var y = 0; y < R; y++) for (var x = 0; x < R; x++)
        cur[y * R + x] = old[Math.min(oR - 1, y * oR / R | 0) * oR + Math.min(oR - 1, x * oR / R | 0)];
    }
    function show(values) { for (var j = 0; j < R * R; j++) tgt[j] = values[j] / 255; }

    var masks = {};
    function mask(cs) {
      if (masks[cs]) return masks[cs];
      var m = new Float32Array(cs * cs), rad = cs * 0.43, c = (cs - 1) / 2;
      for (var v = 0; v < cs; v++) for (var u = 0; u < cs; u++)
        m[v * cs + u] = cs <= 4 ? 1 : Math.max(0, Math.min(1, rad - Math.sqrt((u - c) * (u - c) + (v - c) * (v - c)) + 0.5));
      return (masks[cs] = m);
    }

    function drawArray() {
      var cs = A / R, m = mask(cs), ph = P.photo, on = mix(NAVY, ORANGE, P.tint);
      for (var y = 0; y < R; y++) for (var x = 0; x < R; x++) {
        var v = cur[y * R + x], grey = v * 255;
        var r = OFF[0] + (on[0] - OFF[0]) * v, gg = OFF[1] + (on[1] - OFF[1]) * v, b = OFF[2] + (on[2] - OFF[2]) * v;
        r += (grey - r) * ph; gg += (grey - gg) * ph; b += (grey - b) * ph;
        for (var q = 0; q < cs; q++) {
          var o = ((y * cs + q) * A + x * cs) * 4;
          for (var u = 0; u < cs; u++, o += 4) {
            var k = m[q * cs + u]; k += (1 - k) * ph;             // photographs fill the cell
            buf[o] = 255 + (r - 255) * k; buf[o + 1] = 255 + (gg - 255) * k; buf[o + 2] = 255 + (b - 255) * k;
          }
        }
      }
      lg.putImageData(pix, 0, 0);
      g.drawImage(layer, P.ox, 0);
      if (S.overlay) { g.save(); g.translate(P.ox, 0); S.overlay(); g.restore(); }
    }

    /* ---- the block diagram of one element ---- */
    var BOX = { x: 800, y: 150, w: 420, h: 440 }, STRIP = { x: 830, y: 186, w: 40, h: 368 };
    var BLK = { x: 904, y: 292, cell: 20 }, ALU = { x: 1112, y: 280, w: 84, h: 84 }, MUL = { x: 1090, y: 628, w: 124, h: 52 };
    var CX = BOX.x + BOX.w / 2, CY = BOX.y + BOX.h / 2;

    function label(str, x, y, font, colour, align) { g.font = font; g.fillStyle = colour; g.textAlign = align || "left"; g.fillText(str, x, y); }
    function hot(part) { return S.newest === part ? rgb(mix([20, 24, 31], ORANGE, pulse)) : INK; }
    function arrow(x1, y1, x2, y2, both, head) {
      var dx = x2 - x1, dy = y2 - y1, L = Math.sqrt(dx * dx + dy * dy), ux = dx / L, uy = dy / L, h = head || 8, w = h * 0.56;
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2);
      g.moveTo(x2 - ux * h - uy * w, y2 - uy * h + ux * w); g.lineTo(x2, y2); g.lineTo(x2 - ux * h + uy * w, y2 - uy * h - ux * w);
      if (both) { g.moveTo(x1 + ux * h - uy * w, y1 + uy * h + ux * w); g.lineTo(x1, y1); g.lineTo(x1 + ux * h + uy * w, y1 + uy * h - ux * w); }
      g.stroke();
    }
    function roundRect(x, y, w, h, r) {
      g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
      g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
    }

    function drawDiagram() {
      var op = S.op, V = S.V, per = Math.floor(BITS_PE / V), a = P.mem;
      if (a < 0.01) return;
      g.textBaseline = "alphabetic"; g.lineCap = "round"; g.lineJoin = "round";

      // which element: a small square on the array, two guide lines to the diagram
      var ex = P.ox + KX * 12, ey = KY * 12;
      g.globalAlpha = a * P.ring;
      g.strokeStyle = rgb(ORANGE); g.lineWidth = 2.5; g.strokeRect(ex - 2, ey - 2, 16, 16);
      g.strokeStyle = RULE; g.lineWidth = 1.2;
      g.beginPath(); g.moveTo(ex + 15, ey - 2); g.lineTo(BOX.x, BOX.y + 6); g.moveTo(ex + 15, ey + 14); g.lineTo(BOX.x, BOX.y + BOX.h - 6); g.stroke();

      g.globalAlpha = a;
      label("ONE PROCESSING ELEMENT", BOX.x, 52, "500 17px " + SANS, GREY);
      g.fillStyle = "#FFFFFF"; g.strokeStyle = INK; g.lineWidth = 2;
      roundRect(BOX.x, BOX.y, BOX.w, BOX.h, 12); g.fill(); g.stroke();

      // memory: one strip, V equal shares; the navy sliver in each share is a stored 8-bit pixel
      var share = STRIP.h / V;
      for (var s = 0; s < V; s++) {
        var sy = STRIP.y + s * share, sh = share - (V > 1 ? 3 : 0);
        g.fillStyle = "#E9EDF2"; g.fillRect(STRIP.x, sy, STRIP.w, sh);
        g.fillStyle = rgb(NAVY); g.fillRect(STRIP.x, sy, STRIP.w, Math.max(3, 8 / per * share));
        if (S.newest === "split" && pulse > 0.02) { g.strokeStyle = rgb(ORANGE, pulse); g.lineWidth = 1.5; g.strokeRect(STRIP.x - 0.5, sy - 0.5, STRIP.w + 1, sh + 1); }
      }
      if (S.hl >= 0 && P.block > 0.02) {
        g.globalAlpha = a * P.block; g.strokeStyle = rgb(ORANGE); g.lineWidth = 2;
        g.strokeRect(STRIP.x - 3, STRIP.y + S.hl * share - 3, STRIP.w + 6, share + 3);
        g.globalAlpha = a;
      }
      label("memory", STRIP.x + STRIP.w + 16, STRIP.y + 20, "500 23px " + SANS, hot("mem"));
      label(V === 1 ? "1 image location, 1,024 bits" : V + " image locations, " + per + " bits each", STRIP.x + STRIP.w + 16, STRIP.y + 48, "400 19px " + SANS,
            S.newest === "split" ? rgb(mix([124, 133, 148], ORANGE, pulse)) : GREY);

      // ALU
      if (P.alu > 0.01) {
        g.globalAlpha = a * P.alu;
        var busy = op && op.type === "sub" && op.k < 8;
        g.strokeStyle = RULE; g.lineWidth = 1.5;
        g.beginPath(); g.moveTo(P.block > 0.5 ? BLK.x + 8 * BLK.cell : STRIP.x + STRIP.w, ALU.y + ALU.h / 2); g.lineTo(ALU.x, ALU.y + ALU.h / 2); g.stroke();
        g.fillStyle = busy ? rgb(ORANGE, 0.14) : "#FFFFFF"; g.strokeStyle = busy ? rgb(ORANGE) : hot("alu"); g.lineWidth = 2;
        roundRect(ALU.x, ALU.y, ALU.w, ALU.h, 8); g.fill(); g.stroke();
        label("ALU", ALU.x + ALU.w / 2, ALU.y + 40, "600 24px " + SANS, hot("alu"), "center");
        label("1 bit", ALU.x + ALU.w / 2, ALU.y + 65, "400 18px " + SANS, GREY, "center");
      }
      // four neighbours
      if (P.news > 0.01) {
        g.globalAlpha = a * P.news;
        var east = op && op.type === "copy" && op.k < 8;
        [[0, -1, "N"], [1, 0, "E"], [0, 1, "S"], [-1, 0, "W"]].forEach(function (d) {
          var bx = CX + d[0] * BOX.w / 2, by = CY + d[1] * BOX.h / 2, on = east && d[2] === "E";
          g.strokeStyle = on ? rgb(ORANGE) : hot("news"); g.lineWidth = 2;
          arrow(bx + d[0] * 7, by + d[1] * 7, bx + d[0] * 36, by + d[1] * 36, true);
          g.fillStyle = on ? rgb(ORANGE) : rgb(NAVY); g.beginPath(); g.arc(bx + d[0] * 50, by + d[1] * 50, 9, 0, 6.2832); g.fill();
          label(d[2], bx + d[0] * 50 + (d[0] ? 0 : 22), by + d[1] * 50 + (d[0] ? 32 : 7), "500 18px " + SANS, GREY, "center");
        });
      }
      // shared multipliers: outside the element, dashed
      if (P.mul > 0.01) {
        g.globalAlpha = a * P.mul;
        g.strokeStyle = hot("mul"); g.lineWidth = 2; g.setLineDash([6, 5]);
        g.beginPath(); g.moveTo(ALU.x + ALU.w / 2, ALU.y + ALU.h); g.lineTo(ALU.x + ALU.w / 2, MUL.y); g.stroke();
        roundRect(MUL.x, MUL.y, MUL.w, MUL.h, 8); g.stroke(); g.setLineDash([]);
        label("× int8", MUL.x + MUL.w / 2, MUL.y + 34, "600 22px " + SANS, hot("mul"), "center");
        label("shared by 36 elements", MUL.x + MUL.w / 2, MUL.y + MUL.h + 26, "400 18px " + SANS, GREY, "center");
      }
      // one pixel's 64 bits: rows a, b, c of 8 cells, least significant bit on the left
      if (P.block > 0.01 && S.hl >= 0) {
        g.globalAlpha = a * P.block;
        var c = BLK.cell, n = { a: 8, b: S.nb, c: S.nc }, vals = { a: VA, b: VB, c: VC };
        g.fillStyle = "#FFFFFF"; g.fillRect(BLK.x - 6, BLK.y - 6, 8 * c + 10, 8 * c + 10);
        g.strokeStyle = rgb(ORANGE); g.lineWidth = 2; g.strokeRect(BLK.x - 6, BLK.y - 6, 8 * c + 9, 8 * c + 9);
        ["a", "b", "c"].forEach(function (name, row) {
          for (var k = 0; k < 8; k++) {
            var X = BLK.x + k * c, Y = BLK.y + row * c, written = k < n[name], fresh = op && op.row === name && k === op.k;
            if (written || (fresh && op.f > 0.6)) g.fillStyle = (vals[name] >> k) & 1 ? rgb(fresh ? ORANGE : NAVY) : fresh ? rgb(ORANGE, 0.25) : "#DCE2EA";
            else g.fillStyle = "#F4F6F9";
            g.fillRect(X, Y, c - 3, c - 3);
          }
          if (name === "a" || n[name] > 0 || (op && op.row === name)) label(name, BLK.x - 14, BLK.y + row * c + 14, "italic 400 21px " + SERIF, INK, "right");
        });
        for (var row = 3; row < 8; row++) for (var k2 = 0; k2 < 8; k2++) { g.fillStyle = "#F4F6F9"; g.fillRect(BLK.x + k2 * c, BLK.y + row * c, c - 3, c - 3); }
        label("one location: 64 bits", BLK.x - 6, BLK.y - 18, "400 18px " + SANS, GREY);
        if (S.eq) label(S.eq, BLK.x - 6, BLK.y + 8 * c + 40, "italic 400 25px " + SERIF, INK);
        if (op && op.k < 8) {                                        // the bit position being processed
          var rows = op.type === "sub" ? 3 : 1, top = op.type === "sub" ? 0 : 1;
          g.strokeStyle = rgb(ORANGE); g.lineWidth = 2;
          g.lineWidth = 2.5; g.strokeRect(BLK.x + op.k * c - 3, BLK.y + top * c - 3, c + 3, rows * c + 3);
          if (op.type === "sub") {                                   // two bits to the ALU, one back
            var wy = ALU.y + ALU.h / 2, x1 = BLK.x + 8 * c + 8, x2 = ALU.x - 6, f = op.f;
            if (f < 0.45) { var t = ease(f / 0.45); g.fillStyle = rgb(NAVY); g.beginPath(); g.arc(x1 + (x2 - x1) * t, wy - 8, 5.5, 0, 6.2832); g.fill(); g.beginPath(); g.arc(x1 + (x2 - x1) * t, wy + 8, 5.5, 0, 6.2832); g.fill(); }
            else if (f > 0.55) { var t2 = ease((f - 0.55) / 0.45); g.fillStyle = rgb(ORANGE); g.beginPath(); g.arc(x2 + (x1 - x2) * t2, wy, 6, 0, 6.2832); g.fill(); }
          } else {                                                   // a bit arrives from the east neighbour
            var t3 = ease(op.f / 0.6); g.fillStyle = rgb(ORANGE);
            if (op.f < 0.6) { g.beginPath(); g.arc(BOX.x + BOX.w + 50 - 46 * t3, CY, 6, 0, 6.2832); g.fill(); }
          }
        }
      }
      g.globalAlpha = 1;
    }

    function drawCard() {
      var c = S.card, a = P.card, cx = CX;
      if (!c || a < 0.01) return;
      g.globalAlpha = a; g.textBaseline = "alphabetic";
      c.title.forEach(function (t, n) { label(t, cx, 236 + n * 60, "600 54px " + SERIF, INK, "center"); });
      var y = 236 + c.title.length * 60 + 84;
      if (c.big) { label(c.big, cx, y, "600 108px " + SANS, rgb(NAVY), "center"); label(c.unit, cx, y + 44, "400 25px " + SANS, INK, "center"); y += 104; }
      if (c.sub) label(c.sub, cx, y, "400 21px " + SANS, GREY, "center");
      if (c.wheel) {                                             // the legend of the flow colours
        var wy = y + 78, rad = 36;
        for (var k = 0; k < 72; k++) {
          var a0 = k / 72 * 6.2832, col = hue(Math.cos(a0 + 0.0436), Math.sin(a0 + 0.0436));
          var gr = g.createRadialGradient(cx, wy, 0, cx, wy, rad);
          gr.addColorStop(0, "#FFFFFF"); gr.addColorStop(1, "rgb(" + (col[0] | 0) + "," + (col[1] | 0) + "," + (col[2] | 0) + ")");
          g.fillStyle = gr; g.beginPath(); g.moveTo(cx, wy); g.arc(cx, wy, rad, a0 - 0.01, a0 + 0.0973); g.closePath(); g.fill();
        }
        label("colour and arrows: direction of motion", cx, wy + rad + 30, "400 17px " + SANS, GREY, "center");
      }
      if (c.down) { g.strokeStyle = rgb(NAVY); g.lineWidth = 3; g.lineCap = "round"; arrow(cx, y - 50, cx, y + 20); }
      g.globalAlpha = 1;
    }

    function draw() {
      g.fillStyle = "#FFFFFF"; g.fillRect(0, 0, W, A);
      drawArray(); drawDiagram(); drawCard();
    }

    /* ---- overlays of the two applications ---- */
    var TRACK_COLS = ["#DD7A1E", "#1D4E89", "#3CA03C", "#B4329B", "#1FA3C8", "#E2B21C", "#D9484E", "#5A85B5"];
    function dipOverlay() {                                    // a few features, each with its whole path, fading with age
      var f = dip.shown, sc = A / 240;
      if (f < 0) return;
      g.lineCap = "round"; g.lineJoin = "round";
      var now = dip.tracks[f], q, b, pos, pts;
      for (q = 0; q < now.length; q += 3) {
        var id = now[q], col = TRACK_COLS[id % TRACK_COLS.length];
        pts = [[(now[q + 1] + 0.5) * sc, (now[q + 2] + 0.5) * sc]];
        for (b = 1; f - b >= 0; b++) { pos = dip.byId[f - b][id]; if (!pos) break; pts.push([(pos[0] + 0.5) * sc, (pos[1] + 0.5) * sc]); }
        for (var pass = 0; pass < 2; pass++) {
          g.strokeStyle = pass ? col : "#FFFFFF"; g.lineWidth = pass ? 3.5 : 6.5;
          for (b = pts.length - 1; b > 0; b--) {               // oldest first, so the newest part lies on top
            g.globalAlpha = P.photo * (pass ? Math.max(0.6, 1 - b / 80) : Math.max(0.45, 0.9 - b / 80));
            g.beginPath(); g.moveTo(pts[b][0], pts[b][1]); g.lineTo(pts[b - 1][0], pts[b - 1][1]); g.stroke();
          }
        }
        g.globalAlpha = P.photo;
        g.fillStyle = "#FFFFFF"; g.beginPath(); g.arc(pts[0][0], pts[0][1], 9, 0, 6.2832); g.fill();
        g.fillStyle = col; g.beginPath(); g.arc(pts[0][0], pts[0][1], 6.5, 0, 6.2832); g.fill();
      }
      g.globalAlpha = 1;
    }
    /* Flow, drawn the usual way: colour for direction (hue) and speed (strength), and an arrow
       at every third element. Both are the measured field; nothing is thresholded but arrows
       shorter than a few screen pixels. */
    function hue(u, v) {                                       // direction on the screen to a colour
      var h = (Math.atan2(v, u) / 6.2832 + 1) % 1 * 6, i = h | 0, f = h - i, q = 255 * (1 - f), t = 255 * f;
      return i === 0 ? [255, t, 0] : i === 1 ? [q, 255, 0] : i === 2 ? [0, 255, t] : i === 3 ? [0, q, 255] : i === 4 ? [t, 0, 255] : [255, 0, q];
    }
    var tint = document.createElement("canvas"); tint.width = tint.height = 60;
    var tg = tint.getContext("2d"), tpix = tg.createImageData(60, 60);
    function flowOverlay() {
      var f = flow.shown;
      if (f < 0) return;
      var F = flow.fields[f], cell = A / 60, full = FLOW_GAIN * FLOW_FULL, j, x, y, m;
      for (j = 0; j < 3600; j++) {
        var c = hue(F[j * 2], F[j * 2 + 1]);
        m = Math.min(1, Math.sqrt(F[j * 2] * F[j * 2] + F[j * 2 + 1] * F[j * 2 + 1]) / full);
        tpix.data[j * 4] = c[0]; tpix.data[j * 4 + 1] = c[1]; tpix.data[j * 4 + 2] = c[2]; tpix.data[j * 4 + 3] = 185 * m;
      }
      tg.putImageData(tpix, 0, 0);
      g.globalAlpha = P.photo; g.imageSmoothingEnabled = true;
      g.drawImage(tint, 0, 0, 60, 60, 0, 0, A, A);
      g.lineCap = "round"; g.lineJoin = "round";
      for (var pass = 0; pass < 2; pass++) {                   // a white halo, then the arrow
        g.strokeStyle = pass ? INK : "rgba(255,255,255,0.85)"; g.lineWidth = pass ? 2 : 4.5;
        for (y = 1; y < 60; y += 3) for (x = 1; x < 60; x += 3) {
          j = (y * 60 + x) * 2;
          var len = Math.sqrt(F[j] * F[j] + F[j + 1] * F[j + 1]) / FLOW_GAIN * 60;     // 60 screen pixels per pixel/frame
          if (len < 9) continue;
          var cx = (x + 0.5) * cell, cy = (y + 0.5) * cell, dx = F[j] / FLOW_GAIN * 30, dy = F[j + 1] / FLOW_GAIN * 30;
          arrow(cx - dx, cy - dy, cx + dx, cy + dy, false, Math.min(7, len * 0.3));
        }
      }
      g.globalAlpha = 1;
    }
    function playFrames(data, size, local, ms) {
      var n = data.frames.length, f = Math.min(n - 1, Math.floor(local / ms * n)), fr = data.frames[f], j;
      data.shown = f;
      if (local >= 900) for (j = 0; j < size * size; j++) cur[j] = tgt[j] = fr[j] / 255;
      else for (j = 0; j < size * size; j++) tgt[j] = fr[j] / 255;       // ease in from the previous picture
    }

    /* ---- timeline: every step sets the whole scene, so the reader can jump anywhere ---- */
    var steps = [], CH = ["Array", "Element", "Resolution", "Compute", "Tracking", "Flow", "More"];
    function step(ms, chapter, caption, credit, fn, tick) { steps.push({ ms: ms, ch: chapter, caption: caption, credit: credit, fn: fn, tick: tick }); }
    function scene(r, goals, state) {
      setR(r);
      KEYS.forEach(function (k) { G[k] = 0; });
      S = { V: 1, hl: -1, newest: null, nb: 0, nc: 0, op: null, eq: "", card: S.card || null, overlay: null };
      var key;
      for (key in goals) G[key] = goals[key];
      for (key in state) S[key] = state[key];
      if (S.newest) pulse = 1;
    }
    var ALLPARTS = { ring: 1, mem: 1, alu: 1, news: 1, mul: 1 };
    function withParts(more) { var o = {}, k; for (k in ALLPARTS) o[k] = 1; for (k in more) o[k] = more[k]; return o; }

    step(1500, 0, "60 × 60 processing elements.", "",
         function () { scene(60, { ox: (W - A) / 2 }, {}); show(imgs[60]); });

    [["mem", 3000, "Each element processes one image location and has 1,024 bits of memory."],
     ["alu", 2400, "A 1-bit ALU computes on that memory, one bit per cycle."],
     ["news", 2400, "Links to four neighbours move data across the array."],
     ["mul", 2800, "Every 36 elements share four int8 multipliers for neural networks."]].forEach(function (pt, n) {
      step(pt[1], 1, pt[2], "", function () {
        var goals = { ring: 1, mem: 1 };
        if (n >= 1) goals.alu = 1; if (n >= 2) goals.news = 1; if (n >= 3) goals.mul = 1;
        scene(60, goals, { newest: pt[0] }); show(imgs[60]);
      });
    });

    [[120, 4, 3600, 256], [180, 9, 3400, 113], [240, 16, 3800, 64]].forEach(function (rv) {
      step(rv[2], 2, "Chosen when writing the program: " + rv[1] + " image locations per element, " + rv[3] + " bits each, " + rv[0] + " × " + rv[0] + ".", "", function () { scene(rv[0], withParts({}), { V: rv[1], newest: "split" }); show(imgs[rv[0]]); });
    });

    var C_CMP = "Arithmetic is bit-serial. Copy a neighbour, subtract: edges, at all 57,600 image locations at once.", k;
    step(2800, 3, C_CMP, "", function () { scene(240, withParts({ block: 1 }), { V: 16, hl: HL }); show(imgs[240]); });
    for (k = 0; k < 8; k++) (function (k) {
      step(330, 3, C_CMP, "",
           function () { scene(240, withParts({ block: 1 }), { V: 16, hl: HL, nb: k, eq: "b ← east neighbour", op: { type: "copy", row: "b", k: k, f: 0 } }); show(imgs[240]); },
           function (local, ms) { S.op.f = local / ms; });
    })(k);
    step(700, 3, C_CMP, "", function () { scene(240, withParts({ block: 1 }), { V: 16, hl: HL, nb: 8, eq: "b ← east neighbour" }); show(imgs[240]); });
    for (k = 0; k < 8; k++) (function (k) {
      step(460, 3, C_CMP, "",
           function () { scene(240, withParts({ block: 1 }), { V: 16, hl: HL, nb: 8, nc: k, eq: "c = a − b", op: { type: "sub", row: "c", k: k, f: 0 } }); show(imgs[240]); },
           function (local, ms) { S.op.f = local / ms; });
    })(k);
    step(4200, 3, C_CMP, "", function () { scene(240, withParts({ block: 1, tint: 1 }), { V: 16, hl: HL, nb: 8, nc: 8, eq: "c = a − b" }); show(EDGES); });

    step(11000, 4, "Feature tracking with Descriptor-in-Pixel at 240 × 240.",
         "Output of the bit-exact model on a 1,000 frames-per-second render of two drones (Isaac Sim). Drawn: the longest-lived features that move; a feature lost for a few frames keeps its track.",
         function () {
           scene(240, { card: 1, photo: dip ? 1 : 0 }, { overlay: dip ? dipOverlay : null,
                 card: { title: ["Feature", "tracking"], big: "4,050", unit: "frames per second", sub: "on a 249 USD FPGA board" } });
           if (dip) dip.shown = -1; else show(imgs[240]);
         },
         function (local, ms) { if (dip) { if (!S.overlay) { S.overlay = dipOverlay; G.photo = 1; } playFrames(dip, 240, local, ms); } });

    step(8000, 5, "Dense optical flow with pyramidal Lucas–Kanade at 180 × 180.",
         "Output of the bit-exact model on a fixed camera above a roundabout (video: Wikimedia Commons, CC0).",
         function () {
           scene(180, { card: 1, photo: flow ? 1 : 0 }, { overlay: flow ? flowOverlay : null,
                 card: { title: ["Optical", "flow"], big: "1,900", unit: "flow fields per second", sub: "on a 249 USD FPGA board", wheel: true } });
           if (flow) flow.shown = -1; else show(imgs[180]);
         },
         function (local, ms) { if (flow) { if (!S.overlay) { S.overlay = flowOverlay; G.photo = 1; } playFrames(flow, 180, local, ms); } });

    step(3800, 6, "Depth from focus, a vision transformer and CNNs run on the same array.", "",
         function () { scene(60, { card: 1 }, { card: { title: ["More below"], down: true } }); show(imgs[60]); });

    /* ---- data of the two applications ---- */
    (function load() {
      var baseUrl = cv.getAttribute("data-assets");
      if (!baseUrl || !window.fetch) return;
      function sheet(url, size, done) {
        var im = new Image();
        im.onload = function () {
          var c = document.createElement("canvas"); c.width = im.width; c.height = im.height;
          var cg = c.getContext("2d", { willReadFrequently: true }); cg.drawImage(im, 0, 0);
          var cols = im.width / size, n = cols * (im.height / size), out = [];
          for (var f = 0; f < n; f++) out.push(cg.getImageData((f % cols) * size, Math.floor(f / cols) * size, size, size).data);
          done(out);
        };
        im.src = url;
      }
      function grey(rgba) { var o = new Uint8Array(rgba.length / 4); for (var j = 0; j < o.length; j++) o[j] = rgba[j * 4]; return o; }
      sheet(baseUrl + "dip_frames.jpg", 240, function (fr) {
        fetch(baseUrl + "dip_tracks.json").then(function (r) { return r.json(); }).then(function (meta) {
          var byId = meta.frames.map(function (t) { var m = {}; for (var q = 0; q < t.length; q += 3) m[t[q]] = [t[q + 1], t[q + 2]]; return m; });
          dip = { frames: fr.map(grey), tracks: meta.frames, byId: byId, shown: -1 };
        }).catch(function () {});
      });
      sheet(baseUrl + "flow_frames.jpg", 180, function (fr) {
        sheet(baseUrl + "flow_field.png", 60, function (fl) {
          flow = { frames: fr.map(grey), shown: -1,
                   fields: fl.map(function (d) { var o = new Int16Array(60 * 60 * 2); for (var j = 0; j < 3600; j++) { o[j * 2] = d[j * 4] - 128; o[j * 2 + 1] = d[j * 4 + 1] - 128; } return o; }) };
        });
      });
    })();

    /* ---- transport ---- */
    var starts = [], total = 0, chStart = [], chDur = [];
    steps.forEach(function (st) { starts.push(total); if (chStart[st.ch] === undefined) { chStart[st.ch] = total; chDur[st.ch] = 0; } chDur[st.ch] += st.ms; total += st.ms; });

    var still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var T = 0, si = -1, playing = !still, last = 0, fills = [], segs = [];

    function apply(snap) {
      var n = 0;
      while (n < steps.length - 1 && T >= starts[n] + steps[n].ms) n++;
      var st = steps[n];
      if (n !== si || snap) {
        si = n; st.fn();
        if (lCaption.textContent !== st.caption) lCaption.textContent = st.caption;
        if (lCredit.textContent !== st.credit) lCredit.textContent = st.credit;
      }
      if (st.tick) st.tick(T - starts[n], st.ms);
      if (snap) { for (var j = 0; j < R * R; j++) cur[j] = tgt[j]; KEYS.forEach(function (k) { P[k] = G[k]; }); pulse = 0; }
      for (var c = 0; c < CH.length; c++) {
        if (fills[c]) fills[c].style.width = (Math.max(0, Math.min(1, (T - chStart[c]) / chDur[c])) * 100).toFixed(1) + "%";
        if (segs[c]) segs[c].classList.toggle("is-on", c === st.ch);
      }
    }
    function seek(t) { T = Math.max(0, Math.min(total - 1, t)); apply(true); draw(); }
    function setPlaying(on) {
      playing = on;
      if (ui.play) { ui.play.textContent = on ? "❚❚" : "▶"; ui.play.setAttribute("aria-label", on ? "Pause the animation" : "Play the animation"); }
      if (on) { last = 0; requestAnimationFrame(frame); }
    }
    if (ui.timeline) {
      CH.forEach(function (name, c) {
        var b = document.createElement("button");
        b.type = "button"; b.className = "cs-hero-seg"; b.style.flexGrow = chDur[c];
        b.setAttribute("aria-label", "Go to: " + name);
        var fill = document.createElement("i"), lab = document.createElement("span");
        lab.textContent = name; b.appendChild(fill); b.appendChild(lab);
        function at(ev) { var r = b.getBoundingClientRect(); return chStart[c] + Math.max(0, Math.min(0.999, (ev.clientX - r.left) / r.width)) * chDur[c]; }
        b.addEventListener("pointerdown", function (ev) { b.setPointerCapture(ev.pointerId); b.dataset.drag = "1"; seek(at(ev)); });
        b.addEventListener("pointermove", function (ev) { if (b.dataset.drag) seek(at(ev)); });
        b.addEventListener("pointerup", function () { delete b.dataset.drag; });
        b.addEventListener("pointercancel", function () { delete b.dataset.drag; });
        b.addEventListener("keydown", function (ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); seek(chStart[c]); } });
        ui.timeline.appendChild(b); fills.push(fill); segs.push(b);
      });
    }
    if (ui.play) ui.play.addEventListener("click", function () { setPlaying(!playing); });

    function frame(now) {
      if (!playing || !document.body.contains(cv)) return;
      var dt = last ? Math.min(64, now - last) : 0; last = now;
      T += dt; if (T >= total) T = 0;
      apply(false);
      var e = 1 - Math.exp(-dt / 300), eo = 1 - Math.exp(-dt / 420), j;
      for (j = 0; j < R * R; j++) cur[j] += (tgt[j] - cur[j]) * e;
      KEYS.forEach(function (k) { P[k] += (G[k] - P[k]) * (k === "ox" ? eo : e); });
      pulse *= Math.exp(-dt / 900);
      draw();
      requestAnimationFrame(frame);
    }
    seek(still ? chStart[2] - 1 : 0);
    setPlaying(playing);
  }

  function init() {
    var cv = document.getElementById("cs-hero-array");
    var l1 = document.getElementById("cs-hero-note"), l2 = document.getElementById("cs-hero-mem");
    if (!cv || !l1 || !l2 || cv.dataset.on) return;
    cv.dataset.on = "1";
    var ui = { timeline: document.getElementById("cs-hero-timeline"), play: document.getElementById("cs-hero-play") };
    var go = function () { start(cv, l1, l2, ui); };
    if (document.fonts && document.fonts.load) document.fonts.load('600 20px "Source Serif 4"').then(go, go); else go();
  }
  if (window.document$ && window.document$.subscribe) window.document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
