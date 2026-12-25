/* More picture kinds, only for the site about language models. Loaded after engine.js, runs once at build time.
   matrix  tokens  mem  batch  arch  arcs  vec  net  curve  snap  fp  pixels   (the grammar of each one stands above its function) */
(function () {
  "use strict";
  const { esc, tw, plain, wrap, wide, txt, box, svg, r1, inl, NF, EF, SF, BF, id: newId } = SDE;
  const lines = (src) => src.map((l) => l.trim()).filter(Boolean);
  const flat = (t) => String(t).replace(/\^/g, " ");
  const CLS = "ok|hot|dim|warm|cool|new|gap";
  const cellOf = (s) => { const q = s.trim().match(new RegExp(`^(.*?)(?::(${CLS}))?$`)); return { t: q[1].trim(), k: q[2] || "" }; };
  const splitCells = (s) => s.split(",").map(cellOf);

  /* ---------- matrix: tables of numbers with shaded cells, and what is done with them ----------
     [Name | text under it] options      options: heat (shade by value 0..max), heat2 (plus and minus), max=1, nonum, tight
     cols: a, b, c      rows: x, y       then one line per row: 1, 2:hot, 3
     op ×               between two matrices     br  starts a new line of matrices     note: text */
  SDE.KINDS.matrix = (src, cap) => {
    const id = newId("mx"), bands = [[]]; let cur = null; const notes = [];
    lines(src).forEach((l) => {
      let m;
      if (l === "br") { bands.push([]); cur = null; return; }
      if ((m = l.match(/^note\s*:\s*(.*)$/))) { notes.push(m[1]); return; }
      if ((m = l.match(/^op\s+(.*)$/))) { bands[bands.length - 1].push({ op: m[1] }); cur = null; return; }
      if ((m = l.match(/^\[(.*?)\]\s*(.*)$/))) { const [n, s] = m[1].split("|").map((x) => x.trim()); const mx = m[2].match(/max=([\d.]+)/); cur = { n, s: s || "", heat: /\bheat\b/.test(m[2]), heat2: /\bheat2\b/.test(m[2]), max: mx ? +mx[1] : 1, nonum: /\bnonum\b/.test(m[2]), tight: /\btight\b/.test(m[2]), cols: null, rows: null, r: [] }; bands[bands.length - 1].push(cur); return; }
      if (!cur) throw new Error("matrix line without [Name] " + l);
      if ((m = l.match(/^cols\s*:\s*(.*)$/))) { cur.cols = m[1].split(",").map((s) => s.trim()); return; }
      if ((m = l.match(/^rows\s*:\s*(.*)$/))) { cur.rows = m[1].split(",").map((s) => s.trim()); return; }
      cur.r.push(splitCells(l));
    });
    let y = 10, out = "", W = 0; const laid = [];
    bands.forEach((band) => {
      band.forEach((b) => {
        if (b.op !== undefined) { b.ls = wrap(b.op, EF, 110); b.w = Math.max(18, wide(b.ls, EF)) + 4; return; }
        const nc = Math.max(...b.r.map((r) => r.length)); b.nc = nc;
        b.r.forEach((r, i) => { if (r.length !== nc) throw new Error(`row ${i + 1} of ${b.n} has ${r.length} cells, not ${nc}`); });
        if (b.cols && b.cols.length !== nc) throw new Error(`${b.n}: ${b.cols.length} column names for ${nc} columns`);
        if (b.rows && b.rows.length !== b.r.length) throw new Error(`${b.n}: ${b.rows.length} row names for ${b.r.length} rows`);
        const f = b.tight ? EF : NF, tx = b.nonum ? 0 : Math.max(...b.r.flat().map((c) => tw(c.t, f)));
        b.cw = Math.max(b.nonum ? 24 : b.tight ? 30 : 36, tx + (b.tight ? 12 : 16), b.cols ? Math.max(...b.cols.map((c) => tw(c, SF) + 8)) : 0); b.ch = b.nonum ? 24 : b.tight ? 26 : 32;
        b.lw = b.rows ? Math.max(...b.rows.map((c) => tw(c, SF))) + 10 : 0; b.gw = b.cw * nc; b.gh = b.ch * b.r.length;
        b.nl = b.n ? wrap(b.n, BF, Math.max(150, b.gw + b.lw)) : []; b.sl = b.s ? wrap(b.s, SF, Math.max(150, b.gw + b.lw)) : [];
        b.top = b.nl.length * 18 + (b.cols ? 20 : 4); b.bot = b.sl.length ? b.sl.length * 17 + 8 : 0;
        const half = Math.max(b.gw / 2, wide(b.nl.length ? b.nl : [""], BF) / 2, b.sl.length ? wide(b.sl, SF) / 2 : 0); b.l = Math.max(b.lw + b.gw / 2, half); b.rr = half; b.w = b.l + b.rr;
      });
      const M = band.filter((b) => b.op === undefined), up = Math.max(...M.map((b) => b.gh / 2 + b.top)), dn = Math.max(...M.map((b) => b.gh / 2 + b.bot)), cy = y + up; let x = 14;
      band.forEach((b, i) => { b.x = x; x += b.w + 14; }); W = Math.max(W, x); laid.push({ band, cy, x }); y = cy + dn + 16;
    });
    const nls = notes.map((n) => wrap(n, SF, Math.max(W - 28, 420))); nls.forEach((ls) => { W = Math.max(W, wide(ls, SF) + 28); });
    laid.forEach(({ band, cy, x }) => {
      const sh = (W - x) / 2;
      band.forEach((b) => {
        const x0 = b.x + sh;
        if (b.op !== undefined) { out += txt(x0 + b.w / 2, cy, b.ls, b.op.length < 3 ? "nl" : "el", { lh: 17 }); return; }
        const gx = x0 + b.l - b.gw / 2, gy = cy - b.gh / 2, mid = gx + b.gw / 2;
        if (b.nl.length) out += txt(mid, gy - b.top + 8 + ((b.nl.length - 1) * 18) / 2, b.nl, "zl2");
        if (b.cols) b.cols.forEach((c, j) => { out += txt(gx + (j + 0.5) * b.cw, gy - 11, [c], "tl"); });
        if (b.rows) b.rows.forEach((c, i) => { out += txt(gx - 8, gy + (i + 0.5) * b.ch, [c], "tl", { a: "end" }); });
        b.r.forEach((r, i) => r.forEach((c, j) => {
          if (c.k === "gap") { if (c.t) out += txt(gx + (j + 0.5) * b.cw, gy + (i + 0.5) * b.ch, [c.t], b.tight ? "el" : "nl"); return; }
          const v = parseFloat(c.t.replace("−", "-")), ht = (b.heat || b.heat2) && Number.isFinite(v) && !c.k, a = ht ? Math.min(1, Math.abs(v) / b.max) : 0, inv = a > 0.795 ? " i1 i2" : a > 0.55 ? " i1" : "";
          out += `<g class="cell ${c.k}${ht ? " heat" + (v < 0 ? " neg" : "") + inv : ""}"><rect x="${r1(gx + j * b.cw + 1)}" y="${r1(gy + i * b.ch + 1)}" width="${r1(b.cw - 2)}" height="${r1(b.ch - 2)}" rx="4"${ht ? ` style="fill-opacity:${(0.04 + 0.96 * a).toFixed(2)}"` : ""}/>${b.nonum || !c.t ? "" : txt(gx + (j + 0.5) * b.cw, gy + (i + 0.5) * b.ch + 0.5, [c.t], b.tight ? "el" : "nl")}</g>`;
        }));
        if (b.sl.length) out += txt(mid, gy + b.gh + 14 + ((b.sl.length - 1) * 17) / 2, b.sl, "sub", { lh: 17 });
      });
    });
    nls.forEach((ls) => { out += txt(W / 2, y + 6 + ((ls.length - 1) * 17) / 2, ls, "tl", { lh: 17 }); y += ls.length * 17 + 8; });
    const words = bands.map((band) => band.map((b) => b.op !== undefined ? `(${flat(b.op)})` : `Table ${flat(b.n)}${b.s ? ` (${flat(b.s)})` : ""}${b.cols ? `, columns ${b.cols.join(", ")}` : ""}: ${b.r.map((r, i) => `${b.rows ? b.rows[i] + ": " : ""}${r.map((c) => c.t || "empty").join(", ")}`).join(" / ")}`).join(" ")).join(". Then: ") + "." + notes.map((n) => ` Note: ${n}.`).join("");
    return { html: svg(W, y + 2, out, cap, id), words };
  };

  /* ---------- tokens: a text cut into its tokens, with numbers under them ----------
     row Name: The| cat| sat{hot}        a space in front of a token is shown as ·
     ids: 464, 3797, 3332                belongs to the row above      note: text */
  SDE.KINDS.tokens = (src) => {
    const rows = [];
    src.forEach((l0) => {
      const l = l0.replace(/\s+$/, ""); if (!l.trim()) return; let m;
      if ((m = l.match(/^\s*row\s*([^:]*?)\s*:\s?(.*)$/))) rows.push({ n: m[1], t: m[2].split(/(?<!\\)\|/).map((s) => { const q = s.replace(/\\\|/g, "|").match(/^([\s\S]*?)(?:\{(\w+)\})?$/); return { t: q[1], k: q[2] || "" }; }) });
      else if ((m = l.match(/^\s*ids\s*:\s*(.*)$/))) rows[rows.length - 1].ids = m[1].split(",").map((s) => s.trim());
      else if ((m = l.match(/^\s*note\s*:\s*(.*)$/))) rows.push({ note: m[1] });
      else throw new Error("bad tokens line " + l);
    });
    const show = (t) => esc(t).replace(/^ +/, (s) => `<u>${"·".repeat(s.length)}</u>`).replace(/\\n/g, "↵");
    return { html: `<div class="tokf">${rows.map((r) => r.note !== undefined ? `<p class="tokn">${inl(r.note)}</p>` : `<div class="tokr${r.n ? "" : " noname"}">${r.n ? `<div class="wn">${inl(r.n)}</div>` : ""}<div class="toks">${r.t.map((t, i) => `<span class="${t.k ? "tk-" + t.k : "tk" + (i % 5)}"><b>${show(t.t)}</b>${r.ids && r.ids[i] !== undefined ? `<small>${esc(r.ids[i])}</small>` : ""}</span>`).join("")}</div></div>`).join("")}</div>`,
      words: rows.map((r) => r.note !== undefined ? `Note: ${plain(r.note)}.` : `${r.n ? plain(r.n) + ": " : ""}${r.t.map((t, i) => `"${t.t}"${r.ids && r.ids[i] !== undefined ? ` = ${r.ids[i]}` : ""}`).join(" | ")}.`).join(" ") };
  };

  /* ---------- mem: memory as filled bars, all to the same scale ----------
     unit: GB        max: 80        bar H100 with 80 GB :: 16 weights:cool; 52 KV cache:ok; 4 rest:dim; 8 free:gap        line 80: the end of one GPU */
  SDE.KINDS.mem = (src, cap) => {
    const id = newId("me"), bars = [], ln = []; let unit = "GB", max = 0;
    lines(src).forEach((l) => {
      let m;
      if ((m = l.match(/^unit\s*:\s*(.*)$/))) unit = m[1];
      else if ((m = l.match(/^max\s*:\s*([\d.]+)$/))) max = +m[1];
      else if ((m = l.match(/^line\s+([\d.]+)\s*:\s*(.*)$/))) ln.push({ v: +m[1], t: m[2] });
      else if ((m = l.match(/^bar\s+(.*?)\s*::\s*(.*)$/))) bars.push({ n: m[1], s: m[2].split(";").map((s) => s.trim()).filter(Boolean).map((s) => { const q = s.match(new RegExp(`^([\\d.]+)\\s+(.*?)(?::(${CLS}))?$`)); if (!q) throw new Error("bad part " + s); return { v: +q[1], t: q[2], k: q[3] || "" }; }) });
      else throw new Error("bad mem line " + l);
    });
    const top = Math.max(max, ...bars.map((b) => b.s.reduce((a, s) => a + s.v, 0)), ...ln.map((x) => x.v)), X0 = 14, BW = 690, u = BW / top, H0 = 44; let y = ln.length ? 34 : 8, out = "", W = X0 * 2 + BW; const spans = [];
    const val = (v) => `${v.toLocaleString("en-US")}${unit ? " " + unit : ""}`;
    bars.forEach((b) => {
      out += txt(X0, y + 9, [b.n], "zl2", { a: "start" }); y += 22; let x = X0; const low = [];
      b.s.forEach((s) => {
        const w = s.v * u, a = s.t, v = val(s.v), need = Math.max(tw(a, EF), tw(v, EF)) + 12;
        const g = `<g class="cell ${s.k === "gap" ? "free" : s.k}"><rect x="${r1(x + 1)}" y="${y}" width="${r1(Math.max(2, w - 2))}" height="${H0}" rx="4"/>`;
        if (need <= w) { let mx = x + w / 2; ln.forEach((q) => { const lx = X0 + q.v * u; if (lx > mx - need / 2 && lx < mx + need / 2) { if (lx - x >= x + w - lx && lx - x >= need) mx = x + (lx - x) / 2; else if (x + w - lx >= need) mx = lx + (x + w - lx) / 2; } }); out += g + txt(mx, y + H0 / 2 + 0.5, [a, v], "el2", { lh: 17 }) + "</g>"; } else { out += g + "</g>"; low.push({ x: x + w / 2, t: `${a} ${v}`, w: tw(`${a} ${v}`, SF) }); }
        x += w;
      });
      y += H0; const right = low.every((q) => q.x + 8 + q.w <= X0 + BW + 40), ord = right ? low.slice().reverse() : low.slice(), ends = [];
      ord.forEach((q) => { const a = right ? q.x + 6 : q.x - 6 - q.w, b = a + q.w; let k = 0; while (ends[k] !== undefined && (right ? b > ends[k] - 10 : a < ends[k] + 10)) k++; if (k < ends.length - 1) k = ends.length - 1 + (right ? b > ends[ends.length - 1] - 10 : a < ends[ends.length - 1] + 10); ends[k] = right ? q.x : q.x; q.k = k; });
      low.forEach((q) => { const ty = y + 14 + q.k * 19; out += `<path class="stem" d="M${r1(q.x)},${y + 1} V${ty} h${right ? 4 : -4}"/>` + txt(q.x + (right ? 7 : -7), ty, [q.t], "tl", { a: right ? "start" : "end" }); if (right) W = Math.max(W, q.x + 7 + q.w + 12); });
      spans.push([y - H0, y]); y += (low.length ? 10 + 19 * ends.length : 0) + 16;
    });
    ln.forEach((q) => { const x = X0 + q.v * u, w = tw(q.t, SF), tx = Math.min(Math.max(x, X0 + w / 2), X0 + BW - w / 2); spans.forEach(([a, b], i) => { const seg = (p, q) => { out += `<line class="mark" x1="${r1(x)}" y1="${p}" x2="${r1(x)}" y2="${q}"/>`; }; if (i) seg(a - 3, b + 5); else if (X0 + tw(bars[0].n, BF) + 6 < x) seg(26, b + 5); else { seg(24, a - 22); seg(a - 3, b + 5); } }); out += txt(tx, 15, [q.t], "tl hot"); });
    return { html: svg(W, y, out, cap, id), words: `${bars.map((b) => `${flat(b.n)}: ${b.s.map((s) => `${s.t} ${val(s.v)}`).join(", ")}`).join(". ")}.${ln.map((q) => ` Line at ${val(q.v)}: ${q.t}.`).join("")}` };
  };

  /* ---------- batch: which request sits where, step by step ----------
     cols: 1, 2, 3     row GPU place 1: Ap, A, A, A*, -, Bp, B      Ap = reads its prompt, A = writes a word, A* = its last word, - = idle, . = nothing
     x: steps          key: A = Anna, B = Ben        mark 3: text (dashed line before column 3)      nokey      order: A, B, C (which letter gets which colour) */
  SDE.KINDS.batch = (src, cap) => {
    const id = newId("ba"), rows = [], marks = []; let cols = null, xl = "", key = {}, nokey = false, pre = [], words2 = { p: "reads the prompt", d: "writes one word", i: "idle" };
    lines(src).forEach((l) => {
      let m;
      if (l === "nokey") nokey = true;
      else if ((m = l.match(/^order\s*:\s*(.*)$/))) pre = m[1].split(",").map((q) => q.trim());
      else if ((m = l.match(/^cols\s*:\s*(.*)$/))) cols = m[1].split(",").map((s) => s.trim());
      else if ((m = l.match(/^x\s*:\s*(.*)$/))) xl = m[1];
      else if ((m = l.match(/^key\s*:\s*(.*)$/))) m[1].split(",").forEach((q) => { const [a, b] = q.split("="); key[a.trim()] = b.trim(); });
      else if ((m = l.match(/^say\s*:\s*(.*)$/))) m[1].split(",").forEach((q) => { const [a, b] = q.split("="); words2[a.trim()] = b.trim(); });
      else if ((m = l.match(/^mark\s+(\d+)\s*:\s*(.*)$/))) marks.push({ c: +m[1], t: m[2] });
      else if ((m = l.match(/^row\s+(.*?)\s*:\s*(.*)$/))) rows.push({ n: m[1], c: m[2].split(",").map((s) => s.trim()) });
      else throw new Error("bad batch line " + l);
    });
    const order = [...pre]; const part = (c) => { if (c === "-" || c === "." || c === "") return { idle: c === "-", none: c !== "-" }; const m = c.match(/^([A-Z][a-z0-9]*?)(p)?(\*)?$/) || c.match(/^([A-Z])(p)?(\*)?$/); if (!m) throw new Error("bad cell " + c); if (!order.includes(m[1])) order.push(m[1]); return { r: m[1], p: !!m[2], e: !!m[3] }; };
    rows.forEach((r) => { r.q = r.c.map(part); });
    const n = Math.max(...rows.map((r) => r.c.length)), nl = Math.max(...rows.map((r) => wide(wrap(r.n, BF, 130), BF))) + 14, cw = Math.min(58, Math.max(34, 560 / n)), ch = 34, X0 = 14 + nl;
    let W = X0 + n * cw + 14, out = "", y = 10; const mk = marks.map((m) => ({ ...m, x: X0 + (m.c - 1) * cw, ls: wrap(m.t, SF, 170) })), lv = [];
    mk.forEach((m) => { m.w = wide(m.ls, SF); m.tx = Math.max(m.w / 2 + 8, m.x); let k = 0; while ((lv[k] || []).some(([a, b]) => m.tx - m.w / 2 - 6 < b && m.tx + m.w / 2 + 6 > a)) k++; (lv[k] = lv[k] || []).push([m.tx - m.w / 2 - 6, m.tx + m.w / 2 + 6]); m.k = k; W = Math.max(W, m.tx + m.w / 2 + 10); });
    const mh = mk.length ? Math.max(...mk.map((m) => m.ls.length)) * 17 + 8 : 0; y += lv.length * mh; const y0 = y; let under = "";
    if (cols) { cols.forEach((c, j) => { out += txt(X0 + (j + 0.5) * cw, y + 9, [c], "tk"); }); y += 22; }
    rows.forEach((r) => {
      out += txt(X0 - 10, y + ch / 2, wrap(r.n, BF, 130), "zl2", { a: "end", lh: 17 });
      r.q.forEach((c, j) => { if (c.none) return; const x = X0 + j * cw; if (c.idle) { out += `<g class="cell idle">${box(x + 2, y + 2, cw - 4, ch - 4, "", 5)}</g>`; return; } out += `<g class="cell rq rq${order.indexOf(c.r) % 7}${c.p ? " pre" : ""}${c.e ? " end" : ""}">${box(x + 2, y + 2, cw - 4, ch - 4, "", 5)}${txt(x + cw / 2, y + ch / 2 + 0.5, [c.r + (c.e ? " ✓" : "")], "el2")}</g>`; }); y += ch;
    });
    mk.forEach((m) => { const ty = 10 + (lv.length - 1 - m.k) * mh + (m.ls.length * 17) / 2; under += `<line class="mark" x1="${r1(m.x)}" y1="${r1(ty + (m.ls.length * 17) / 2 + 2)}" x2="${r1(m.x)}" y2="${r1(y + 2)}"/>`; out += txt(m.tx, ty, m.ls, "tl hot", { lh: 17 }); });
    if (xl) { out += txt(X0 + (n * cw) / 2, y + 14, [xl], "tk"); y += 26; } else y += 6;
    const any = (f) => rows.some((r) => r.q.some(f)), leg = [];
    if (!nokey) { if (any((c) => c.p)) leg.push(["rq rq0 pre", words2.p]); if (any((c) => c.r && !c.p)) leg.push(["rq rq0", words2.d]); if (any((c) => c.e)) leg.push(["end", "✓ finished"]); if (any((c) => c.idle)) leg.push(["idle", words2.i]); }
    if (leg.length) { let x = X0; y += 6; leg.forEach(([k, t]) => { const w = tw(t, SF); if (k !== "end") { out += `<g class="cell ${k}">${box(x, y, 20, 18, "", 4)}</g>`; x += 26; } out += txt(x, y + 9.5, [t], "tl", { a: "start" }); x += w + 22; }); W = Math.max(W, x); y += 28; }
    const runs = (r) => { const o = []; r.q.forEach((c, j) => { const s = c.none ? "" : c.idle ? words2.i : `${c.r}${key[c.r] ? ` (${key[c.r]})` : ""} ${c.p ? words2.p : words2.d}${c.e ? " and is finished" : ""}`; const l = o[o.length - 1]; if (l && l.s === s) l.b = j; else o.push({ s, a: j, b: j }); }); return o.filter((q) => q.s).map((q) => `${cols ? cols[q.a] : q.a + 1}${q.b > q.a ? ` to ${cols ? cols[q.b] : q.b + 1}` : ""}: ${q.s}`).join("; "); };
    return { html: svg(W, y, under + out, cap, id), words: `${xl ? `Columns are ${xl}. ` : ""}${rows.map((r) => `${flat(r.n)}: ${runs(r)}`).join(". ")}.${mk.map((m) => ` Before column ${cols ? cols[m.c - 1] : m.c}: ${m.t}.`).join("")}` };
  };

  /* ---------- arch: the parts of a model from top to bottom ----------
     Label | kind | text on the right        kinds: c s hl db cache q w x ok bad p t (as in flow), add (plus sign), mul (times sign)
     skip 2-5: text      goes round the left side, from above part 2 into part 5       frame 2-7: × 32 blocks */
  SDE.KINDS.arch = (src, cap) => {
    const id = newId("ar"), N = [], skips = [], frames = [];
    lines(src).forEach((l) => {
      let m;
      if ((m = l.match(/^skip\s+(\d+)-(\d+)\s*(?::\s*(.*))?$/))) { skips.push({ a: +m[1] - 1, b: +m[2] - 1, t: m[3] || "" }); return; }
      if ((m = l.match(/^frame\s+(\d+)-(\d+)\s*:\s*(.*)$/))) { frames.push({ a: +m[1] - 1, b: +m[2] - 1, t: m[3] }); return; }
      const [t, k, r] = l.split("|").map((s) => s.trim()); if (!/^(c|s|hl|db|cache|q|st|w|x|ok|bad|p|t|add|mul|lb)$/.test(k || "")) throw new Error("bad part " + l); N.push({ t, k, r: r || "" });
    });
    N.forEach((n) => { n.ls = /add|mul/.test(n.k) ? [n.k === "add" ? "+" : "×"] : wrap(n.t, NF, 230); n.w = /add|mul/.test(n.k) ? 30 : Math.max(170, wide(n.ls, NF) + 34); n.h = /add|mul/.test(n.k) ? 30 : n.ls.length * 18 + 20; n.rl = n.r ? wrap(n.r, SF, 290) : []; });
    const bw = Math.max(...N.map((n) => n.w)), depth = (s) => skips.filter((q) => q !== s && q.a >= s.a && q.b <= s.b && (q.b - q.a) < (s.b - s.a)).length, sk = skips.length ? 30 + 26 * Math.max(...skips.map(depth)) + Math.max(0, ...skips.map((s) => (s.t ? tw(s.t, SF) + 6 : 0))) : 0, fw = frames.length ? 26 : 0;
    const L = 14 + sk + fw, cx = L + bw / 2, rx = cx + bw / 2 + 18, rw = Math.max(0, ...N.map((n) => (n.rl.length ? wide(n.rl, SF) : 0))); let y = 12, W = rx + rw + 14 + (frames.length ? 12 : 0), out = "", wires = "", under = "";
    N.forEach((n, i) => { const fr = frames.filter((f) => f.a === i); const sb = skips.some((s) => s.a === i); if (fr.length) y += sb ? 44 : 30; else if (sb && i) y += 14; n.y = y; const hh = Math.max(n.h, n.rl.length * 17); n.cy = y + hh / 2; y += hh; if (frames.some((f) => f.b === i)) y += 14; n.end = n.cy + n.h / 2; if (i < N.length - 1) y += 24; });
    N.forEach((n, i) => {
      if (i) { const p = N[i - 1]; wires += `<path class="wire" d="M${r1(cx)},${r1(p.end)} V${r1(n.cy - n.h / 2 - 3)}" marker-end="url(#${id}a)"/>`; }
      if (n.k === "t") out += `<g class="note">${txt(cx, n.cy, n.ls, "el")}</g>`;
      else if (/add|mul/.test(n.k)) out += `<g class="node g-add"><circle cx="${r1(cx)}" cy="${r1(n.cy)}" r="15"/>${txt(cx, n.cy, n.ls, "nl")}</g>`;
      else out += `<g class="node g-${n.k}">${box(cx - n.w / 2, n.cy - n.h / 2, n.w, n.h, "", n.k === "p" || n.k === "lb" ? n.h / 2 : n.k === "c" ? 14 : 8)}${txt(cx, n.cy, n.ls, "nl")}</g>`;
      if (n.rl.length) out += txt(rx + (frames.length ? 12 : 0), n.cy, n.rl, "tl", { a: "start", lh: 17 });
    });
    skips.forEach((s) => { const A = N[s.a], B = N[s.b], y1 = A.cy - A.h / 2 - (s.a ? 21 : 8), x = cx - bw / 2 - 18 - 26 * depth(s), xe = cx - B.w / 2 - 3; wires += `<path class="wire good" d="M${r1(cx)},${r1(y1)} H${r1(x + 9)} Q${r1(x)},${r1(y1)} ${r1(x)},${r1(y1 + 9)} V${r1(B.cy - 9)} Q${r1(x)},${r1(B.cy)} ${r1(x + 9)},${r1(B.cy)} H${r1(xe)}" marker-end="url(#${id}g)"/>`; if (s.t) out += txt(x - 7, (y1 + B.cy) / 2, wrap(s.t, SF, 90), "tl", { a: "end", lh: 17 }); });
    frames.forEach((f) => { const y0 = N[f.a].y - (skips.some((s) => s.a === f.a) ? 46 : 32), y1 = N[f.b].cy + Math.max(N[f.b].h, N[f.b].rl.length * 17) / 2 + 12, x0 = 8, x1 = W - 6; under += `<rect class="zone" x="${r1(x0)}" y="${r1(y0)}" width="${r1(x1 - x0)}" height="${r1(y1 - y0)}" rx="12"/>`; out += txt(x1 - 12, y0 + 14, [f.t], "zl", { a: "end" }); W = Math.max(W, tw(f.t, BF) + 40); });
    y += 12; const nm = (n) => (n.k === "add" ? `plus${n.t && n.t !== "+" ? ` (${n.t})` : ""}` : n.k === "mul" ? `times${n.t && n.t !== "×" ? ` (${n.t})` : ""}` : flat(n.t));
    return { html: svg(W, y, under + wires + out, cap, id), words: `From top to bottom: ${N.map((n, i) => `${i + 1}) ${nm(n)}${n.r ? ` [${flat(n.r)}]` : ""}`).join(" -> ")}.${skips.map((s) => ` A side path carries what comes into part ${s.a + 1} straight to part ${s.b + 1}${s.t ? ` (${s.t})` : ""}.`).join("")}${frames.map((f) => ` Parts ${f.a + 1} to ${f.b + 1} together: ${f.t}.`).join("")}` };
  };

  /* ---------- arcs: which words one word looks at ----------
     words: The, cat, sat      from 4: 0 0.05, 1 0.62 hot, 2 0.10       (place and weight; places count from 0) */
  SDE.KINDS.arcs = (src, cap) => {
    const id = newId("ac"); let ws = [], from = [], lab = null;
    lines(src).forEach((l) => { let m; if ((m = l.match(/^words\s*:\s*(.*)$/))) ws = m[1].split(",").map((s) => s.trim()); else if ((m = l.match(/^from\s+(\d+)\s*:\s*(.*)$/))) from.push({ a: +m[1], t: m[2].split(",").map((s) => { const q = s.trim().split(/\s+/); return { b: +q[0], v: +q[1], k: q[2] || "" }; }) }); else if ((m = l.match(/^label\s*:\s*(.*)$/))) lab = m[1]; else throw new Error("bad arcs line " + l); });
    const w = ws.map((t) => Math.max(46, tw(t, NF) + 22)), xs = []; let x = 16; w.forEach((q) => { xs.push(x + q / 2); x += q + 12; }); let W = x + 4; const ll = lab ? wrap(lab, SF, Math.max(W - 24, 420)) : []; if (lab) { const w1 = Math.max(W, wide(ll, SF) + 24), sh = (w1 - W) / 2; xs.forEach((q, i) => { xs[i] = q + sh; }); W = w1; } const f = from[0], far = Math.max(...f.t.filter((t) => t.b !== f.a).map((t) => Math.abs(xs[t.b] - xs[f.a]))), top = Math.min(130, 30 + far * 0.3), yb = 16 + top; let out = "", arcs = "";
    f.t.slice().sort((a, b) => Math.abs(xs[b.b] - xs[f.a]) - Math.abs(xs[a.b] - xs[f.a])).forEach((t) => { if (t.b === f.a) return; const d = Math.abs(xs[t.b] - xs[f.a]), h = Math.min(top, 24 + d * 0.3), x1 = xs[f.a] + Math.sign(xs[t.b] - xs[f.a]) * 6, x2 = xs[t.b]; arcs += `<path class="arc ${t.k}" style="stroke-width:${(1.2 + 9 * t.v).toFixed(1)}px" d="M${r1(x1)},${yb} C${r1(x1)},${r1(yb - h * 1.3)} ${r1(x2)},${r1(yb - h * 1.3)} ${r1(x2)},${yb}"/>`; });
    ws.forEach((t, i) => { const q = f.t.find((z) => z.b === i), me = i === f.a, a = q ? q.v : 0; out += `<g class="cell ${me ? "new" : "heat" + (a > 0.795 ? " i1 i2" : a > 0.55 ? " i1" : "")}"><rect x="${r1(xs[i] - w[i] / 2)}" y="${yb + 2}" width="${r1(w[i])}" height="34" rx="6"${me ? "" : ` style="fill-opacity:${(0.05 + 0.95 * a).toFixed(2)}"`}/>${txt(xs[i], yb + 19.5, [t], "nl")}</g>`; if (q) out += txt(xs[i], yb + 50, [q.v.toFixed(2)], "zl2" + (q.k === "hot" ? " hot" : "")); });
    let y = yb + 66; if (lab) { out += txt(W / 2, y + 4 + ((ll.length - 1) * 17) / 2, ll, "sub", { lh: 17 }); y += ll.length * 17 + 5; }
    return { html: svg(W, y, arcs + out, cap, id), words: `The words: ${ws.join(" ")}. The word "${ws[f.a]}" looks at: ${f.t.map((t) => `"${ws[t.b]}"${t.b === f.a ? " (itself)" : ""} ${t.v.toFixed(2)}`).join(", ")}.${lab ? " " + lab + "." : ""}` };
  };

  /* ---------- vec: arrows and points in the plane, same scale in both directions ----------
     range: -1, 5, -1, 4  (x from, x to, y from, y to)    xl: sweet    yl: crunchy    px: 420
     v 3 4 [hot] r: apple      p 2 1 [good] a: a point      dash 3 4 3 0: text      arc 3 4 4 3 0.9: 16°   (angle between two directions, radius)      circle 2 */
  SDE.KINDS.vec = (src, cap) => {
    const id = newId("ve"); let R = [-1, 5, -1, 5], xl = "", yl = "", px = 340, grid = true; const el = [];
    lines(src).forEach((l) => {
      let m; const num = "(-?[\\d.]+)";
      if ((m = l.match(/^range\s*:\s*(.*)$/))) R = m[1].split(",").map(Number);
      else if ((m = l.match(/^xl\s*:\s*(.*)$/))) xl = m[1]; else if ((m = l.match(/^yl\s*:\s*(.*)$/))) yl = m[1]; else if ((m = l.match(/^px\s*:\s*(\d+)$/))) px = +m[1]; else if (l === "nogrid") grid = false;
      else if ((m = l.match(new RegExp(`^(v|p)\\s+${num}\\s+${num}(?:\\s+\\[(\\w+)\\])?(?:\\s+(al|ar|bl|br|l|r|a|b))?\\s*(?::\\s*(.*))?$`)))) el.push({ g: m[1], x: +m[2], y: +m[3], k: m[4] || "", d: m[5] || "", t: m[6] || "" });
      else if ((m = l.match(new RegExp(`^dash\\s+${num}\\s+${num}\\s+${num}\\s+${num}\\s*(?::\\s*(.*))?$`)))) el.push({ g: "dash", p: [+m[1], +m[2], +m[3], +m[4]], t: m[5] || "" });
      else if ((m = l.match(new RegExp(`^arc\\s+${num}\\s+${num}\\s+${num}\\s+${num}\\s+${num}\\s*:\\s*(.*)$`)))) el.push({ g: "arc", p: [+m[1], +m[2], +m[3], +m[4]], r: +m[5], t: m[6] });
      else if ((m = l.match(new RegExp(`^circle\\s+${num}$`)))) el.push({ g: "circle", r: +m[1] });
      else throw new Error("bad vec line " + l);
    });
    const u = px / (R[1] - R[0]), H = (R[3] - R[2]) * u, pl = 26, pt = 24, X = (v) => pl + (v - R[0]) * u, Y = (v) => pt + (R[3] - v) * u; let back = "", out = "", lab = "", W = pl + px + 26, x0 = 0;
    if (grid) { for (let i = Math.ceil(R[0]); i <= R[1]; i++) back += `<line class="grid" x1="${r1(X(i))}" y1="${r1(Y(R[2]))}" x2="${r1(X(i))}" y2="${r1(Y(R[3]))}"/>`; for (let i = Math.ceil(R[2]); i <= R[3]; i++) back += `<line class="grid" x1="${r1(X(R[0]))}" y1="${r1(Y(i))}" x2="${r1(X(R[1]))}" y2="${r1(Y(i))}"/>`; }
    if (R[2] <= 0) back += `<line class="axis" x1="${r1(X(R[0]))}" y1="${r1(Y(0))}" x2="${r1(X(R[1]))}" y2="${r1(Y(0))}"/>`; if (R[0] <= 0) back += `<line class="axis" x1="${r1(X(0))}" y1="${r1(Y(R[2]))}" x2="${r1(X(0))}" y2="${r1(Y(R[3]))}"/>`;
    let y1 = pt + H + 10; if (xl) { lab += txt(X(R[1]), pt + H + 14, [xl + " →"], "tk", { a: "end" }); y1 += 18; } if (yl) lab += txt(R[0] <= 0 ? X(0) : X(R[0]), 11, ["↑ " + yl], "tk", { a: tw(yl, SF) / 2 > X(0) - 4 ? "start" : "middle" });
    const say = [];
    el.forEach((e) => {
      if (e.g === "circle") { back += `<circle class="vcir" cx="${r1(X(0))}" cy="${r1(Y(0))}" r="${r1(e.r * u)}"/>`; say.push(`a circle around the middle with radius ${e.r}`); return; }
      if (e.g === "dash") { out += `<line class="vdash" x1="${r1(X(e.p[0]))}" y1="${r1(Y(e.p[1]))}" x2="${r1(X(e.p[2]))}" y2="${r1(Y(e.p[3]))}"/>`; if (e.t) lab += txt(X((e.p[0] + e.p[2]) / 2) + 6, Y((e.p[1] + e.p[3]) / 2), [e.t], "tl bg", { a: "start" }); say.push(`a dashed line from (${e.p[0]}, ${e.p[1]}) to (${e.p[2]}, ${e.p[3]})${e.t ? `: ${e.t}` : ""}`); return; }
      if (e.g === "arc") { const a = Math.atan2(e.p[1], e.p[0]); let b = Math.atan2(e.p[3], e.p[2]); const P = []; for (let i = 0; i <= 24; i++) { const t = a + ((b - a) * i) / 24; P.push(`${r1(X(0) + e.r * u * Math.cos(t))},${r1(Y(0) - e.r * u * Math.sin(t))}`); } out += `<polyline class="varc" points="${P.join(" ")}"/>`; const t = (a + b) / 2, lr = e.r * u + 10 + tw(e.t, SF) / 2; lab += txt(X(0) + lr * Math.cos(t), Y(0) - (e.r * u + 14) * Math.sin(t), [e.t], "tl bg"); say.push(`angle: ${e.t}`); return; }
      const x = X(e.x), y = Y(e.y), hot = e.k === "hot" ? " hot" : e.k === "good" ? " good" : "", L = Math.hypot(x - X(0), y - Y(0)) || 1;
      if (e.g === "v") out += `<line class="wire vv${hot} ${e.k}" x1="${r1(X(0))}" y1="${r1(Y(0))}" x2="${r1(x - ((x - X(0)) / L) * 3)}" y2="${r1(y - ((y - Y(0)) / L) * 3)}" marker-end="url(#${id}${hot ? hot.trim()[0] : /^(cool|warm|new)$/.test(e.k) ? e.k[0] : "a"})"/>`; else out += `<circle class="md ${e.k === "good" ? "ok" : e.k}" cx="${r1(x)}" cy="${r1(y)}" r="5"/>`;
      if (e.t) { const d = e.d || (e.x >= 0 ? "r" : "l"), ls = wrap(e.t, SF, 150), w = wide(ls, SF), a = /l$/.test(d) ? "end" : /r$/.test(d) ? "start" : "middle", dx = /l$/.test(d) ? -9 : /r$/.test(d) ? 9 : 0, dy = d[0] === "a" ? -9 - ls.length * 8 : d[0] === "b" ? 9 + ls.length * 8 : 0; lab += txt(x + dx, y + dy, ls, "tl bg", { a, lh: 16 }); const lx = a === "start" ? x + dx + w : a === "end" ? x + dx : x + w / 2, fx = a === "start" ? x + dx : a === "end" ? x + dx - w : x - w / 2; W = Math.max(W, lx + 10); x0 = Math.min(x0, fx - 8); }
      say.push(`${e.g === "v" ? "arrow" : "point"}${e.t ? ` "${flat(e.t)}"` : ""} to (${e.x}, ${e.y})`);
    });
    const heads = ["cool", "warm", "new"].map((k) => `<marker id="${id}${k[0]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse"><path class="ah ${k}" d="M0,0 L10,5 L0,10 z"/></marker>`).join("");
    return { html: svg(W - x0, y1, `<defs>${heads}</defs>` + back + out + lab, cap, id, { x0 }), words: `A plane${xl ? `, across: ${xl}` : ""}${yl ? `, up: ${yl}` : ""}: ${say.join("; ")}.` };
  };

  /* ---------- net: neurons in layers, every one linked to every one of the next layer ----------
     layer Input: 0.5, 0.8:hot, 0.2        under the picture: note: text */
  SDE.KINDS.net = (src, cap) => {
    const id = newId("ne"), L = [], notes = []; let gap = 170;
    lines(src).forEach((l) => { let m; if ((m = l.match(/^layer\s+(.*?)\s*:\s*(.*)$/))) L.push({ n: m[1], c: splitCells(m[2]) }); else if ((m = l.match(/^note\s*:\s*(.*)$/))) notes.push(m[1]); else if ((m = l.match(/^gap\s*:\s*(\d+)$/))) gap = +m[1]; else throw new Error("bad net line " + l); });
    const R = 22, dy = 58, mx = Math.max(...L.map((l) => l.c.length)), H = mx * dy, nmw = L.map((l) => wide(wrap(l.n, BF, 150), BF)), x0 = 14 + Math.max(R, nmw[0] / 2), xs = L.map((_, i) => x0 + i * gap); let wires = "", out = ""; const nameH = Math.max(...L.map((l) => wrap(l.n, BF, 150).length)) * 17 + 14, Y = (l, i) => nameH + (H - l.c.length * dy) / 2 + (i + 0.5) * dy;
    let W = xs[xs.length - 1] + Math.max(R, nmw[nmw.length - 1] / 2) + 14; const nls = notes.map((n) => wrap(n, SF, Math.max(W - 24, 420))); { const w1 = Math.max(W, ...nls.map((q) => wide(q, SF) + 24)), sh = (w1 - W) / 2; xs.forEach((q, i) => { xs[i] = q + sh; }); W = w1; }
    L.forEach((l, a) => { out += txt(xs[a], nameH / 2, wrap(l.n, BF, 150), "zl2", { lh: 17 }); l.c.forEach((c, i) => { const y = Y(l, i); if (c.t === "...") { out += txt(xs[a], y, ["⋮"], "nl"); return; } if (L[a + 1]) L[a + 1].c.forEach((d, j) => { if (d.t !== "...") wires += `<line class="nline${c.k === "hot" && d.k === "hot" ? " hot" : ""}" x1="${r1(xs[a] + R)}" y1="${r1(y)}" x2="${r1(xs[a + 1] - R)}" y2="${r1(Y(L[a + 1], j))}"/>`; }); out += `<g class="cell ${c.k}"><circle cx="${r1(xs[a])}" cy="${r1(y)}" r="${R}"/>${txt(xs[a], y + 0.5, [c.t], "el2")}</g>`; }); });
    let y = nameH + H + 4; nls.forEach((q) => { out += txt(W / 2, y + 8 + ((q.length - 1) * 17) / 2, q, "tl", { lh: 17 }); y += q.length * 17 + 5; });
    return { html: svg(W, y + 6, wires + out, cap, id), words: `Layers of neurons, each neuron is linked to all neurons of the next layer: ${L.map((l) => `${flat(l.n)}: ${l.c.map((c) => (c.t === "..." ? "and so on" : c.t)).join(", ")}`).join(" -> ")}.${notes.map((n) => " " + n + ".").join("")}` };
  };

  /* ---------- curve: like plot, but also with minus values and with steps of ×10 (xlog, ylog) ----------
     x: ..  y: ..   xr: -4, 4   yr: -1, 4   xt: -4, 0=zero, 4   yt: ..   xlog   ylog   wh: 720, 320
     line Name [hot|good|dim]: x y, x y      fn Name [hot]: relu|gelu|silu|sigmoid|tanh|sin|cos      mark x y ar: text      band 1 5 [warm]: text      nolabel */
  const FN = { relu: (x) => Math.max(0, x), sigmoid: (x) => 1 / (1 + Math.exp(-x)), tanh: Math.tanh, silu: (x) => x / (1 + Math.exp(-x)), sin: Math.sin, cos: Math.cos, id: (x) => x, erf: (x) => { const t = 1 / (1 + 0.3275911 * Math.abs(x)), y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x < 0 ? -y : y; } }; FN.gelu = (x) => 0.5 * x * (1 + FN.erf(x / Math.SQRT2));
  SDE.KINDS.curve = (src, cap) => {
    const id = newId("cu"), o = { x: "", y: "", L: [], M: [], B: [], xt: null, yt: null, xr: null, yr: null }; let xlog = false, ylog = false, W = 720, H = 320;
    const tick = (s) => s.split(",").map((q) => { const [v, t] = q.trim().split("="); return { v: +v, t: t || (Math.abs(+v) >= 1000 ? (+v).toLocaleString("en-US") : v) }; });
    lines(src).forEach((l) => {
      let m;
      if (l === "xlog") xlog = true; else if (l === "ylog") ylog = true;
      else if ((m = l.match(/^wh\s*:\s*(\d+)\s*,\s*(\d+)$/))) { W = +m[1]; H = +m[2]; }
      else if ((m = l.match(/^(xr|yr)\s*:\s*(.*)$/))) o[m[1]] = m[2].split(",").map(Number);
      else if ((m = l.match(/^(xt|yt)\s*:\s*(.*)$/))) o[m[1]] = tick(m[2]);
      else if ((m = l.match(/^(x|y)\s*:\s*(.*)$/))) o[m[1]] = m[2];
      else if ((m = l.match(/^line(?:\s+(.*?))?(?:\s+\[(hot|good|dim|warm|new|cool)\])?\s*:\s*(.*)$/))) o.L.push({ n: m[1] || "", k: m[2] || "", p: m[3].split(",").map((s) => s.trim().split(/\s+/).map(Number)) });
      else if ((m = l.match(/^fn(?:\s+(.*?))?(?:\s+\[(hot|good|dim|warm|new|cool)\])?\s*:\s*(\w+)$/))) o.L.push({ n: m[1] || "", k: m[2] || "", fn: m[3] });
      else if ((m = l.match(/^mark\s+(-?[\d.]+)\s+(-?[\d.]+)\s*(al|ar|bl|br|l|r|a|b)?\s*:\s*(.*)$/))) o.M.push({ x: +m[1], y: +m[2], d: m[3] || "r", t: m[4] });
      else if ((m = l.match(/^band\s+(-?[\d.]+)\s+(-?[\d.]+)(?:\s+\[(\w+)\])?\s*:\s*(.*)$/))) o.B.push({ a: +m[1], b: +m[2], k: m[3] || "", t: m[4] });
      else throw new Error("bad curve line " + l);
    });
    o.L.forEach((l) => { if (l.fn) { if (!FN[l.fn]) throw new Error("no such function " + l.fn); l.p = []; for (let i = 0; i <= 120; i++) { const x = o.xr[0] + ((o.xr[1] - o.xr[0]) * i) / 120; l.p.push([x, FN[l.fn](x)]); } } });
    const all = o.L.flatMap((l) => l.p), fx = xlog ? Math.log10 : (v) => v, fy = ylog ? Math.log10 : (v) => v, rng = (r, vals, log) => r || (log ? [Math.min(...vals), Math.max(...vals)] : [Math.min(0, ...vals), Math.max(...vals) * 1.06]);
    const xr = rng(o.xr, all.map((p) => p[0]).concat((o.xt || []).map((t) => t.v)), xlog), yr = rng(o.yr, all.map((p) => p[1]).concat((o.yt || []).map((t) => t.v)), ylog);
    const lp = 16 + Math.max(24, ...(o.yt || []).map((t) => tw(t.t, SF))), x0 = lp + 10, x1 = W - 20 - Math.max(0, ...o.L.map((l) => (l.n ? Math.max(...wrap(l.n, BF, 130).map((q) => tw(q, BF))) + 8 : 0))), y0 = H - 52, y1 = 34;
    const X = (v) => x0 + ((fx(v) - fx(xr[0])) / (fx(xr[1]) - fx(xr[0]))) * (x1 - x0), Y = (v) => y0 - ((fy(v) - fy(yr[0])) / (fy(yr[1]) - fy(yr[0]))) * (y0 - y1); let out = txt(x0 - 2, 14, [o.y], "tk", { a: "start" }), back = "";
    o.B.forEach((b) => { back += `<rect class="cband ${b.k}" x="${r1(X(b.a))}" y="${y1}" width="${r1(X(b.b) - X(b.a))}" height="${y0 - y1}"/>`; const ls = wrap(b.t, BF, X(b.b) - X(b.a) - 8); out += txt((X(b.a) + X(b.b)) / 2, y1 + 4 + ls.length * 8.5, ls, "zl2 bg", { lh: 17 }); });
    (o.yt || []).forEach((t) => { back += `<line class="grid" x1="${r1(x0)}" y1="${r1(Y(t.v))}" x2="${r1(x1)}" y2="${r1(Y(t.v))}"/>`; out += txt(x0 - 8, Y(t.v), [t.t], "tk", { a: "end" }); }); (o.xt || []).forEach((t) => { back += `<line class="grid" x1="${r1(X(t.v))}" y1="${r1(y0)}" x2="${r1(X(t.v))}" y2="${r1(y0 + 5)}"/>`; out += txt(X(t.v), y0 + 16, [t.t], "tk"); });
    back += `<line class="axis" x1="${r1(x0)}" y1="${r1(!ylog && yr[0] < 0 ? Y(0) : y0)}" x2="${r1(x1)}" y2="${r1(!ylog && yr[0] < 0 ? Y(0) : y0)}"/>`; if (!xlog && xr[0] < 0) back += `<line class="axis" x1="${r1(X(0))}" y1="${y1}" x2="${r1(X(0))}" y2="${y0}"/>`; out += txt((x0 + x1) / 2, H - 14, [o.x], "tk");
    const inside = (p) => !(p[1] > yr[1] * (yr[1] > 0 ? 1.02 : 0.98) || p[1] < yr[0] - Math.abs(yr[0]) * 0.02 - 1e-9), ends = []; let pl = "";
    o.L.forEach((l) => { const P = l.p.filter(inside); pl += `<polyline class="pl ${l.k}" points="${P.map((p) => `${r1(X(p[0]))},${r1(Y(p[1]))}`).join(" ")}"/>`; if (l.n) { const e = P[P.length - 1]; ends.push({ l, x: X(e[0]) + 8, y: Y(e[1]), ls: wrap(l.n, BF, 130) }); } });
    ends.sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) { const need = (ends[i - 1].ls.length + ends[i].ls.length) * 8.5 + 3; if (ends[i].y - ends[i - 1].y < need && Math.abs(ends[i].x - ends[i - 1].x) < 130) ends[i].y = ends[i - 1].y + need; } ends.forEach((e) => { out += txt(e.x, e.y, e.ls, "zl2 bg " + e.l.k, { a: "start", lh: 17 }); });
    o.M.forEach((m) => { const x = X(m.x), y = Y(m.y), ls = wrap(m.t, SF, 180), dx = m.d === "l" ? -12 : m.d === "r" ? 12 : /l$/.test(m.d) ? -4 : /r$/.test(m.d) ? 4 : 0, dy = m.d[0] === "a" ? -10 - ls.length * 8.5 : m.d[0] === "b" ? 10 + ls.length * 8.5 : 0; out += `<circle class="dot" cx="${r1(x)}" cy="${r1(y)}" r="5"/>` + txt(x + dx, y + dy, ls, "tl bg", { a: /l$/.test(m.d) ? "end" : /r$/.test(m.d) ? "start" : "middle", lh: 17 }); });
    const NM = { relu: "0 for minus values, then the value itself", gelu: "a smooth ReLU that dips a little below 0", silu: "x times sigmoid(x), a smooth ReLU that dips a little below 0", sigmoid: "S-shaped from 0 to 1", tanh: "S-shaped from -1 to 1", sin: "a sine wave", cos: "a cosine wave" };
    return { html: svg(W, H, back + pl + out, cap, id), words: `Chart of ${o.y} against ${o.x}${xlog || ylog ? ` (${[xlog ? "across" : "", ylog ? "up" : ""].filter(Boolean).join(" and ")} each step is ten times more)` : ""}. ${o.L.map((l) => `${l.n || "Line"}: ${l.fn ? NM[l.fn] || l.fn : l.p.map((p) => `(${p[0]}, ${p[1]})`).join(" ")}`).join(". ")}.${o.B.map((b) => ` From ${b.a} to ${b.b}: ${b.t}.`).join("")}${o.M.map((m) => ` At (${m.x}, ${m.y}): ${m.t}.`).join("")}` };
  };

  /* ---------- snap: real numbers on a line jump to the nearest allowed value ----------
     range: -1, 1      levels: -1=-3, -0.67=-2, 0=0      (allowed value = its small whole number)     x: -0.93, 0.31, 0.55      top: the weights     low: what we can store */
  SDE.KINDS.snap = (src, cap) => {
    const id = newId("sn"); let R = [-1, 1], lev = [], xs = [], top = "the real numbers", low = "the values we can store", hot = [];
    lines(src).forEach((l) => { let m; if ((m = l.match(/^range\s*:\s*(.*)$/))) R = m[1].split(",").map(Number); else if ((m = l.match(/^levels\s*:\s*(.*)$/))) lev = m[1].split(",").map((s) => { const [a, b] = s.trim().split("="); return { v: +a, n: b === undefined ? "" : b, s: a }; }); else if ((m = l.match(/^x\s*:\s*(.*)$/))) xs = m[1].split(",").map((s) => { const c = cellOf(s); return { v: +c.t, s: c.t, k: c.k }; }); else if ((m = l.match(/^top\s*:\s*(.*)$/))) top = m[1]; else if ((m = l.match(/^low\s*:\s*(.*)$/))) low = m[1]; else throw new Error("bad snap line " + l); });
    const W = 720, x0 = 34, x1 = W - 34, X = (v) => x0 + ((v - R[0]) / (R[1] - R[0])) * (x1 - x0), y1 = 66, y2 = 150; let out = "", wires = "", put = [];
    out += txt(x0 - 20, 12, [top], "zl2", { a: "start" }) + `<line class="axis" x1="${x0 - 16}" y1="${y1}" x2="${x1 + 16}" y2="${y1}"/><line class="axis" x1="${x0 - 16}" y1="${y2}" x2="${x1 + 16}" y2="${y2}"/>`;
    lev.forEach((l) => { out += `<line class="axis" x1="${r1(X(l.v))}" y1="${y2 - 7}" x2="${r1(X(l.v))}" y2="${y2 + 7}"/>` + txt(X(l.v), y2 + 20, [l.s], "tk") + (l.n !== "" ? `<g class="cell cool">${box(X(l.v) - Math.max(26, tw(l.n, EF) + 12) / 2, y2 + 32, Math.max(26, tw(l.n, EF) + 12), 24, "", 5)}${txt(X(l.v), y2 + 44.5, [l.n], "el2")}</g>` : ""); });
    xs.slice().sort((a, b) => a.v - b.v).forEach((p) => { const n = lev.reduce((a, b) => (Math.abs(b.v - Math.min(Math.max(p.v, lev[0].v), lev[lev.length - 1].v)) < Math.abs(a.v - Math.min(Math.max(p.v, lev[0].v), lev[lev.length - 1].v)) ? b : a)), w = tw(p.s, SF), x = X(p.v); let k = 0; while (put.some((q) => q.k === k && x - w / 2 - 5 < q.b)) k++; put.push({ k, b: x + w / 2 }); p.n = n; const ty = y1 - 15 - k * 17; out += txt(x, ty, [p.s], "tl" + (p.k === "hot" ? " hot" : "")); if (k) wires += `<line class="grid" x1="${r1(x)}" y1="${ty + 8}" x2="${r1(x)}" y2="${y1 - 6}"/>`; out += `<circle class="md ${p.k}" cx="${r1(x)}" cy="${y1}" r="5"/>`; wires += `<line class="wire${p.k === "hot" ? " hot" : ""}" x1="${r1(x)}" y1="${y1 + 7}" x2="${r1(X(n.v))}" y2="${y2 - 10}" marker-end="url(#${id}${p.k === "hot" ? "h" : "a"})"/>`; });
    const y = y2 + (lev.some((l) => l.n !== "") ? 74 : 42); out += txt(x0 - 20, y, [low], "zl2", { a: "start" });
    return { html: svg(W, y + 14, wires + out, cap, id), words: `Two number lines from ${R[0]} to ${R[1]}. Above: ${top}. Below: ${low}: ${lev.map((l) => `${l.s}${l.n !== "" ? ` (stored as ${l.n})` : ""}`).join(", ")}. Each number goes to its nearest neighbour below: ${xs.map((p) => `${p.s} -> ${p.n.s}${p.n.n !== "" ? ` (${p.n.n})` : ""}`).join("; ")}.` };
  };

  /* ---------- fp: number formats, one small square per bit ----------
     FP32 | 1 8 23 | text        INT8 | 8 | text (whole number) */
  SDE.KINDS.fp = (src, cap) => {
    const id = newId("fp"), rows = lines(src).map((l) => { const [n, b, t] = l.split("|").map((s) => s.trim()); return { n, b: b.split(/\s+/).map(Number), t: t || "" }; });
    const nl = Math.max(...rows.map((r) => tw(r.n, BF))) + 14, s = 15.5, mx = Math.max(...rows.map((r) => r.b.reduce((a, c) => a + c, 0))), X0 = 14 + nl, TX = X0 + mx * s + 14; let y = 10, out = "", W = TX;
    const K = (r) => (r.b.length === 1 ? ["cool"] : ["hot", "warm", "cool"]);
    rows.forEach((r) => { const ls = r.t ? wrap(r.t, SF, 700 - TX > 120 ? 700 - TX : 200) : [], h = Math.max(24, ls.length * 17); let x = X0; out += txt(X0 - 12, y + h / 2, [r.n], "zl2", { a: "end" }); r.b.forEach((n, i) => { for (let j = 0; j < n; j++) { out += `<g class="cell ${K(r)[i]}">${box(x + 0.75, y + h / 2 - 9, s - 1.5, 18, "", 2.5)}</g>`; x += s; } }); if (ls.length) { const tx = x + 14; const l2 = wrap(r.t, SF, Math.max(200, 704 - tx)); out += txt(tx, y + h / 2, l2, "tl", { a: "start", lh: 17 }); W = Math.max(W, tx + wide(l2, SF)); } y += h + 12; });
    y += 4; let x = X0; [["hot", "sign: plus or minus"], ["warm", "exponent: how large"], ["cool", "digits: how exact"]].forEach(([k, t]) => { out += `<g class="cell ${k}">${box(x, y, 15, 16, "", 3)}</g>` + txt(x + 21, y + 8.5, [t], "tl", { a: "start" }); x += tw(t, SF) + 44; }); W = Math.max(W, x) + 10;
    return { html: svg(W, y + 26, out, cap, id), words: rows.map((r) => `${r.n}: ${r.b.length === 1 ? `${r.b[0]} bits, a whole number` : `${r.b[0]} sign bit, ${r.b[1]} exponent bits, ${r.b[2]} digit bits`}${r.t ? `, ${r.t}` : ""}`).join("; ") + "." };
  };

  /* ---------- pixels: small pictures made of squares, with noise if wanted ----------
     img house 0: a clean picture      (name, share of noise 0 to 1, text)      op → text      px: 9      grid: 4 (thick lines every 4 squares)
     patches house 4        (the picture cut into pieces) */
  const PIC = {
    house: ["............", ".....55.....", "....5555....", "...555555...", "..55555555..", ".5555555555.", "..33333333..", "..39933993..", "..39933993..", "..33388333..", "..33388333..", "............"],
    cat: ["............", ".7........7.", ".77......77.", ".7777777777.", ".7777777777.", ".7797777977.", ".7777777777.", ".7777557777.", ".7777777777.", ".7778778777.", "..77788777..", "............"],
    sun: ["......4.....", ".4....4...4.", "..4..444.4..", "....66666...", "...6666666..", "444666666644", "...6666666..", "...6666666..", "....66666...", "..4..444.4..", ".4....4...4.", "......4....."],
  };
  const rnd = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  SDE.KINDS.pixels = (src, cap) => {
    const id = newId("px"), it = []; let s = 9, grid = 0, H = 0;
    lines(src).forEach((l) => { let m; if ((m = l.match(/^px\s*:\s*([\d.]+)$/))) s = +m[1]; else if ((m = l.match(/^grid\s*:\s*(\d+)$/))) grid = +m[1]; else if ((m = l.match(/^img\s+(\w+)\s+([\d.]+)\s*:\s*(.*)$/))) { if (!PIC[m[1]]) throw new Error("no such small picture " + m[1]); it.push({ p: m[1], n: +m[2], t: m[3] }); } else if ((m = l.match(/^patches\s+(\w+)\s+(\d+)\s*(?::\s*(.*))?$/))) it.push({ p: m[1], n: 0, cut: +m[2], t: m[3] || "" }); else if ((m = l.match(/^op\s+(.*)$/))) it.push({ op: m[1] }); else throw new Error("bad pixels line " + l); });
    let x = 12, out = ""; const h0 = 12;
    it.forEach((e, q) => {
      if (e.op !== undefined) { const ar = e.op.startsWith("→"), t = e.op.replace(/^→\s*/, ""), ls = t ? wrap(t, SF, 110) : [], w = Math.max(40, ls.length ? wide(ls, SF) + 12 : 0), y = h0 + 6 * s; if (ar) out += `<line class="wire" x1="${r1(x + 4)}" y1="${y}" x2="${r1(x + w - 6)}" y2="${y}" marker-end="url(#${id}a)"/>`; if (ls.length) out += txt(x + w / 2, ar ? y - 8 - ls.length * 8.5 : y, ls, "tl", { lh: 17 }); x += w + 4; return; }
      const g = PIC[e.p], R = rnd(17 + q * 0), gap = e.cut ? 7 : 0, n = 12, side = n * s + (e.cut ? (n / e.cut - 1) * gap : 0); let pic = "";
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const a = R(), b = R(), c = R(), ch = a < e.n ? Math.floor(b * 10) : g[i][j] === "." ? 0 : +g[i][j]; const lvl = a < e.n ? 1 + Math.floor(c * 9) : ch; const px = x + j * s + (e.cut ? Math.floor(j / e.cut) * gap : 0), py = h0 + i * s + (e.cut ? Math.floor(i / e.cut) * gap : 0); pic += `<rect class="px${lvl}" x="${r1(px)}" y="${r1(py)}" width="${s}" height="${s}"/>`; }
      out += `<g class="pxg">${pic}</g>`; if (grid && !e.cut) for (let k = 0; k <= n / grid; k++) out += `<line class="pxl" x1="${r1(x + k * grid * s)}" y1="${h0}" x2="${r1(x + k * grid * s)}" y2="${h0 + n * s}"/><line class="pxl" x1="${r1(x)}" y1="${h0 + k * grid * s}" x2="${r1(x + n * s)}" y2="${h0 + k * grid * s}"/>`;
      const ls = e.t ? wrap(e.t, SF, Math.max(side + 6, 90)) : []; if (ls.length) out += txt(x + side / 2, h0 + side + 14 + ((ls.length - 1) * 17) / 2, ls, "tl", { lh: 17 }); const w = Math.max(side, ls.length ? wide(ls, SF) : 0); H = Math.max(H, h0 + side + (ls.length ? 10 + ls.length * 17 : 0)); if (w > side && it.length) { /* text wider than the picture: keep room */ } x += Math.max(side, w) + 14;
    });
    return { html: svg(x, H + 10, out, cap, id), words: it.map((e) => (e.op !== undefined ? `(${e.op.replace("→", "then:")})` : `${e.cut ? `a small picture of a ${e.p}, cut into pieces of ${e.cut} by ${e.cut} squares` : `a small picture of a ${e.p}${e.n ? `, ${Math.round(e.n * 100)}% of it is noise` : ", clean"}`}${e.t ? `: ${flat(e.t)}` : ""}`)).join("; ") + "." };
  };

  /* ---------- ask: questions that open with a click (not a drawing, but it belongs to the words of the page) ----------
     Why several heads? || Each head can look for something else ... */
  SDE.KINDS.ask = (src) => {
    const it = lines(src).map((l) => { const k = l.indexOf("||"); if (k < 0) throw new Error("question without an answer: " + l.slice(0, 40)); return [l.slice(0, k).trim(), l.slice(k + 2).trim()]; });
    return { html: `<div class="quiz qa">${it.map(([q, a]) => `<details><summary>${SDE.inl(q)}</summary><section>${SDE.inl(a).replace(/<(\/?)b>/g, "<$1strong>")}</section></details>`).join("")}</div>`, words: it.map(([q, a]) => `Question: ${SDE.plain(q)} Answer: ${SDE.plain(a)}`).join(" ") };
  };
})();
