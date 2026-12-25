const main = document.querySelector("#main");
const CLASSES = ["transit", "eclipse", "blend", "other"];
const CLASS_TEXT = {
  transit: "a transit: something planet-sized crossing this star",
  eclipse: "an eclipse: two stars passing in front of each other",
  blend: "a blend: a neighbouring star dimming, not this one",
  other: "something else: starspots, noise or the spacecraft",
};
// Checked against the archive. Sectors are ones where the pipeline finds the signal.
const KNOWN = [
  { tic: 22529346, sector: 7, name: "WASP-121 b", text: "A hot Jupiter that circles its star every 31 hours." },
  { tic: 410153553, sector: 1, name: "LHS 3844 b", text: "A rocky planet, 1.3 times Earth's size, with an 11-hour year." },
  { tic: 261136679, sector: 1, name: "Pi Mensae c", text: "A small planet whose dip is only 0.03% deep." },
  { tic: 199574208, sector: 16, name: "CM Draconis", text: "Not a planet: two red dwarfs eclipsing each other." },
  { tic: 97700520, sector: 33, name: "TIC 97700520", text: "A former planet candidate, since ruled out by follow-up." },
];

const EVIDENCE = {
  dip: "Shape of the dip", size: "Depth, length and period", orbit: "Light over the whole orbit",
  secondary: "Half an orbit later", odd_even: "Odd against even dips",
  position: "Where the light went missing", star: "The star itself",
};

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const fmt = (v, digits = 3) => v == null || !isFinite(v) ? "unknown" : Number(v).toLocaleString("en", { maximumSignificantDigits: digits });
const fixed = (v, n) => v == null ? "unknown" : Number(v).toFixed(n);

const MOST_SECTORS = 8;  // as MAX_SECTORS on the server

let ticket = 0;          // changes on every navigation, so late answers are ignored
let charts = [];

async function api(path, options) {
  let response;
  try { response = await fetch(path, options); }
  catch { throw new Error("The Skia server is not reachable. Check that it is running."); }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : "The server refused that request.");
  }
  return body;
}
const post = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

async function follow(started, mine) {
  const { id } = await started;
  for (let wait = 400; ; wait = Math.min(wait * 1.25, 2000)) {
    const job = await api(`/api/jobs/${id}`);
    if (mine !== ticket) return null;
    if (job.status === "done") return job.result;
    if (job.status === "failed") throw new Error(job.error);
    const step = document.querySelector("#step");
    if (step && step.textContent !== job.step) step.textContent = job.step;
    await new Promise((r) => setTimeout(r, wait));
  }
}

function showWorking(title) {
  main.innerHTML = `<div class="working">
    <svg viewBox="0 0 220 110" aria-hidden="true"><circle cx="110" cy="55" r="48" fill="#f3b94d"/>
    <g class="planet"><circle cx="110" cy="62" r="9" fill="${css("--ink")}"/></g></svg>
    <h1>${esc(title)}</h1><p id="step" role="status">Starting</p>
    <p class="soft">A new star takes up to a minute. Skia remembers it afterwards.</p></div>`;
}
function showError(err) {
  main.innerHTML = `<div class="working"><h1>That did not work</h1><p class="error" role="alert">${esc(err.message)}</p>
    <a href="#/">Search another star</a></div>`;
}

/* ---------- Drawing the star ---------- */

function starColour(teff) {
  // Rough colour of a star by temperature, eased towards what reads well on white.
  const stops = [[2800, [226, 104, 62]], [4000, [238, 148, 70]], [5300, [243, 185, 77]], [6500, [247, 214, 130]], [9000, [176, 204, 244]]];
  if (!teff) return "rgb(243,185,77)";
  if (teff <= stops[0][0]) return `rgb(${stops[0][1]})`;
  for (let i = 1; i < stops.length; i++) {
    const [t1, c1] = stops[i], [t0, c0] = stops[i - 1];
    if (teff <= t1) return `rgb(${c0.map((c, k) => Math.round(c + (c1[k] - c) * (teff - t0) / (t1 - t0)))})`;
  }
  return `rgb(${stops.at(-1)[1]})`;
}

/** A star with a planet drawn to scale. Returns { svg, place(x) }, x in star radii. */
function starScene({ rp, b = 0, teff, size = 320, height = 250, label }) {
  const r = 84, cx = size / 2, cy = height / 2;
  const svg = `<svg viewBox="0 0 ${size} ${height}" role="img" aria-label="${esc(label)}">
    <defs><radialGradient id="disc"><stop offset="0" stop-color="${starColour(teff)}"/>
      <stop offset=".75" stop-color="${starColour(teff)}"/><stop offset="1" stop-color="${starColour(teff ? teff * .78 : 4300)}"/></radialGradient></defs>
    <line x1="0" x2="${size}" y1="${cy + b * r}" y2="${cy + b * r}" stroke="${css("--line")}" stroke-width="1.5"/>
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="url(#disc)"/>
    <circle class="body" cx="${cx}" cy="${cy + b * r}" r="${Math.max(rp * r, 1.2)}" fill="${css("--ink")}"/></svg>`;
  return { svg, attach: (root) => {
    const body = root.querySelector(".body");
    const edge = size / 2 / r;
    return (x) => body.setAttribute("cx", cx + Math.max(-edge, Math.min(edge, x)) * r);
  } };
}

/* ---------- Charts ---------- */

/** One chart. `series`: {data, colour, width|points, name}. x and y are plain arrays.
    `bands()` gives the shaded stretches, {from, to, push, key}, and is asked again on each redraw. */
function chart(el, { x, series, xLabel, yLabel, height = 230, xRange, yRange, marks = [], hline, read, onHover, bands }) {
  const ink = css("--soft"), grid = css("--sky");
  const axis = { stroke: ink, font: "13px Atkinson, sans-serif", labelFont: "13px Atkinson, sans-serif", labelSize: 22,
    grid: { stroke: grid, width: 1 }, ticks: { stroke: css("--line"), size: 5, width: 1 } };
  const make = () => new uPlot({
    width: el.clientWidth, height,
    cursor: { y: false, points: { show: false }, drag: { x: true, y: false } },
    scales: { x: { time: false, ...(xRange && { range: (u, a, z) => u._zoomed ? [a, z] : xRange }) }, y: yRange ? { range: yRange } : {} },
    axes: [{ ...axis, label: xLabel }, { ...axis, label: yLabel, size: 62 }],
    series: [{}, ...series.map((s) => ({
      stroke: s.colour, width: s.points ? 0 : s.width ?? 2, spanGaps: false,
      ...(s.points && { paths: () => null }),
      points: { show: !!s.points, size: s.points || 0, fill: s.colour, width: 0 },
    }))],
    hooks: {
      drawClear: [(u) => bands && drawBands(u, bands())],
      setSelect: [(u) => { u._zoomed = u.select.width > 0; }],
      draw: [(u) => {
        const { ctx, bbox } = u;
        ctx.save();
        ctx.strokeStyle = css("--soft"); ctx.lineWidth = devicePixelRatio;
        for (const m of marks) {
          const px = u.valToPos(m, "x", true);
          if (px < bbox.left || px > bbox.left + bbox.width) continue;
          ctx.beginPath(); ctx.moveTo(px, bbox.top + bbox.height); ctx.lineTo(px, bbox.top + bbox.height - 9 * devicePixelRatio); ctx.stroke();
        }
        if (hline != null) {
          const py = u.valToPos(hline, "y", true);
          ctx.setLineDash([5 * devicePixelRatio, 4 * devicePixelRatio]);
          ctx.beginPath(); ctx.moveTo(bbox.left, py); ctx.lineTo(bbox.left + bbox.width, py); ctx.stroke();
        }
        ctx.restore();
      }],
      setCursor: [(u) => {
        const i = u.cursor.idx;
        const value = i == null || u.cursor.left < 0 ? null : i;
        const out = el.parentElement.querySelector(".readout");
        if (out && read) out.textContent = value == null ? "" : read(value);
        onHover?.(value == null ? null : u.posToVal(u.cursor.left, "x"));
      }],
    },
  }, [x, ...series.map((s) => s.data)], el);
  const plot = make();
  const watch = new ResizeObserver(() => el.clientWidth && plot.setSize({ width: el.clientWidth, height }));
  watch.observe(el);
  charts.push(() => { watch.disconnect(); plot.destroy(); });
  return plot;
}

/** Shade stretches of a chart, stronger where they mattered more. Key ones get a line on top. */
function drawBands(u, bands) {
  const { ctx, bbox } = u, dpr = devicePixelRatio, right = bbox.left + bbox.width;
  ctx.save();
  for (const b of bands) {
    if (Math.abs(b.push) < 0.04) continue;
    // Whole pixels, so that neighbours meet without a seam.
    const from = Math.max(Math.round(u.valToPos(b.from, "x", true)), bbox.left), to = Math.min(Math.round(u.valToPos(b.to, "x", true)), right);
    if (to < from) continue;
    const wide = Math.max(to - from, dpr);
    ctx.fillStyle = css(b.push > 0 ? "--for" : "--against");
    ctx.globalAlpha = 0.55 * Math.min(Math.abs(b.push), 1);
    ctx.fillRect(from, bbox.top, wide, bbox.height);
    if (b.key) { ctx.globalAlpha = 1; ctx.fillRect(from, bbox.top, wide, 4 * dpr); }
  }
  ctx.restore();
}

/** What drove the answer, as bands for a chart whose zero is `shift` hours after the dip.
    Every chart uses one scale, so equal colour means equal weight. Weak pushes stay pale. */
function pushes(s, kind, shift = 0) {
  const why = s.why;
  if (!why) return [];
  const all = [...why.stretches.brightness, ...why.stretches.position], orbit = s.ephemeris.period_d * 24;
  const most = Math.max(0.5, ...all.map((b) => Math.abs(b.push)));
  return why.stretches[kind].flatMap((b) => [-1, 0, 1].map((turn) => {
    const middle = b.hours - shift + turn * orbit;
    return { from: middle - b.length / 2, to: middle + b.length / 2, push: b.push / most, key: b.key };
  }));
}
const BAND_KEY = `<span><i class="band for"></i>Pushed towards the answer</span><span><i class="band against"></i>Pushed against it</span>`;
function clearCharts() { charts.forEach((f) => f()); charts = []; }

/** Break lines where nothing was recorded for half a day or more. */
function withGaps(lc) {
  const out = { time: [], flux: [], trend: [], flat: [] };
  lc.time.forEach((t, i) => {
    if (i && t - lc.time[i - 1] > 0.5) { out.time.push(t - 0.01); for (const k of ["flux", "trend", "flat"]) out[k].push(null); }
    for (const k in out) out[k].push(lc[k][i]);
  });
  return { ...lc, ...out };
}
const dimming = (flux) => flux.map((f) => f == null ? null : (f - 1) * 100);

/** uPlot needs sorted x and one shared x array: merge points and lines onto one axis. */
function merge(...sets) {
  const xs = [...new Set(sets.flatMap((s) => s.x))].sort((a, b) => a - b);
  const at = new Map(xs.map((v, i) => [v, i]));
  return { x: xs, ys: sets.map((s) => {
    const y = new Array(xs.length).fill(undefined);   // undefined: joined across, null: a gap
    s.x.forEach((v, i) => { y[at.get(v)] = s.y[i]; });
    return y;
  }) };
}

/* ---------- Pages ---------- */

function home() {
  // The dip of WASP-121 b as TESS measured it in sector 7 (binned), so the hero is real data.
  const dip = HERO, W = 440, top = 250, deep = 95;
  const px = (h) => W / 2 + h / 4.4 * (W / 2), py = (f) => top + (-f / 1.75) * deep;
  const k = W / 2 / 4.4, r = k * 1.43 / 1.122;   // same hours scale as the curve: first to last touch is 2.86 hours
  main.innerHTML = `
  <section class="hero">
    <div class="hero-text">
      <h1>Find planets by the shadows they cast</h1>
      <p>When a planet crosses its star, the star dims a little, again and again. Skia searches a star's
      light for those repeating dips and works out what causes them: a planet, a pair of stars, a
      neighbour in the same pixel, or noise.</p>
      <form class="search">
        <label class="field"><span>Star number (TIC)</span>
          <input type="text" name="tic" inputmode="numeric" placeholder="22529346" autocomplete="off" required></label>
        <button class="button">Find its sectors</button>
      </form>
      <div id="sectors" aria-live="polite"></div>
      <p class="soft">Or <button class="link" id="pick" type="button">upload your own light curve</button>, a CSV with time (in days) and flux columns.
        <input type="file" id="file" accept=".csv,text/csv" hidden></p>
    </div>
    <figure>
      <svg viewBox="0 0 ${W} 370" role="img" aria-label="A planet crossing its star, above the dip in light it causes">
        <defs><radialGradient id="sun"><stop offset="0" stop-color="#f7d582"/><stop offset=".75" stop-color="#f5c968"/><stop offset="1" stop-color="#eda93f"/></radialGradient></defs>
        <circle cx="${W / 2}" cy="110" r="${r}" fill="url(#sun)"/>
        ${dip.map(([h, f]) => `<circle cx="${px(h).toFixed(1)}" cy="${py(f).toFixed(1)}" r="2.6" fill="${css("--ink")}" opacity=".32"/>`).join("")}
        <line id="now" y1="110" y2="350" stroke="${css("--ink")}" stroke-width="1" opacity=".35"/>
        <circle id="planet" cy="116" r="${(0.122 * r).toFixed(1)}" fill="${css("--ink")}"/>
        <circle id="dot" r="5.5" fill="${css("--umbra")}"/>
      </svg>
      <figcaption>WASP-121 b, drawn to scale over the light TESS recorded. Move along the curve to move the planet.</figcaption>
    </figure>
  </section>
  <section class="known"><h2>Stars to try</h2><ul>${KNOWN.map((s) => `<li><a href="#/star/${s.tic}/${s.sector}">
    <strong>${s.name}</strong><span>${s.text}</span><span class="soft num">TIC ${s.tic}, sector ${s.sector}</span></a></li>`).join("")}</ul></section>`;

  const figure = main.querySelector(".hero svg");
  const [planet, dot, now] = ["planet", "dot", "now"].map((i) => figure.querySelector("#" + i));
  const place = (h) => {
    h = Math.max(-4.3, Math.min(4.3, h));
    const near = dip.reduce((a, d) => Math.abs(d[0] - h) < Math.abs(a[0] - h) ? d : a);
    planet.setAttribute("cx", W / 2 + h * k);
    dot.setAttribute("cx", px(h)); dot.setAttribute("cy", py(near[1]));
    now.setAttribute("x1", px(h)); now.setAttribute("x2", px(h));
  };
  let touched = false;
  figure.addEventListener("pointermove", (e) => {
    touched = true;
    const box = figure.getBoundingClientRect();
    place(((e.clientX - box.left) / box.width * W - W / 2) / (W / 2) * 4.4);
  });
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) place(-0.5);
  else {
    const begin = performance.now();
    const step = (t) => {               // one crossing on arrival, then still
      const f = Math.min((t - begin) / 3800, 1);
      if (touched || !planet.isConnected) return;
      place(-4 + 3.6 * (1 - (1 - f) ** 3));
      if (f < 1) requestAnimationFrame(step);
    };
    place(-4); requestAnimationFrame(step);
  }

  const out = main.querySelector("#sectors");
  main.querySelector("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const tic = e.target.tic.value.replace(/\D/g, ""), button = e.target.querySelector("button"), mine = ticket;
    if (!tic) { out.innerHTML = `<p class="error">Enter the star's TIC number, digits only.</p>`; return; }
    button.disabled = true; out.innerHTML = `<p class="soft">Looking through NASA's archive</p>`;
    try {
      const { sectors } = await api(`/api/stars/${tic}/sectors`);
      if (mine !== ticket) return;
      out.innerHTML = sectors.length
        ? `<p>TESS watched this star in ${sectors.length} sector${sectors.length > 1 ? "s" : ""}, about 27 days each. ${sectors.length > 1 ? "Search them together to find smaller planets, or choose one." : "Choose it to search."}</p>
           ${sectors.length > 1 ? `<p style="margin:.7rem 0"><button type="button" class="button" data-s="all">Search ${sectors.length > MOST_SECTORS ? `${MOST_SECTORS} sectors` : sectors.length === 2 ? "both sectors" : `all ${sectors.length} sectors`} together</button></p>` : ""}
           <div class="sectors">${sectors.map((s) => `<button type="button" data-s="${s}">${s}</button>`).join("")}</div>`
        : `<p class="error">TESS has no 2-minute data for TIC ${tic}. Check the number, or try a star from the list below.</p>`;
      out.querySelectorAll("[data-s]").forEach((b) => b.addEventListener("click", () => { location.hash = `#/star/${tic}/${b.dataset.s}`; }));
    } catch (err) { out.innerHTML = `<p class="error">${esc(err.message)}</p>`; }
    button.disabled = false;
  });
  const file = main.querySelector("#file");
  main.querySelector("#pick").addEventListener("click", () => file.click());
  file.addEventListener("change", async () => {
    if (!file.files[0]) return;
    const data = new FormData(), name = file.files[0].name, mine = ++ticket;
    data.append("file", file.files[0]);
    showWorking(`Searching ${name}`);
    try { const r = await follow(api("/api/upload", { method: "POST", body: data }), mine); if (r) result(r, name); }
    catch (err) { if (mine === ticket) showError(err); }
  });
}

async function star(tic, sector, pixels = false) {
  const mine = ticket;
  showWorking(`Searching TIC ${tic}`);
  try {
    const r = await follow(post("/api/analyze", { tic: +tic, sector: sector === "all" ? null : +sector, pixels }), mine);
    if (r) result(r, `TIC ${tic}, sector${r.star.sectors ? "s " + r.star.sectors.join(", ") : " " + sector}`, r.star.sectors ? null : () => star(tic, sector, true));
  } catch (err) { if (mine === ticket) showError(err); }
}

function verdict(r) {
  const good = r.signals.filter((s) => s.classification);
  if (!good.length) return "No repeating dips stand out from the noise";
  const n = good.length === 1 ? "One repeating dip" : `${good.length} repeating dips`;
  const c = good[0].classification, p = c.probabilities?.[c.class];
  if (c.sure === false) return good.length === 1 ? `${n}, but Skia is not sure what causes it` : `${n}; Skia is not sure what causes the strongest`;
  const how = c.method === "rules" ? "consistent with" : p > 0.8 ? "very likely" : p > 0.5 ? "probably" : "possibly";
  const what = { transit: "a transit", eclipse: "an eclipsing binary", blend: "a neighbouring star", other: "not a planet or eclipse" }[c.class];
  return good.length === 1 ? `${n}, ${how} ${what}` : `${n}; the strongest is ${how} ${what}`;
}

/** For a signal Skia will not name: where it leans, and how strongly. */
function leaning(c) {
  const [a, b] = CLASSES.slice().sort((x, y) => c.probabilities[y] - c.probabilities[x]), share = (k) => (100 * c.probabilities[k]).toFixed(0) + "%";
  return `It leans towards ${CLASS_TEXT[a].split(":")[0]} (${share(a)}), then ${CLASS_TEXT[b].split(":")[0]} (${share(b)}).`;
}

/** How the probabilities came about, and when they are enough to name a cause. */
function judged(c, r) {
  const best = c.sure === false ? "" : `Skia's best reading is ${CLASS_TEXT[c.class]}. `;
  if (c.joined) return `${best}The dip is too faint to judge in single sectors, so networks that learned from joined sectors judged all of them together. ${c.sure === false ? "Skia names no cause for such dips: on stars kept for checking, not even its most confident answers were right often enough." : "Read these numbers with care."}`;
  return `${best}${c.sectors_judged ? `This is the average over the ${c.sectors_judged} sectors that show the dip clearly. ` : ""}${r.model.sure_from ? `Skia names a cause only when a bar reaches the ${(100 * r.model.sure_from).toFixed(0)}% line, because <a href="#/results">its weaker answers are often wrong</a>.` : ""}`;
}

function result(r, title, addPixels, extra = "") {
  clearCharts();
  const s = r.star;
  const facts = [s.tmag && `magnitude ${fixed(s.tmag, 1)}`, s.teff && `${fmt(s.teff, 4)} K`, s.radius && `${fmt(s.radius, 3)} times the Sun's radius`].filter(Boolean);
  const usable = r.signals.filter((x) => x.classification);
  main.innerHTML = `<div class="result">
    <header class="verdict"><p class="soft">${esc(title)}${facts.length ? `. Star: ${facts.join(", ")}.` : ""}</p><h1>${verdict(r)}</h1>${usable[0]?.classification.sure === false ? `<p>${leaning(usable[0].classification)}</p>` : ""}${extra}
      ${usable.length > 1 ? `<div class="tabs" role="tablist" aria-label="Signals">${usable.map((x, i) => `<button role="tab" aria-selected="${!i}" data-i="${i}">Every ${fmt(x.ephemeris.period_d, 4)} days</button>`).join("")}</div>` : ""}
      ${r.signals.length > usable.length ? `<p class="soft">${r.signals.length - usable.length} further signal could not be judged from ${s.sectors ? "these sectors" : "one sector"}.</p>` : ""}
    </header>
    <div id="signal"></div>
    <section class="stack"><h2>The whole light curve</h2>
      <div class="panel"><h3>As recorded</h3><div class="chart" id="raw"></div><p class="readout"></p>
        <div class="legend"><span><i style="background:${css("--ink")}"></i>Brightness</span><span><i style="background:${css("--eclipse")}"></i>Slow trend, removed before searching</span>${r.light_curve.momentum_dumps.length ? "<span>Ticks at the bottom: thruster firings, which can fake a dip</span>" : ""}</div></div>
      <div class="panel"><h3>With the slow trend removed</h3><div class="chart" id="flat"></div><p class="readout"></p>${usable.some((x) => x.why) ? `<p class="note">Purple marks the moments that pushed hardest towards this signal's class.</p>` : ""}</div>
      <div class="panel"><h3>How well each period explains the dips</h3><div class="chart" id="power"></div><p class="readout"></p>
        <p class="note">${s.sectors ? `The dashed line is the detection threshold, ${r.min_sde}. Strength is the combined signal to noise of all the dips but the strongest one, so a single glitch cannot reach it.` : `The dashed line is the detection threshold, SDE ${r.min_sde}. In pure random noise, about one star in a hundred would pass it.`}</p></div>
      <p class="row"><button class="link" id="save" type="button">Download these results (JSON)</button>${addPixels && usable.length && !usable[0].pixels ? `<button class="link" id="px" type="button">Check the pixels too (50 MB download on the server)</button>` : ""}</p>
    </section></div>`;

  const lc = withGaps(r.light_curve);
  chart(main.querySelector("#raw"), { x: lc.time, marks: lc.momentum_dumps, xLabel: "Time (days, BTJD)", yLabel: "Change (%)", height: 210,
    series: [{ data: dimming(lc.flux), colour: css("--ink"), points: 2.5 }, { data: dimming(lc.trend), colour: css("--eclipse"), width: 2 }],
    read: (i) => lc.flux[i] == null ? "" : `Day ${fixed(lc.time[i], 2)}: ${fixed((lc.flux[i] - 1) * 100, 3)}%, trend ${fixed((lc.trend[i] - 1) * 100, 3)}%` });
  let shown = null;                   // the signal whose reasons are shaded on the light curve
  const reasons = () => {
    if (!shown?.why) return [];
    const { t0_btjd: t0, period_d: p } = shown.ephemeris, first = lc.time[0], last = lc.time.at(-1), out = [];
    const key = pushes(shown, "brightness").filter((b) => b.key && Math.abs(b.from + b.to) <= p * 24);
    for (let n = Math.floor((first - t0) / p); t0 + n * p <= last + p; n++) for (const b of key) out.push({ ...b, from: t0 + n * p + b.from / 24, to: t0 + n * p + b.to / 24 });
    return out;
  };
  const whole = chart(main.querySelector("#flat"), { x: lc.time, bands: reasons, xLabel: "Time (days, BTJD)", yLabel: "Change (%)", height: 210,
    series: [{ data: dimming(lc.flat), colour: css("--ink"), points: 2.5 }],
    read: (i) => lc.flat[i] == null ? "" : `Day ${fixed(lc.time[i], 2)}: ${fixed((lc.flat[i] - 1) * 100, 3)}%` });
  const pg = r.periodogram;
  if (pg) chart(main.querySelector("#power"), { x: pg.period, xLabel: "Period (days)", yLabel: s.sectors ? "Strength" : "Strength (SDE)", height: 210, hline: r.min_sde,
    series: [{ data: pg.power, colour: css("--ink"), width: 1.5 }], read: (i) => `${fixed(pg.period[i], 4)} days: ${fixed(pg.power[i], 1)}` });

  main.querySelector("#save").addEventListener("click", () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(r)], { type: "application/json" }));
    a.download = `skia-${title.replace(/[^a-z0-9]+/gi, "-").toLowerCase()}.json`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  main.querySelector("#px")?.addEventListener("click", addPixels);

  const shared = charts; charts = [];
  let own = [];
  const show = (i) => {
    own.forEach((f) => f()); charts = [];
    if (usable[i]) signal(main.querySelector("#signal"), usable[i], r);
    shown = usable[i]; whole.redraw(false);
    own = charts; charts = [...shared, ...own];
  };
  show(0);
  main.querySelectorAll("[role=tab]").forEach((b) => b.addEventListener("click", () => {
    main.querySelectorAll("[role=tab]").forEach((o) => o.setAttribute("aria-selected", o === b));
    show(+b.dataset.i);
  }));
  scrollTo(0, 0); main.focus({ preventScroll: true });
}

function checkList(checks) {
  return `<ul class="checks">${checks.map((k) => {
    const [cls, word] = k.passed == null ? ["unknown", "Unknown"] : k.passed ? ["pass", "✓ Yes"] : ["fail", "✕ No"];
    return `<li><span class="state ${cls}">${word}</span><span>${esc(k.name)} <span class="soft">(${esc(k.detail)})</span></span></li>`; }).join("")}</ul>`;
}

function signal(el, s, r) {
  const e = s.ephemeris, c = s.classification, f = s.folded, fit = s.fit;
  const rp = fit ? fit.rp_over_rs.value : Math.sqrt(Math.max(e.depth, 0));
  // Star radii crossed per hour, from the fitted orbit or, without one, from the dip's length.
  const speed = fit ? 2 * Math.PI * fit.a_over_rs.value / (fit.period_d.value * 24) : 2 * (1 + rp) / (e.dur_d * 24);
  const scene = starScene({ rp, b: fit ? fit.impact.value : 0, teff: r.star.teff, label: "The star with the crossing body drawn to scale" });
  const range = (q, d, unit) => `<td class="num">${fixed(q.value, d)} ${unit}</td><td class="num soft">${fixed(q.low, d)} to ${fixed(q.high, d)}</td>`;
  const planetLike = c.class === "transit";
  const odd = f.odd, hours = f.bin_hours;
  el.innerHTML = `<div class="result">
    <section class="main-view">
      <div class="shadow"><h2>${planetLike ? "The shadow, to scale" : "If it were one dark body"}</h2>${scene.svg}
        <p class="note">${s.planet_radius_earth ? `A dip this deep needs a body ${fmt(s.planet_radius_earth, 2)} times Earth's width${planetLike ? "" : ", if it crosses this star"}.` : "The star's size is unknown, so the body's size is too."} Move along the curve to move it.</p></div>
      <div><h2>Every dip, stacked</h2><div class="chart" id="fold"></div><p class="readout"></p>
        <div class="legend"><span><i style="background:${css("--other")}"></i>Measurements</span><span><i style="background:${css("--ink")}"></i>Average</span>${fit ? `<span><i style="background:${css("--transit")}"></i>Fitted planet model</span>` : ""}${s.why ? BAND_KEY : ""}</div></div>
    </section>
    <section class="two">
      <div class="stack"><h2>What it looks like</h2>
        ${c.probabilities ? `<dl class="bars"${r.model.sure_from && !c.joined ? ` style="--line-at:${100 * r.model.sure_from}%"` : ""}>${CLASSES.map((k) => `<dt><span>${k[0].toUpperCase() + k.slice(1)}</span></dt>
          <dd class="track" style="margin:0"><span class="fill" style="width:${100 * c.probabilities[k]}%;background:${css("--" + k)}"></span></dd>
          <dd class="num" style="margin:0">${(100 * c.probabilities[k]).toFixed(0)}% <span class="soft">±${(100 * c.spread[k]).toFixed(0)}</span></dd>`).join("")}</dl>
          ${c.sure === false ? `<p><strong>Not sure.</strong> ${leaning(c)}</p>` : ""}
          <p class="note">${judged(c, r)} The ± is how much its ${r.model.networks} networks disagree.</p>`
        : `<p>By fixed rules, this looks like ${CLASS_TEXT[c.class]}.</p><p class="note">No trained model is installed yet, so there are no probabilities to show.</p>`}
        ${s.significant ? "" : `<p class="error">Weak signal: its SNR is below ${r.min_snr}. Treat any reading with care.</p>`}</div>
      <div class="stack"><h2>Checks a human would make</h2>${checkList(c.rules.checks)}</div>
    </section>
    ${s.why ? whySection(s) : ""}
    <section class="stack"><h2>Measurements</h2><div class="scroll"><table><thead><tr><th>Quantity</th><th class="num">Value</th><th class="num">${fit ? "68% range" : ""}</th></tr></thead><tbody>
      ${fit ? `<tr><th>Period</th>${range(fit.period_d, 5, "days")}</tr><tr><th>Length of each dip</th>${range(fit.duration_h, 2, "hours")}</tr>
        <tr><th>Depth</th>${range(fit.depth_ppm, 0, "ppm")}</tr><tr><th>Planet width / star width</th>${range(fit.rp_over_rs, 4, "")}</tr>`
      : `<tr><th>Period</th><td class="num">${fixed(e.period_d, 4)} days</td><td></td></tr><tr><th>Length of each dip</th><td class="num">${fixed(e.dur_d * 24, 1)} hours</td><td></td></tr>
        <tr><th>Depth</th><td class="num">${fixed(e.depth * 1e6, 0)} ppm</td><td></td></tr>`}
      ${r.star.sectors ? `<tr><th>Detection strength</th><td class="num">${fixed(e.sde, 1)}</td><td class="num soft">needs ${r.min_sde}</td></tr>` : `<tr><th>Detection strength (SDE)</th><td class="num">${fixed(e.sde, 1)}</td><td class="num soft">false-alarm chance ${e.fap == null ? "unknown" : e.fap <= 1e-4 ? "under 0.01%" : fmt(100 * e.fap, 2) + "%"}, if noise is random</td></tr>`}
      <tr><th>Signal to noise</th><td class="num">${fixed(e.snr, 1)}</td><td class="num soft">${e.n_transits} dips seen</td></tr></tbody></table></div>
      ${fit && !fit.converged ? `<p class="error">The fit had not fully settled, so its ranges may be too narrow.</p>` : ""}
      ${s.fit_error ? `<p class="soft">No model fit: ${esc(s.fit_error)}.</p>` : ""}
      ${!fit && !planetLike ? `<p class="note">Only transits get a planet model fit, so these are direct measurements without ranges.</p>` : ""}</section>
    <section class="stack"><h2>Signs of an impostor</h2><div class="three">
      <div class="panel"><h3>Alternate dips</h3><div class="chart" id="oddeven"></div><p class="readout"></p>
        <div class="legend"><span><i style="background:${css("--transit")}"></i>Odd</span><span><i style="background:${css("--eclipse")}"></i>Even</span></div><p class="note">Different depths mean two stars.</p></div>
      <div class="panel"><h3>Half an orbit later</h3><div class="chart" id="second"></div><p class="readout"></p><p class="note">A deep dip here means the hidden body shines too.</p></div>
      <div class="panel"><h3>Where the light went missing</h3>${s.centroid.offset_px == null ? `<p class="note">This light curve has no position data.</p>` : `<div class="chart" id="centroid"></div><p class="readout"></p>
        <div class="legend"><span><i style="background:${css("--transit")}"></i>Column</span><span><i style="background:${css("--eclipse")}"></i>Row</span></div>
        <p class="note">Implied source ${fixed(s.centroid.offset_px, 2)} pixels from the star (${fixed(s.centroid.offset_sigma, 1)} sigma). A bump in the middle of a pixel or more points to a neighbour.</p>`}</div>
    </div></section>
    ${s.pixels ? `<section class="stack"><h2>In the pixels</h2>${s.pixels.error ? `<p class="error">${esc(s.pixels.error)}</p>` : `<div class="pixels"><figure style="margin:0"><canvas id="image"></canvas><figcaption class="note">The star, on average</figcaption></figure><figure style="margin:0"><canvas id="diff"></canvas><figcaption class="note">Light lost during the dips</figcaption></figure>
      <p>${s.pixels.offset_px == null ? "The dips are too shallow to place in the pixels." : `The lost light is centred ${fixed(s.pixels.offset_px, 2)} pixels (${fixed(s.pixels.offset_arcsec, 0)} arcseconds) from the star. Stars that are the true source usually land within about half a pixel.`}<br><span class="soft">The cross marks the star. Outlined pixels are the ones TESS added up.</span></p></div>`}</section>` : ""}
  </div>`;

  const place = scene.attach(el);
  place(0);
  const sets = [{ x: f.hours, y: dimming(f.flux) }, { x: hours, y: dimming(f.local) }];
  if (fit) sets.push({ x: fit.model.hours, y: dimming(fit.model.flux) });
  const m = merge(...sets);
  chart(el.querySelector("#fold"), { x: m.x, xLabel: "Hours from the middle of the dip", yLabel: "Change (%)", height: 300,
    bands: () => pushes(s, "brightness"),
    series: [{ data: m.ys[0], colour: css("--other"), points: 2.5 }, { data: m.ys[1], colour: css("--ink"), width: 2 }, ...(fit ? [{ data: m.ys[2], colour: css("--transit"), width: 2.5 }] : [])],
    read: (i) => `${fixed(m.x[i], 2)} hours from the middle: ${fixed(at(hours, dimming(f.local), m.x[i]), 3)}% on average`,
    onHover: (h) => place(h == null ? 0 : h * speed) });

  const lo = Math.min(...f.local, ...odd, ...f.even), hi = Math.max(...f.local, ...odd, ...f.even), pad = (hi - lo) * 0.08;
  const yRange = [(lo - pad - 1) * 100, (hi + pad - 1) * 100];
  const small = { xLabel: "Hours", yLabel: "Change (%)", height: 190 };
  chart(el.querySelector("#oddeven"), { ...small, x: hours, yRange, series: [{ data: dimming(odd), colour: css("--transit") }, { data: dimming(f.even), colour: css("--eclipse") }],
    read: (i) => `Odd ${fixed((odd[i] - 1) * 100, 3)}%, even ${fixed((f.even[i] - 1) * 100, 3)}%` });
  chart(el.querySelector("#second"), { ...small, x: hours, yRange, bands: () => pushes(s, "brightness", e.period_d * 12), series: [{ data: dimming(f.secondary), colour: css("--ink") }], read: (i) => `${fixed((f.secondary[i] - 1) * 100, 3)}%` });
  if (s.centroid.offset_px != null) {
    const span = Math.max(1.5, ...f.centroid_px.flat().map(Math.abs));
    chart(el.querySelector("#centroid"), { ...small, yLabel: "Pixels", x: hours, yRange: [-span, span], bands: () => pushes(s, "position"), series: [{ data: f.centroid_px[0], colour: css("--transit") }, { data: f.centroid_px[1], colour: css("--eclipse") }],
      read: (i) => `Column ${fixed(f.centroid_px[0][i], 2)}, row ${fixed(f.centroid_px[1][i], 2)}` });
  }
  if (s.why && f.orbit) chart(el.querySelector("#orbit"), { x: f.orbit_hours, xLabel: "Hours from the middle of the dip", yLabel: "Change (%)", height: 230,
    bands: () => pushes(s, "brightness"), series: [{ data: dimming(f.orbit), colour: css("--ink"), width: 1.5 }],
    read: (i) => `${fixed(f.orbit_hours[i], 1)} hours: ${fixed((f.orbit[i] - 1) * 100, 3)}%` });
  if (s.pixels && !s.pixels.error) {
    drawPixels(el.querySelector("#image"), s.pixels.image, s.pixels, true);
    drawPixels(el.querySelector("#diff"), s.pixels.difference, s.pixels, false);
  }
}

function pushBars(w) {
  const kinds = Object.entries(w.evidence ?? {}).sort((a, b) => b[1] - a[1]);
  const most = Math.max(0.5, ...kinds.map(([, v]) => Math.abs(v)));
  return `<ul class="pushes">${kinds.map(([k, v]) => `<li><span>${EVIDENCE[k]}</span>
        <span class="lane"><span class="${v < 0 ? "against" : "for"}" style="width:${50 * Math.abs(v) / most}%"></span></span><span class="num">${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(1)}</span></li>`).join("")}</ul>`;
}

/** The reasons, in words and bars. Every number was measured by changing the model's inputs. */
function whySection(s) {
  const w = s.why, share = (v) => `${(100 * v).toFixed(0)}%`, name = w.class;
  const kinds = Object.entries(w.evidence ?? {}).sort((a, b) => b[1] - a[1]);
  const [first, second] = kinds, against = kinds.at(-1);
  const lower = (k) => { const t = EVIDENCE[k]; return t[0].toLowerCase() + t.slice(1); };
  const lead = !kinds.length || first[1] <= 0 ? "" : `<p>Most in favour of ${name}: <strong>${lower(first[0])}</strong>${second[1] > 0.25 * first[1] ? `, then ${lower(second[0])}` : ""}.${against[1] < -0.1 * first[1] ? ` Against it: ${lower(against[0])}.` : ""}</p>`;
  // Judge by the measured effect of flattening every curve, not by how the shading looks.
  const small = Math.abs(w.probability - w.all_flat) < 0.1;
  const test = small
    ? `The curves decide little here. With every curve flattened, and only the measured numbers left, Skia still gives ${name} ${share(w.all_flat)}, against ${share(w.probability)} with them.`
    : `Skia gives ${name} ${share(w.probability)}. Flatten only the stretches marked with a solid line on top, and that becomes ${share(w.without_key)}. Flatten everything except them, and it becomes ${share(w.only_key)}.`;
  return `<section class="stack"><h2>${s.classification.sure === false ? "Why Skia leans this way" : "Why Skia decided this"}</h2>${s.classification.explained_sector ? `<p class="note">The answer averages ${s.classification.sectors_judged} sectors. These are the reasons in sector ${s.classification.explained_sector}, the one most sure of it.</p>` : ""}${lead}
    <div class="${kinds.length ? "two" : ""}">
      ${kinds.length ? `<div class="stack"><h3>What counted, for and against</h3>${pushBars(w)}
        <p class="note">Each kind of evidence is swapped for that of other real signals, to see how far the answer moves. At +0.7 it doubles the odds of ${name}, and at −0.7 it halves them.</p></div>` : ""}
      <div class="stack"><h3>Where on the curve it looked</h3><div class="panel"><div class="chart" id="orbit"></div><p class="readout"></p><div class="legend">${BAND_KEY}</div></div>
        <p class="note">${test}</p></div>
    </div>
    <p class="note">The same shading is on the other charts. This shows what the model used. It does not show that the model is right.</p></section>`;
}

function at(xs, ys, x) {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if (Math.abs(xs[i] - x) < Math.abs(xs[best] - x)) best = i;
  return ys[best];
}

function drawPixels(canvas, grid, p, log) {
  const n = 24, rows = grid.length, cols = grid[0].length, ctx = canvas.getContext("2d");
  canvas.width = cols * n; canvas.height = rows * n;
  const v = grid.map((row) => row.map((x) => log ? Math.log10(Math.max(x, 1)) : Math.max(x, 0)));
  const flat = v.flat(), lo = log ? Math.min(...flat) : 0, hi = Math.max(...flat);
  // One hue, light to dark. Row 0 is at the bottom, as astronomers draw it.
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
    const t = hi > lo ? (v[y][x] - lo) / (hi - lo) : 0;
    ctx.fillStyle = `rgb(${[233, 237, 245].map((a, i) => Math.round(a + ([28, 33, 64][i] - a) * t))})`;
    ctx.fillRect(x * n, (rows - 1 - y) * n, n, n);
    if (p.aperture[y][x]) { ctx.strokeStyle = css("--blend"); ctx.lineWidth = 2; ctx.strokeRect(x * n + 1.5, (rows - 1 - y) * n + 1.5, n - 3, n - 3); }
  }
  const cx = (p.target_col + 0.5) * n, cy = (rows - 0.5 - p.target_row) * n;
  for (const [colour, width] of [["#fff", 6], [css("--eclipse"), 3]]) {
    ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.beginPath();
    ctx.moveTo(cx - 9, cy); ctx.lineTo(cx + 9, cy); ctx.moveTo(cx, cy - 9); ctx.lineTo(cx, cy + 9); ctx.stroke();
  }
}

function sandbox() {
  main.innerHTML = `<div class="page"><header><h1>Hide a planet and see if Skia finds it</h1>
    <p>This adds a made-up planet's shadow to the real light of a quiet star, then runs the full search. Shrink the planet until Skia loses it.</p></header>
    <form class="controls">
      <label class="field"><span>Planet size: <b id="size"></b></span><input type="range" name="radius" min="0.5" max="14" step="0.25" value="4"></label>
      <label class="field"><span>Time between crossings: <b id="period"></b></span><input type="range" name="period" min="0.5" max="12" step="0.1" value="4"></label>
      <button class="button" style="justify-self:start">Hide it and search</button></form>
    <p class="soft">The star is TIC ${SANDBOX.tic}, sector ${SANDBOX.sector}. Where in its orbit the planet starts is random each time.</p></div>`;
  const form = main.querySelector("form");
  const words = () => {
    main.querySelector("#size").textContent = `${form.radius.value} times Earth's width`;
    main.querySelector("#period").textContent = `${form.period.value} days`;
  };
  form.addEventListener("input", words); words();
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const mine = ++ticket, data = { ...SANDBOX, radius_earth: +form.radius.value, period_d: +form.period.value };
    showWorking("Hiding a planet, then looking for it");
    try {
      const r = await follow(post("/api/sandbox", data), mine);
      if (!r) return;
      const j = r.injected;
      const alias = { "P/2": " at half the true period", "2P": " at twice the true period" }[j.alias] ?? "";
      result(r, "Test star with a hidden planet", null, `<p><strong>${j.recovered ? `Found${alias}.` : "Missed."}</strong> You hid a planet ${j.radius_earth} times Earth's width, crossing every ${j.period_d} days and blocking about ${fmt(j.depth_ppm, 3)} ppm of the light. <a href="#/sandbox" id="again">Hide another</a></p>`);
      main.querySelector("#again").addEventListener("click", (ev) => { ev.preventDefault(); ticket++; clearCharts(); sandbox(); });
    } catch (err) { if (mine === ticket) showError(err); }
  });
}

const MODEL_NAMES = { rules: "Fixed rules", trees: "Boosted trees", cnn: "CNN", cnn_pretrained: "CNN, pretrained on Kepler", cnn_no_centroid: "CNN without position data", cnn_no_secondary: "CNN without the half-orbit view", transformer: "Transformer" };

/** The class Skia names for a row of scores, or "not sure" below the threshold. */
function says(x, threshold) {
  const top = CLASSES.reduce((a, b) => x["p_" + b] > x["p_" + a] ? b : a);
  return x["p_" + top] >= threshold ? top : `<span class="soft">not sure</span>`;
}

/** What it is worth to say "not sure", and how stated confidence compares with being right. */
function trust(c, pct) {
  const parts = [["test", "Test stars"], ["holdout", "Unseen sectors"]].filter(([k]) => c[k]);
  const right = (p) => p.right == null ? "–" : `${pct(p.right)} <span class="soft">(${pct(p.right_95[0])} to ${pct(p.right_95[1])})</span>`;
  const steps = [...new Set(parts.flatMap(([k]) => c[k].bins.map((b) => b.from)))].sort((a, b) => a - b);
  return `<p>Skia names a cause only at ${pct(c.threshold)} confidence or more, and otherwise says it is not sure. That line was set on ${c.chosen_on} separate validation signals, where the answers above it are right at least ${pct(c.target)} of the time.</p>
    <div class="two"><div class="stack"><h3>What saying "not sure" is worth</h3><div class="scroll"><table><thead><tr><th></th>${parts.map(([, n]) => `<th class="num">${n}</th>`).join("")}</tr></thead><tbody>
      <tr><th>Says "not sure"</th>${parts.map(([k]) => `<td class="num">${pct(1 - c[k].share_given)}</td>`).join("")}</tr>
      <tr><th>Right when it names a cause</th>${parts.map(([k]) => `<td class="num">${right(c[k].given)}</td>`).join("")}</tr>
      <tr><th>Best guess right when not sure</th>${parts.map(([k]) => `<td class="num">${right(c[k].held_back)}</td>`).join("")}</tr></tbody></table></div>
      <p class="note">For a star of your own, the unseen sectors are the closer guide.</p></div>
    <div class="stack"><h3>How often each confidence is right</h3><div class="scroll"><table><thead><tr><th>Confidence</th>${parts.map(([, n]) => `<th class="num">${n}</th>`).join("")}</tr></thead><tbody>${steps.map((from) => {
      const at = parts.map(([k]) => c[k].bins.find((b) => b.from === from)), to = at.find(Boolean).to;
      return `<tr><th>${from ? `${pct(from)} to ${pct(to)}` : `Under ${pct(to)}`}</th>${at.map((b) => `<td class="num">${b ? `${pct(b.right)} <span class="soft">of ${b.count}</span>` : "–"}</td>`).join("")}</tr>`; }).join("")}</tbody></table></div></div></div>`;
}

async function results() {
  const mine = ticket;
  main.innerHTML = `<div class="page"><p class="soft" role="status">Loading results</p></div>`;
  let metrics, measurements, together, sure, rows;
  try { [{ metrics, measurements, sector_measurements: together, confidence: sure }, rows] = await Promise.all([api("/api/metrics"), api("/api/predictions")]); }
  catch (err) { if (mine === ticket) showError(err); return; }
  if (mine !== ticket) return;
  const pct = (v) => v == null ? "–" : (100 * v).toFixed(0) + "%", two = (v) => v == null ? "–" : v.toFixed(2);
  const interval = (v) => v ? ` <span class="soft">(${two(v[0])} to ${two(v[1])})</span>` : "";
  let html = `<header><h1>How well it works</h1><p>Every score here comes from stars the models never saw while training, split by star so that no star appears on both sides.</p></header>`;
  if (!metrics && !measurements) html += `<section class="stack"><h2>No model has been trained yet</h2><p>Until one is, Skia sorts signals with fixed rules and shows no probabilities. Train a model with the two Kaggle notebooks, copy its files into the models folder and restart the server. The scores will then appear here.</p></section>`;
  if (metrics) {
    const best = metrics.models[metrics.published], t = best.test;
    html += `${metrics.quick_trial ? `<p class="error">These numbers come from a quick trial run, not a full training.</p>` : ""}
    <section class="stack"><h2>Models compared</h2><div class="scroll"><table><thead><tr><th>Model</th><th class="num">Macro F1, test stars</th><th class="num">Planet ROC AUC</th><th class="num">Blends found</th><th class="num">Macro F1, unseen sectors ${metrics.holdout_sectors.join(", ")}</th></tr></thead><tbody>
      ${Object.entries(metrics.models).map(([k, m]) => `<tr><th>${MODEL_NAMES[k] ?? k}${k === metrics.published ? " <strong>(used here)</strong>" : ""}</th><td class="num">${two(m.test?.macro_f1)}${interval(m.test?.macro_f1_95)}</td><td class="num">${two(m.test?.planet_roc_auc)}</td><td class="num">${pct(m.test?.per_class.blend.recall)}</td><td class="num">${two(m.holdout?.macro_f1)}</td></tr>`).join("")}</tbody></table></div>
      <p class="note">Ranges in brackets are 95% intervals. The model used here was chosen on separate validation stars, not on these scores.</p></section>
    <section class="two"><div class="stack"><h2>Class by class</h2><div class="scroll"><table><thead><tr><th>Class</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">Stars</th></tr></thead><tbody>${CLASSES.map((c) => `<tr><th>${c}</th><td class="num">${pct(t.per_class[c].precision)}</td><td class="num">${pct(t.per_class[c].recall)}</td><td class="num">${t.per_class[c].count}</td></tr>`).join("")}</tbody></table></div></div>
      <div class="stack"><h2>What gets mixed up</h2><div class="scroll"><table class="confusion"><thead><tr><th>True, down</th>${CLASSES.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${t.confusion.map((row, i) => { const n = Math.max(row.reduce((a, b) => a + b), 1); return `<tr><th>${CLASSES[i]}</th>${row.map((v) => `<td class="num" style="background:rgb(37 125 224 / ${(0.55 * v / n).toFixed(2)})">${v}</td>`).join("")}</tr>`; }).join("")}</tbody></table></div></div></section>
    <section class="stack"><h2>Can its confidence be trusted?</h2><p>On average, stated confidence is off by ${pct(t.ece)} from how often it is right (${pct(metrics.ece_before_calibration)} before calibration).</p>${sure?.threshold ? trust(sure, pct) : ""}
      ${metrics.unexplained_false_positives ? `<p>A harder test: ${metrics.unexplained_false_positives.false_positives} false positives whose cause nobody recorded. Skia wrongly calls ${pct(metrics.unexplained_false_positives.called_transit[metrics.published])} of them transits${sure?.threshold && sure.unexplained_false_positives ? `, and is sure of it for ${pct(sure.unexplained_false_positives.called_transit_and_sure / sure.unexplained_false_positives.count)}` : ""}.</p>` : ""}</section>`;
  }
  if (measurements) {
    const p = measurements.parameters, inj = measurements.injection;
    html += `<section class="two">${inj ? `<div class="stack"><h2>Hidden planets found</h2><div class="scroll"><table><thead><tr><th>Planet width (Earths)</th><th class="num">Found</th><th class="num">Tried</th></tr></thead><tbody>${Object.entries(inj.by_radius).sort((a, b) => a[0] - b[0]).map(([k, v]) => `<tr><th>${k}</th><td class="num">${pct(v.recovered)}</td><td class="num">${v.count}</td></tr>`).join("")}</tbody></table></div><p class="note">Made-up planets added to real quiet stars, one sector each. Turned upside down, ${pct(inj.false_alarm_rate_inverted)} of the same stars gave a false alarm.</p></div>` : ""}
      ${p?.period_d ? `<div class="stack"><h2>Accuracy of measurements</h2><div class="scroll"><table><thead><tr><th>Quantity</th><th class="num">Typical error</th><th class="num">Catalogue value in 68% range</th></tr></thead><tbody>${[["period_d", "Period"], ["duration_h", "Length of dip"], ["depth_ppm", "Depth"]].map(([k, n]) => `<tr><th>${n}</th><td class="num">${fmt(p[k].median_error_pct, 2)}%</td><td class="num">${pct(p[k].inside_68_interval)}</td></tr>`).join("")}</tbody></table></div><p class="note">${p.fitted} known planets. Honest ranges should contain the catalogue value about 68% of the time.</p></div>` : ""}</section>`;
  }
  if (together) {
    const line = (name, v) => `<tr><th>${name}</th>${["one", "each", "all"].map((k) => `<td class="num">${pct(v[k].share)}</td>`).join("")}<td class="num">${v.one.count}</td></tr>`;
    html += `<section class="stack"><h2>Several sectors together</h2><p>The same planets hidden in every sector of ${together.stars} quiet stars, half of them with ${together.median_sectors} sectors or more.</p>
      <div class="scroll"><table><thead><tr><th>Planet width (Earths)</th><th class="num">Found in one sector</th><th class="num">Found in any sector, each searched alone</th><th class="num">Found with sectors combined</th><th class="num">Tried</th></tr></thead><tbody>
      ${Object.entries(together.by_radius).sort((a, b) => a[0] - b[0]).map(([k, v]) => line(k, v)).join("")}${line("False alarms, on stars turned upside down", together.false_alarms_inverted)}</tbody></table></div></section>`;
  }
  if (rows.length) html += `<section class="stack"><h2>Every unseen star</h2><div class="row"><label class="field"><span>Show</span><select id="which"><option value="holdout">Unseen sectors</option><option value="test">Test stars</option></select></label>
      <label class="field"><span>Sort by</span><select id="sort">${CLASSES.map((c) => `<option value="p_${c}">${c} score</option>`).join("")}</select></label></div>
      <div class="scroll"><table><thead><tr><th>Star</th><th>Signal</th><th>Catalogue says</th>${sure?.threshold ? "<th>Skia says</th>" : ""}${CLASSES.map((c) => `<th class="num">${c}</th>`).join("")}</tr></thead><tbody id="rows"></tbody></table></div></section>`;
  main.innerHTML = `<div class="page">${html}</div>`;
  if (rows.length) {
    const which = main.querySelector("#which"), sort = main.querySelector("#sort");
    const draw = () => { main.querySelector("#rows").innerHTML = rows.filter((x) => x.split === which.value).sort((a, b) => b[sort.value] - a[sort.value]).slice(0, 200).map((x) => `<tr><th><a href="#/star/${x.tic}/${x.sector}">TIC ${x.tic}</a></th><td>${esc(x.signal)}</td><td>${x.label === "fp_unspecified" ? "false positive, cause unknown" : esc(x.label)}</td>${sure?.threshold ? `<td>${says(x, sure.threshold)}</td>` : ""}${CLASSES.map((c) => `<td class="num">${pct(x["p_" + c])}</td>`).join("")}</tr>`).join(""); };
    which.addEventListener("change", draw); sort.addEventListener("change", draw); draw();
  }
}

/* ---------- Unconfirmed candidates ---------- */
const SIZES = [["all", "Any size", 0, Infinity], ["small", "Up to 2 Earths", 0, 2], ["middle", "2 to 6 Earths", 2, 6], ["large", "Over 6 Earths", 6, Infinity]];
const PER_PAGE = 50;
async function candidates() {
  const mine = ticket;
  main.innerHTML = `<div class="page"><p class="soft" role="status">Loading candidates</p></div>`;
  let check, rows;
  try { ({ check, rows } = await api("/api/candidates")); }
  catch (err) { if (mine === ticket) showError(err); return; }
  if (mine !== ticket) return;
  if (!check) { main.innerHTML = `<div class="page"><h1>Unconfirmed candidates</h1><p>No ranking has been made yet. Run scripts/rank_candidates.py to make one.</p></div>`; return; }
  const pct = (v) => v == null ? "–" : (100 * v).toFixed(0) + "%", c = check.candidates, line = check.top.at_least;
  main.innerHTML = `<div class="page">
    <header><h1>Unconfirmed candidates</h1>
      <p>TESS has flagged these stars, but nobody has settled yet whether a planet causes the dips. Skia searched each star itself and ranked what it found by how much it looks like a planet. A high place means worth a closer look. None of these is a discovery. Choose one for a one-page summary.</p></header>
    <section class="stack"><h2>The list</h2>
      <div class="row"><label class="field"><span>Show</span><select id="which"><option value="clear">Clear dips</option><option value="faint">Faint dips, not sure</option></select></label>
        <label class="field"><span>Planet width, if it is one</span><select id="size">${SIZES.map(([k, n]) => `<option value="${k}">${n}</option>`).join("")}</select></label>
        <p class="soft" id="count" role="status"></p></div>
      <p class="note" id="about" hidden>These dips are too faint for single sectors, so Skia judged all sectors joined together. Only ${check.faint.signals} settled signals were this faint, too few to test the scores. Skia is not sure about any of them.</p>
      <div class="scroll"><table><thead><tr><th class="num">Place</th><th>Candidate</th><th class="num">Transit score</th><th class="num">Period (days)</th><th class="num">Width (Earths)</th><th class="num">Dips seen</th><th>Failed checks</th></tr></thead><tbody id="rows"></tbody></table></div>
      <p><button type="button" class="link" id="more">Show ${PER_PAGE} more</button></p></section>
    <section class="stack"><h2>Can the ranking be trusted?</h2>
      <p>Skia ranked ${check.signals} signals that are already settled and that it never trained on. ${pct(check.top.planet_share.share)} of those scoring ${pct(line)} or more were real planets (95% range ${pct(check.top.planet_share.low)} to ${pct(check.top.planet_share.high)}).</p>
      <div class="scroll"><table><thead><tr><th>Transit score</th><th>Really planets</th><th class="num">Share</th><th class="num">Settled signals</th></tr></thead><tbody>
        ${Object.entries(check.planet_share_by_score).map(([k, v]) => { const [a, b] = k.split(" to "); return `<tr><th>${pct(+a)} to ${pct(+b)}</th><td class="track" style="width:45%"><span class="fill" style="width:${(100 * (v.share ?? 0)).toFixed(1)}%;background:${css("--transit")};height:16px"></span></td><td class="num">${pct(v.share)}</td><td class="num">${v.count}</td></tr>`; }).join("")}</tbody></table></div>
      <p>${c.already_published} candidates have been published as planets since, although the list still calls them candidates. Skia, which had not seen them, gives ${pct(c.published_in_top.share)} of them a score of ${pct(line)} or more, against ${pct(c.rest_in_top.share)} of the open ones. They are left out of the list above.</p>
      <p class="note">Expect fewer planets in the open list than among settled signals: the easy cases get settled first. Candidates that follow-up notes call a binary or a neighbouring star are left out too (${c.noted_as_binary_or_neighbour}).</p></section></div>`;
  const size = main.querySelector("#size"), which = main.querySelector("#which"), more = main.querySelector("#more");
  let shown = PER_PAGE;
  const draw = () => {
    const [, , low, high] = SIZES.find(([k]) => k === size.value);
    const group = rows.filter((x) => x.faint === (which.value === "faint"));
    main.querySelector("#about").hidden = which.value !== "faint";
    const fit = size.value === "all" ? group : group.filter((x) => x.radius_earth != null && x.radius_earth > low && x.radius_earth <= high);
    main.querySelector("#count").textContent = `${fit.length} candidates, ${fit.filter((x) => x.score >= line).length} of them scoring ${pct(line)} or more`;
    main.querySelector("#rows").innerHTML = fit.slice(0, shown).map((x) => `<tr><td class="num">${x.rank}</td><th><a href="#/candidates/${encodeURIComponent(x.signal)}">${esc(x.signal)}</a><br><span class="soft num">TIC ${x.tic}</span></th><td class="num">${pct(x.score)}</td><td class="num">${fixed(x.period_d, 4)}</td><td class="num">${fmt(x.radius_earth, 2)}</td><td class="num">${x.n_dips}</td><td>${esc(x.failed_checks || "none")}</td></tr>`).join("");
    more.hidden = shown >= fit.length;
  };
  for (const menu of [size, which]) menu.addEventListener("change", () => { shown = PER_PAGE; draw(); });
  more.addEventListener("click", () => { shown += PER_PAGE; draw(); });
  draw();
}

/* ---------- One page about one candidate ---------- */
function sizeInWords(earths) {
  if (earths == null) return "Its size is unknown, because the star's size is unknown";
  const kin = earths < 1.25 ? "about Earth's size" : earths < 2 ? "a little larger than Earth" : earths < 3.5 ? "between Earth and Neptune in size"
    : earths < 6 ? "about Neptune's size" : earths < 9.5 ? "between Neptune and Jupiter in size" : earths < 16 ? "about Jupiter's size" : "larger than Jupiter";
  return `It would be ${fmt(earths, 2)} times as wide as Earth, ${kin}`;
}

/** What stops this one from being called a planet, most specific first. */
function doubts(x, s, check, sureFrom) {
  const out = [];
  const failed = s.classification.rules.checks.filter((k) => k.passed === false);
  if (failed.length) out.push(`It fails ${failed.length === 1 ? "a check" : `${failed.length} checks`}: ${failed.map((k) => esc(k.name.toLowerCase())).join("; ")}.`);
  if (x.radius_earth == null) out.push("Without the star's size, a dim star or a brown dwarf cannot be ruled out.");
  else if (x.radius_earth > 9) out.push("Brown dwarfs and the smallest stars are this wide too. Only the body's mass can tell them apart.");
  if (x.found !== "P") out.push(`Skia finds ${x.found === "P/2" ? "half" : "twice"} the period in NASA's list.`);
  if (x.faint) out.push(`The dip is too faint to judge in single sectors, so Skia is not sure. Only ${check.faint.signals} settled signals this faint were there to test the score on.`);
  else if (s.classification.sure === false) out.push(`Skia itself is not sure. It names a cause only from ${(100 * sureFrom).toFixed(0)}% up.`);
  if (x.n_dips < 4) out.push(`Only ${x.n_dips} dips were seen.`);
  out.push("TESS pixels are large, so a neighbouring star could still cause the dips. Sharper images would show it.");
  return out;
}

async function summary(name) {
  const mine = ticket, signalName = decodeURIComponent(name);
  showWorking(`Preparing ${signalName}`);
  try {
    const { check, rows } = await api("/api/candidates");
    if (mine !== ticket) return;
    const x = rows.find((row) => row.signal === signalName);
    if (!x) throw new Error(`${signalName} is not on the list of candidates.`);
    const r = await follow(post("/api/analyze", { tic: x.tic, sector: x.n_sectors > 1 ? null : +x.sectors, pixels: false }), mine);
    if (!r) return;
    const s = r.signals.filter((y) => y.classification).find((y) => Math.abs(y.ephemeris.period_d / x.period_d - 1) < 0.01);
    if (!s) throw new Error("This run did not find the candidate's dips again. Open the full analysis instead.");
    drawSummary(x, r, s, check, rows.filter((row) => row.faint === x.faint).length);
  } catch (err) { if (mine === ticket) showError(err); }
}

function drawSummary(x, r, s, check, total) {
  clearCharts();
  const pct = (v) => (100 * v).toFixed(0) + "%", star = r.star, fit = s.fit, f = s.folded;
  const band = Object.entries(check.planet_share_by_score).find(([k]) => { const [a, b] = k.split(" to ").map(Number); return x.score >= a && (x.score < b || b === 1); })?.[1];
  const starFacts = [star.radius && `${fmt(star.radius, 2)} times the Sun's width`, star.teff && `${fmt(star.teff, 4)} K`, star.tmag && `magnitude ${fixed(star.tmag, 1)}`].filter(Boolean);
  const facts = [
    ["Goes round every", `${fixed(x.period_d, 4)} days`],
    ["Width, if a planet", x.radius_earth == null ? "unknown" : `${fmt(x.radius_earth, 2)} Earths`],
    ["Light lost", `${fixed(100 * x.depth, 3)}%`],
    ["Length of a dip", `${fixed(fit ? fit.duration_h.value : x.dur_d * 24, 1)} hours`],
    ["Dips seen", `${x.n_dips}, in ${x.n_sectors} sector${x.n_sectors > 1 ? "s" : ""}`],
    ["The star", starFacts.join(", ") || "little is known"],
  ];
  main.innerHTML = `<article class="sheet">
    <p class="row noprint"><a href="#/candidates">All candidates</a><a href="#/star/${x.tic}/${x.n_sectors > 1 ? "all" : x.sectors}">Full analysis</a><button type="button" class="button" id="print">Print or save as PDF</button></p>
    <header><p class="soft">Unconfirmed candidate, place ${x.rank} of ${total}${x.faint ? " among faint dips" : ""}. TIC ${x.tic}</p><h1>${esc(x.signal)}</h1>
      <p>Something dims this star every ${fixed(x.period_d, 2)} days. ${sizeInWords(x.radius_earth)}, if it is a planet. ${s.classification.sure === false ? `Skia is not sure what causes the dips. It gives a transit ${pct(x.score)}` : `Skia gives a transit ${pct(x.score)}`}.${s.classification.sure !== false && !x.faint && band?.share != null ? ` Of the settled signals with a score in this range, ${pct(band.share)} were real planets (${band.count} signals), but open candidates tend to be harder cases.` : ""}</p></header>
    <div class="sheet-grid">
      <section class="panel"><h2>Every dip, stacked</h2><div class="chart" id="fold"></div>
        <div class="legend"><span><i style="background:${css("--other")}"></i>Measurements</span><span><i style="background:${css("--ink")}"></i>Average</span>${fit ? `<span><i style="background:${css("--transit")}"></i>Planet model</span>` : ""}</div></section>
      <section><h2>Estimates</h2><table><tbody>${facts.map(([k, v]) => `<tr><th>${k}</th><td class="num">${v}</td></tr>`).join("")}</tbody></table></section>
      <section class="wide panel"><h2>The whole light curve</h2><div class="chart" id="flat"></div><p class="note">Ticks at the bottom mark the dips.${r.star.sectors ? " Long breaks between sectors are cut short." : ""}</p></section>
      <section><h2>Checks</h2>${checkList(s.classification.rules.checks)}</section>
      <section><h2>What counted</h2>${s.why?.evidence ? pushBars(s.why) + `<p class="note">For (right) and against (left) the answer "${s.why.class}".</p>` : `<p class="note">No reasons are available without a trained model.</p>`}</section>
      <section class="wide"><h2>Why this is not a discovery</h2><ul class="doubts">${doubts(x, s, check, r.model?.sure_from).map((d) => `<li>${d}</li>`).join("")}</ul>
        ${x.comment ? `<p class="note">Note on ExoFOP: ${esc(x.comment)}</p>` : ""}</section>
    </div></article>`;
  const m = merge({ x: f.hours, y: dimming(f.flux) }, { x: f.bin_hours, y: dimming(f.local) }, ...(fit ? [{ x: fit.model.hours, y: dimming(fit.model.flux) }] : []));
  // Scale to the dip, not to the scatter, or a small planet's dip would look flat.
  const low = Math.min(...f.local), high = Math.max(...f.local), room = 1.2 * (high - low);
  chart(main.querySelector("#fold"), { x: m.x, xLabel: "Hours from the middle of the dip", yLabel: "Change (%)", height: 230, yRange: [100 * (low - room - 1), 100 * (high + room - 1)],
    series: [{ data: m.ys[0], colour: css("--other"), points: 2 }, { data: m.ys[1], colour: css("--ink"), width: 2 }, ...(fit ? [{ data: m.ys[2], colour: css("--transit"), width: 2.5 }] : [])] });
  // Years without data would squeeze the sectors into slivers, so long breaks are cut short.
  let cut = 0;
  const days = r.light_curve.time.map((t, i, all) => { if (i && t - all[i - 1] > 3) cut += t - all[i - 1] - 3; return t - all[0] - cut; });
  const dips = [];
  r.light_curve.time.forEach((t, i) => {
    const n = Math.round((t - s.ephemeris.t0_btjd) / x.period_d), middle = s.ephemeris.t0_btjd + n * x.period_d;
    if (Math.abs(t - middle) < x.dur_d / 2 && dips.at(-1)?.n !== n) dips.push({ n, day: days[i] + middle - t });
  });
  const lc = withGaps({ ...r.light_curve, time: days });
  chart(main.querySelector("#flat"), { x: lc.time, xLabel: "Days of watching", yLabel: "Change (%)", height: 170, marks: dips.map((d) => d.day),
    series: [{ data: dimming(lc.flat), colour: css("--ink"), points: 2 }] });
  main.querySelector("#print").addEventListener("click", () => print());
  scrollTo(0, 0); main.focus({ preventScroll: true });
}

/* ---------- Start ---------- */

let HERO = [], SANDBOX = {};
function route() {
  ticket++; clearCharts();
  const path = location.hash.replace(/^#\/?/, "").split("/");
  document.querySelectorAll("nav a").forEach((a) => {
    const here = a.getAttribute("href").replace(/^#\/?/, "") === (path[0] === "star" ? "" : path[0]);
    here ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  });
  if (path[0] === "star" && /^\d+$/.test(path[1]) && /^(\d+|all)$/.test(path[2])) star(path[1], path[2]);
  else if (path[0] === "sandbox") sandbox();
  else if (path[0] === "candidates" && path[1]) summary(path[1]);
  else if (path[0] === "candidates") candidates();
  else if (path[0] === "results") results();
  else home();
  scrollTo(0, 0);
}
({ hero: HERO, sandbox: SANDBOX } = await (await fetch("examples.json")).json());
await document.fonts.ready;
addEventListener("hashchange", route);
route();
