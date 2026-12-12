/* Veritas — клієнтська частина */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const h = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
const VIDEO_RE = /\.(mp4|mov|webm|mkv|avi|m4v)$/i;

const ICONS = {
  real: '<svg viewBox="0 0 24 24"><path d="M20 6 9 17l-5-5"/></svg>',
  fake: '<svg viewBox="0 0 24 24"><path d="M12 3 2 20h20L12 3zM12 10v4M12 17.5v.01"/></svg>',
  uncertain: '<svg viewBox="0 0 24 24"><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h.01"/><circle cx="12" cy="12" r="10"/></svg>',
  alert: '<svg viewBox="0 0 24 24"><path d="M12 3 2 20h20L12 3zM12 10v4M12 17.5v.01"/></svg>',
  warn: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M12 8v4M12 16h.01"/></svg>',
  info: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>',
  ok: '<svg viewBox="0 0 24 24"><path d="M20 6 9 17l-5-5"/></svg>',
  copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/></svg>',
  dl: '<svg viewBox="0 0 24 24"><path d="M12 4v12m0 0-4-4m4 4 4-4M4 20h16"/></svg>',
  plus: '<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
  play: '<svg viewBox="0 0 24 24" style="width:34px;height:34px;fill:#fff;stroke:none"><path d="M8 5v14l11-7z"/></svg>',
};
const VNAME = { real: "Ймовірно справжнє", fake: "Ймовірно згенеровано ШІ", uncertain: "Не впевнений" };
const VSHORT = { real: "Справжнє", fake: "ШІ", uncertain: "Не впевнений" };
const VCOLOR = { real: "var(--real)", fake: "var(--fake)", uncertain: "var(--unsure)" };

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("show"), 2400);
}

/* ------------------------------------------------------------ routing */
function go(page) {
  $$(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${page}`));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.go === page));
  if (location.hash !== `#${page}`) history.replaceState(null, "", `#${page}`);
  if (page === "bench") loadBench();
  window.scrollTo({ top: 0, behavior: "smooth" });
}
$$("[data-go]").forEach((el) => el.addEventListener("click", () => go(el.dataset.go)));

/* ------------------------------------------------------------ status */
let modelsReady = null;
function loadModels() {
  if (modelsReady) return modelsReady;
  const el = $("#status");
  modelsReady = Veritas.load((p, name, compiling) => {
    $("#statusText").textContent = compiling ? `Ініціалізація: ${name}…` : `Завантаження моделей ${Math.round(p * 100)}%`;
    const bar = $("#loadBar"); if (bar) bar.style.width = pct(p);
  }).then((cfg) => {
    el.classList.add("ready");
    $("#statusText").textContent = "Моделі готові · працює офлайн";
    $("#modelList").innerHTML = cfg.models.map((m) => `<div class="mi"><b>${esc(m.title)} · ${esc(m.arch)}</b>
      вага в ансамблі ${pct(m.weight)} · <a href="https://huggingface.co/${esc(m.repo)}" target="_blank" rel="noopener">${esc(m.repo)}</a></div>`).join("");
    const it = state.items.find((i) => i.id === state.active); if (it && it.status === "running") setSteps(it);
    return cfg;
  }).catch((e) => { $("#statusText").textContent = "Помилка завантаження моделей"; modelsReady = null; toast(e.message); throw e; });
  return modelsReady;
}

/* ------------------------------------------------------------ samples */
async function loadSamples() {
  const list = await (await fetch("demo/samples.json")).json();
  const box = $("#samples");
  box.innerHTML = "";
  list.forEach((s) => {
    const lab = s.label;
    const el = h(`<div class="sample" title="Перевірити">
      <img loading="lazy" src="${esc(s.thumb)}" alt="">${s.video ? `<div class="play">${ICONS.play}</div>` : ""}
      <span class="lab vbadge ${lab === "fake" ? "fake" : "real"}"><i></i>${lab === "fake" ? "Згенероване" : "Справжнє"}</span></div>`);
    el.addEventListener("click", () => analyzeTestFile(s.file, s.label));
    box.append(el);
  });
}
$("#revealLabels").addEventListener("change", (e) => $("#samples").classList.toggle("reveal", e.target.checked));

async function analyzeTestFile(path, truth) {
  const name = path.split("/").pop();
  const blob = await (await fetch(path)).blob();
  const type = blob.type && blob.type !== "application/octet-stream" ? blob.type : /\.mp4$/i.test(name) ? "video/mp4" : "image/jpeg";
  const file = new File([blob], name, { type });
  enqueue([file], { truth });
  go("check");
}

/* ------------------------------------------------------------ queue */
const state = { items: [], active: null, busy: false };
let uid = 0;

function enqueue(files, opts = {}) {
  const ok = [...files].filter((f) => /^image\/|^video\//.test(f.type) || VIDEO_RE.test(f.name) || /\.(heic|avif)$/i.test(f.name));
  if (!ok.length) { toast("Підтримуються лише зображення та відео"); return; }
  ok.forEach((f) => {
    const it = { id: ++uid, file: f, name: f.name, url: URL.createObjectURL(f), video: f.type.startsWith("video/") || VIDEO_RE.test(f.name),
      status: "pending", result: null, truth: opts.truth };
    state.items.unshift(it);
  });
  state.active = state.items[0].id;
  showWorkspace();
  renderHistory(); renderActive();
  processQueue();
}

async function processQueue() {
  if (state.busy) return;
  const it = [...state.items].reverse().find((i) => i.status === "pending");
  if (!it) return;
  state.busy = true;
  it.status = "running";
  renderHistory(); if (state.active === it.id) renderActive();
  try {
    it.stage = -1; if (state.active === it.id) setSteps(it);
    await loadModels();
    const step = (i, frac) => { it.stage = i; it.frac = frac; if (state.active === it.id) setSteps(it); };
    it.result = await (it.video ? Veritas.analyzeVideo(it.file, step) : Veritas.analyzeImage(it.file, step));
    it.status = "done";
  } catch (e) { console.error(e); it.status = "error"; it.error = e.message; }
  if (it.status === "done" && it.result.regionMap) {
    state.busy = false; renderHistory(); if (state.active === it.id) renderActive(); state.busy = true;
    await new Promise((r) => setTimeout(r, 60));
    try {
      const rm = await it.result.regionMap(); delete it.result.regionMap;
      if (rm) { it.result.visuals.heatmap = rm.image; if (rm.finding) { it.result.findings.splice(1, 0, rm.finding); } }
    } catch (e) { console.warn(e); }
    delete it.result.regionMap; it.heatDone = true;
    if (state.active === it.id) addHeatTab(it);
  }
  state.busy = false;
  renderHistory(); if (state.active === it.id && !it.heatDone) renderActive();
  processQueue();
}

function showWorkspace() { $("#hero").classList.add("hidden"); $("#workspace").classList.remove("hidden"); }
$("#backHome").addEventListener("click", () => { $("#workspace").classList.add("hidden"); $("#hero").classList.remove("hidden"); });
$("#addMore").addEventListener("click", () => $("#fileInput").click());

function renderHistory() {
  const box = $("#historyList"); box.innerHTML = "";
  state.items.forEach((it) => {
    const v = it.result?.verdict;
    const sc = it.status === "done" ? `<i style="background:${VCOLOR[v]}"></i>${VSHORT[v]} · ${pct(it.result.score)}`
      : it.status === "error" ? "помилка" : it.status === "running" ? '<span class="spinner"></span> аналіз…' : "у черзі";
    const th = it.video ? (it.result?.frames?.[0]?.image || "") : it.url;
    const el = h(`<div class="hitem ${state.active === it.id ? "active" : ""}">
      ${th ? `<img class="th" src="${th}" alt="">` : '<div class="th"></div>'}
      <div class="meta"><div class="nm">${esc(it.name)}</div><div class="sc">${sc}</div></div></div>`);
    el.addEventListener("click", () => { state.active = it.id; renderHistory(); renderActive(); });
    box.append(el);
  });
}

/* ------------------------------------------------------------ result rendering */
function renderActive() {
  const it = state.items.find((i) => i.id === state.active);
  const box = $("#result");
  if (!it) { box.innerHTML = ""; return; }
  if (it.status === "pending" || it.status === "running") return renderScanning(box, it);
  if (it.status === "error") {
    box.innerHTML = `<div class="card"><h4>Не вдалося перевірити «${esc(it.name)}»</h4><p class="muted">${esc(it.error)}</p></div>`;
    return;
  }
  renderResult(box, it);
}

function renderScanning(box, it) {
  const media = it.video ? `<video src="${it.url}" muted autoplay loop playsinline style="max-width:100%;max-height:560px"></video>` : `<img src="${it.url}" alt="">`;
  const steps = it.video
    ? ["Читання метаданих контейнера", "Нейромережі по кожному кадру", "Аналіз стабільності в часі", "Шум і спектр"]
    : ["Читання метаданих (EXIF, XMP, C2PA)", "Ансамбль нейромереж", "ELA та аналіз шуму", "Частотний спектр", "Карта підозрілих ділянок"];
  box.innerHTML = `<div class="result-grid">
    <div class="card viewer"><div class="stage scan">${media}</div></div>
    <div class="card"><h4>${it.status === "pending" ? "У черзі…" : "Аналізуємо «" + esc(it.name) + "»"}</h4>
      <ul class="steps">${steps.map((s) => `<li><span class="st"></span>${s}</li>`).join("")}</ul>
      <div class="progress" id="mdlProg" style="margin-top:18px"><div class="bar"><i id="loadBar"></i></div></div>
      <p class="muted" style="font-size:13px;margin:10px 0 0" id="scanNote">Аналіз іде прямо у вашому браузері — файл нікуди не відправляється.</p></div></div>`;
  setSteps(it);
}
function setSteps(it) {
  const lis = $$("#result .steps li"); if (!lis.length) return;
  const st = it.stage ?? -1;
  lis.forEach((li, k) => { li.className = k < st ? "done" : k === st ? "run" : ""; });
  const loaded = $("#status").classList.contains("ready");
  $("#mdlProg")?.classList.toggle("hidden", loaded);
  const note = $("#scanNote"); if (!note) return;
  if (!loaded) note.textContent = "Перший запуск: завантажуємо нейромережі. Далі все працює швидко і навіть без інтернету.";
  else if (it.video && st === 1 && it.frac) note.textContent = `Кадри: ${Math.round(it.frac * 100)}%`;
  else note.textContent = "Аналіз іде прямо у вашому браузері — файл нікуди не відправляється.";
}

function gauge(score, verdict) {
  const R = 60, C = 2 * Math.PI * R, arc = C * 0.75;
  const z = (a, b, col) => `<circle class="zone" cx="75" cy="75" r="${R}" stroke="${col}" stroke-dasharray="${arc * (b - a)} ${C}" stroke-dashoffset="${-arc * a}"/>`;
  return `<div class="gauge"><svg class="chart" viewBox="0 0 150 150">
      <circle class="track" cx="75" cy="75" r="${R}" stroke-dasharray="${arc} ${C}"/>
      ${z(0, .3, "var(--real)")}${z(.3, .7, "var(--unsure)")}${z(.7, 1, "var(--fake)")}
      <circle class="val" cx="75" cy="75" r="${R}" stroke-dasharray="${arc} ${C}" stroke-dashoffset="${arc}" data-off="${arc * (1 - score)}"/>
    </svg><div class="num"><div><b>${Math.round(score * 100)}%</b><small>ймовірність ШІ</small></div></div></div>`;
}

function renderResult(box, it) {
  const r = it.result; const v = r.verdict;
  const truth = it.truth ? `<span class="vbadge ${it.truth}" style="margin-left:auto"><i></i>Еталон: ${it.truth === "fake" ? "згенероване" : "справжнє"}</span>` : "";
  const views = [];
  if (it.video) views.push(["video", "Відео"]);
  views.push(["original", it.video ? "Кадр" : "Оригінал"]);
  if (r.visuals.heatmap || r.regionMap) views.push(["heatmap", "Карта ШІ"]);
  if (r.visuals.ela) views.push(["ela", "ELA"]);
  if (r.visuals.noise) views.push(["noise", "Шум"]);
  if (r.visuals.fft) views.push(["fft", "Спектр FFT"]);

  box.innerHTML = `<div class="result-grid">
    <div>
      <div class="card viewer">
        <div class="viewer-tabs">${views.map(([k, n], i) => `<button class="vtab ${i === 0 ? "active" : ""}" data-v="${k}">${n}</button>`).join("")}</div>
        <div class="stage" id="stage"></div>
        ${r.frames ? `<div class="frames">${r.frames.map((f, i) => `<div class="frame" data-i="${i}"><img src="${f.image}" alt=""><span style="color:${f.score > .7 ? "#ffc2b3" : f.score < .3 ? "#b9dcff" : "#ffe1a3"}">${f.t.toFixed(1)}с · ${pct(f.score)}</span></div>`).join("")}</div>
           <div class="timeline">${timeline(r.frames)}</div>` : ""}
        <div class="viewer-note" id="vnote"></div>
      </div>
      <div class="card"><details class="meta" ${r.metadata.length < 8 ? "open" : ""}><summary>Метадані файлу</summary>
        <table class="kv">${r.metadata.map(([k, val]) => `<tr><td>${esc(k)}</td><td>${esc(val)}</td></tr>`).join("")}</table></details></div>
    </div>
    <div>
      <div class="card verdict ${v}">
        <div class="v-top">${gauge(r.score, v)}
          <div style="min-width:0">
            <div class="v-label" style="display:flex;gap:8px;align-items:center">Вердикт ${truth}</div>
            <div class="v-title"><span class="ico">${ICONS[v]}</span>${VNAME[v]}</div>
            <div class="conf">Впевненість: <b>${pct(r.confidence)}</b><div class="meter"><i style="width:0" data-w="${pct(r.confidence)}"></i></div></div>
          </div></div>
        <p class="v-summary">${esc(r.summary)}</p>
        ${r.uncertain_reasons.length ? `<div class="unsure-box"><b>Чому система не впевнена:</b><br>${r.uncertain_reasons.map(esc).join("<br>")}</div>` : ""}
        <div class="actions">
          <button class="btn" id="copyRep">${ICONS.copy}Копіювати звіт</button>
          <button class="btn" id="newFile">${ICONS.plus}Перевірити інший</button>
        </div>
        <div class="muted" style="font-size:12px;margin-top:12px">${esc(it.name)} · ${r.size.join("×")} · аналіз за ${r.elapsed} с</div>
      </div>
      <div class="card"><h4>Нейромережі</h4>
        ${r.models.map((m) => `<div class="mbar"><div class="row"><span>${esc(m.title)} <span class="sub">${esc(m.arch)} · вага ${pct(m.weight)}</span></span><span>${pct(m.score)}</span></div>
          <div class="track"><div class="band"></div><div class="fill" style="width:0;background:${m.score > .7 ? "var(--fake)" : m.score < .3 ? "var(--real)" : "var(--unsure)"}" data-w="${pct(m.score)}"></div></div></div>`).join("")}
        <div class="muted" style="font-size:12px;margin-top:10px">Пунктир — зона невизначеності 30–70%.</div>
      </div>
      <div class="card"><h4>${v === "real" ? "Що перевірила система" : "Що викликало підозру"}</h4>
        <div class="f-filter">${["Усі", "Метадані", "Нейромережа", "Криміналістика"].map((c, i) => `<button class="chip ${i ? "" : "active"}" data-c="${c}">${c}</button>`).join("")}</div>
        <div class="findings" id="findings"></div>
      </div>
    </div></div>`;

  // анімації
  requestAnimationFrame(() => setTimeout(() => {
    $$("[data-off]", box).forEach((c) => (c.style.strokeDashoffset = c.dataset.off));
    $$("[data-w]", box).forEach((e) => (e.style.width = e.dataset.w));
  }, 30));

  const renderFindings = (cat) => {
    const map = { "Метадані": ["Метадані"], "Нейромережа": ["Нейромережа", "Час"], "Криміналістика": ["ELA", "Спектр", "Шум"] };
    const fs = r.findings.filter((f) => cat === "Усі" || map[cat].includes(f.source));
    $("#findings").innerHTML = fs.map((f) => `<div class="f ${f.level}"><div class="fi">${ICONS[f.level]}</div>
      <div><div class="ft">${esc(f.title)} <span class="src">${esc(f.source)}</span></div><div class="fd">${esc(f.detail)}</div></div></div>`).join("")
      || '<div class="muted">Немає знахідок у цій категорії.</div>';
  };
  renderFindings("Усі");
  $$(".chip", box).forEach((c) => c.addEventListener("click", () => {
    $$(".chip", box).forEach((x) => x.classList.toggle("active", x === c)); renderFindings(c.dataset.c);
  }));

  const NOTES = {
    video: "<b>Відео.</b> Нижче — ключові кадри з оцінкою кожного й графік у часі. Натисніть кадр, щоб роздивитися.",
    original: it.video ? "<b>Кадр із середини ролика.</b>" : "<b>Оригінал.</b> Перемикайте вкладки, щоб побачити, на що дивилася система.",
    heatmap: "<b>Карта ШІ.</b> Модель оцінює окремі фрагменти: яскравіше — сильніші ознаки генерації. Тягніть повзунок, щоб порівняти.",
    ela: "<b>Error Level Analysis.</b> Повторне стиснення JPEG: вклеєні чи перемальовані ділянки часто світяться інакше, ніж решта кадру.",
    noise: "<b>Шум сенсора.</b> Справжні фото мають рівномірне «зерно». Згенеровані — надто гладкі площини або нерівний шум.",
    fft: "<b>Частотний спектр.</b> Регулярна сітка яскравих точок — слід апсемплінгу нейромережі або масштабування.",
  };
  const show = (k) => {
    $$(".vtab", box).forEach((t) => t.classList.toggle("active", t.dataset.v === k));
    const st = $("#stage");
    if (k === "video") st.innerHTML = `<video src="${it.url}" controls autoplay muted loop playsinline style="max-width:100%;max-height:600px"></video>`;
    else if (k === "heatmap" && !r.visuals.heatmap) st.innerHTML = `<div style="padding:60px;text-align:center" class="muted"><span class="spinner"></span><br><br>Будуємо карту: модель перевіряє 9 фрагментів кадру…</div>`;
    else if (["heatmap", "ela", "noise"].includes(k)) { st.innerHTML = ""; st.append(compare(r.visuals.original, r.visuals[k], k === "heatmap" ? "Карта ШІ" : k.toUpperCase())); }
    else st.innerHTML = `<img src="${r.visuals[k]}" alt="">`;
    $("#vnote").innerHTML = `<span>${NOTES[k]}</span>${["heatmap", "ela", "noise", "fft"].includes(k) ? '<span class="scale">слабко<i></i>сильно</span>' : ""}`;
  };
  $$(".vtab", box).forEach((t) => t.addEventListener("click", () => show(t.dataset.v)));
  show(views[0][0]);
  $$(".frame", box).forEach((f) => f.addEventListener("click", () => {
    $$(".frame", box).forEach((x) => x.classList.toggle("sel", x === f));
    $$(".vtab", box).forEach((t) => t.classList.remove("active"));
    const fr = r.frames[+f.dataset.i];
    $("#stage").innerHTML = `<img src="${fr.image}" alt="" style="min-height:360px;object-fit:contain">`;
    $("#vnote").innerHTML = `<span><b>Кадр ${fr.t.toFixed(1)} с.</b> Оцінка ансамблю: ${pct(fr.score)} ШІ.</span>`;
  }));

  $("#copyRep").addEventListener("click", () => {
    const lines = [`Veritas — звіт перевірки`, `Файл: ${it.name}`, `Вердикт: ${VNAME[v]} (ймовірність ШІ ${pct(r.score)}, впевненість ${pct(r.confidence)})`,
      r.summary, "", "Ключові знахідки:", ...r.findings.filter((f) => f.level !== "ok").slice(0, 6).map((f) => `• ${f.title} — ${f.detail}`)];
    navigator.clipboard?.writeText(lines.join("\n")).then(() => toast("Звіт скопійовано"), () => toast("Не вдалося скопіювати"));
  });
  $("#newFile").addEventListener("click", () => $("#fileInput").click());
}

function addHeatTab(it) {
  const tab = $('.vtab[data-v="heatmap"]');
  if (!it.result.visuals.heatmap) { tab?.remove(); return; }
  if (tab?.classList.contains("active")) tab.click();
  const fl = $("#findings"); if (fl && it.result.findings.some((f) => f.title === "Локальна підозріла ділянка")) $('.chip.active')?.click();
}
function compare(a, b, label) {
  const el = h(`<div class="cmp"><img src="${a}" alt=""><div class="top"><img src="${b}" alt=""></div>
    <div class="handle"></div><span class="tagl">${esc(label)}</span><span class="tagr">Оригінал</span></div>`);
  const top = $(".top", el), hd = $(".handle", el), ti = $(".top img", el);
  const set = (p) => { p = Math.max(0, Math.min(1, p)); top.style.clipPath = `inset(0 ${100 - p * 100}% 0 0)`; hd.style.left = `calc(${p * 100}% - 1px)`; };
  ti.style.width = "100%";
  set(0.6);
  let drag = false;
  const mv = (e) => { if (!drag) return; const r = el.getBoundingClientRect(); set(((e.touches ? e.touches[0].clientX : e.clientX) - r.left) / r.width); };
  el.addEventListener("pointerdown", (e) => { drag = true; mv(e); });
  window.addEventListener("pointermove", mv);
  window.addEventListener("pointerup", () => (drag = false));
  return el;
}

function timeline(frames) {
  const W = 600, H = 90, P = 6;
  const tMax = Math.max(...frames.map((f) => f.t), 0.001);
  const x = (t) => P + (t / tMax) * (W - 2 * P), y = (s) => H - 14 - s * (H - 24);
  const pts = frames.map((f) => `${x(f.t)},${y(f.score)}`).join(" ");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
    <rect x="0" y="${y(.7)}" width="${W}" height="${y(.3) - y(.7)}" fill="rgba(242,181,58,.07)"/>
    <line x1="0" x2="${W}" y1="${y(.5)}" y2="${y(.5)}" stroke="rgba(255,255,255,.12)" stroke-dasharray="3 4" stroke-width="1"/>
    <polyline points="${pts}" stroke="#8b7bff" stroke-width="2" fill="none" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
    ${frames.map((f) => `<circle cx="${x(f.t)}" cy="${y(f.score)}" r="4" fill="${f.score > .7 ? "#f06a4a" : f.score < .3 ? "#3d9bf5" : "#f2b53a"}" stroke="#11131c" stroke-width="2"><title>${f.t.toFixed(1)} с — ${pct(f.score)} ШІ</title></circle>`).join("")}
    <text x="2" y="${H - 2}" fill="#6f7590" font-size="10">0 с</text><text x="${W - 2}" y="${H - 2}" fill="#6f7590" font-size="10" text-anchor="end">${tMax.toFixed(1)} с</text>
  </svg>`;
}

/* ------------------------------------------------------------ input */
const input = $("#fileInput");
input.addEventListener("change", () => { enqueue(input.files); input.value = ""; });
const drop = $("#drop");
let dragDepth = 0;
window.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; document.body.classList.add("dragging"); drop.classList.add("over"); });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dragging"); drop.classList.remove("over"); } });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove("dragging"); drop.classList.remove("over");
  if (e.dataTransfer.files.length) { enqueue(e.dataTransfer.files); go("check"); }
});
window.addEventListener("paste", (e) => {
  const files = [...(e.clipboardData?.files || [])];
  if (files.length) { enqueue(files.map((f, i) => new File([f], f.name && f.name !== "image.png" ? f.name : `clipboard-${Date.now()}-${i}.png`, { type: f.type }))); go("check"); }
});

/* ------------------------------------------------------------ benchmark */
let benchFilter = "all", benchData = null, benchSet = 0;
async function loadBench() {
  if (!benchData) benchData = await (await fetch("data/bench.json")).json();
  $("#benchSets").innerHTML = benchData.sets.map((b, i) => `<button class="chip ${i === benchSet ? "active" : ""}" data-set="${i}">${esc(b.name)}</button>`).join("");
  $$("[data-set]").forEach((c) => c.addEventListener("click", () => { benchSet = +c.dataset.set; loadBench(); }));
  const b = benchData.sets[benchSet];
  $("#benchDesc").textContent = b.desc;
  renderBench(b);
}
function renderBench(res) {
  const m = res.metrics, cm = m.confusion;
  const cell = (n, tot, good) => {
    const a = tot ? n / tot : 0;
    const col = good === 1 ? `rgba(61,155,245,${.12 + a * .5})` : good === 0 ? `rgba(242,181,58,${.08 + a * .5})` : `rgba(240,106,74,${.08 + a * .6})`;
    return `<td style="background:${col}">${n}<small>${pct(a)}</small></td>`;
  };
  $("#bench").innerHTML = `
  <div class="kpis">
    <div class="kpi hero"><div class="k">Точність на впевнених вердиктах</div><div class="v">${pct(m.accuracy_decided, 1)}</div><div class="s">${m.decided} з ${m.n} файлів</div></div>
    <div class="kpi"><div class="k">Покриття</div><div class="v">${pct(m.coverage)}</div><div class="s">${m.uncertain} позначено «не впевнений»</div></div>
    <div class="kpi"><div class="k">Точність без відмов</div><div class="v">${pct(m.accuracy_forced, 1)}</div><div class="s">якщо відповідати на все</div></div>
    <div class="kpi"><div class="k">ROC AUC</div><div class="v">${m.auc.toFixed(3)}</div><div class="s">якість ранжування оцінок</div></div>
    <div class="kpi"><div class="k">Precision / Recall (ШІ)</div><div class="v">${pct(m.precision)} <span style="color:var(--text-3)">/</span> ${pct(m.recall)}</div><div class="s">F1 = ${m.f1.toFixed(3)}</div></div>
  </div>
  <div class="bench-grid">
    <div class="card"><h4>Матриця помилок</h4>
      <table class="cm"><tr><th></th><th>→ Справжнє</th><th>→ Не впевн.</th><th>→ ШІ</th></tr>
        <tr><th class="rowh">Справжні<br>(${m.n_real})</th>${cell(cm.real_real, m.n_real, 1)}${cell(cm.real_uncertain, m.n_real, 0)}${cell(cm.real_fake, m.n_real, -1)}</tr>
        <tr><th class="rowh">ШІ<br>(${m.n_fake})</th>${cell(cm.fake_real, m.n_fake, -1)}${cell(cm.fake_uncertain, m.n_fake, 0)}${cell(cm.fake_fake, m.n_fake, 1)}</tr></table>
      <p class="muted" style="font-size:12.5px;margin:12px 0 0">Рядки — правильна відповідь, стовпці — вердикт системи.</p></div>
    <div class="card hist"><h4>Розподіл оцінок</h4>
      <div class="legend"><span><i style="background:var(--real)"></i>Справжні</span><span><i style="background:var(--fake)"></i>Згенеровані</span><span><i style="background:rgba(242,181,58,.25)"></i>Зона «не впевнений»</span></div>
      ${histogram(m.hist, m.band)}</div>
    <div class="card"><h4>Окремі моделі vs ансамбль</h4>
      ${m.per_model.map((p) => `<div class="pm"><div class="row"><span>${esc(p.title)} <span class="muted" style="font-size:12px">${esc(p.arch)}</span></span><b>${pct(p.accuracy, 1)}</b></div><div class="track"><i style="width:${pct(p.accuracy)}"></i></div><div class="muted" style="font-size:12px;margin-top:3px">AUC ${p.auc.toFixed(3)}</div></div>`).join("")}
      <div class="pm"><div class="row"><span><b>Ансамбль + невизначеність</b></span><b>${pct(m.accuracy_decided, 1)}</b></div><div class="track"><i style="width:${pct(m.accuracy_decided)}"></i></div><div class="muted" style="font-size:12px;margin-top:3px">на ${pct(m.coverage)} файлів, де система впевнена</div></div>
      <p class="muted" style="font-size:12px;margin:8px 0 0">Тест від ${esc(res.created)}</p></div>
  </div>
  <div class="card">
    <div class="files-head"><h4 style="margin:0">Усі файли тесту</h4>
      <div class="f-filter" style="margin:0">${[["all", "Усі"], ["wrong", "Помилки"], ["unsure", "Не впевнений"], ["right", "Правильні"]].map(([k, n]) => `<button class="chip ${benchFilter === k ? "active" : ""}" data-f="${k}">${n}</button>`).join("")}</div></div>
    <div class="files" id="files"></div>
    <p class="muted" style="font-size:12.5px;margin:12px 0 0">Червона рамка — помилка, жовта — «не впевнений». Наведіть на файл, щоб побачити деталі.</p>
  </div>`;
  const renderFiles = () => {
    const rows = res.rows.map((r) => ({ ...r, cls: r.verdict === "uncertain" ? "unsure" : r.verdict === r.label ? "right" : "wrong" }))
      .filter((r) => benchFilter === "all" || r.cls === benchFilter)
      .sort((a, b) => ({ wrong: 0, unsure: 1, right: 2 }[a.cls] - { wrong: 0, unsure: 1, right: 2 }[b.cls]));
    const sp = res.sprite;
    $("#files").innerHTML = rows.map((r) => {
      const lab = r.label;
      return `<div class="file ${r.cls}" title="${esc(r.src || "")} · ${VNAME[r.verdict]} · ${pct(r.score)}">
        <i class="spr" style="background-image:url('${esc(sp.file)}');background-size:${sp.cols * 100}% ${sp.rows * 100}%;background-position:${sp.cols > 1 ? r.sp[0] / (sp.cols - 1) * 100 : 0}% ${sp.rows > 1 ? r.sp[1] / (sp.rows - 1) * 100 : 0}%"></i>${r.kind === "video" ? `<div class="play" style="position:absolute;inset:0;display:grid;place-items:center">${ICONS.play}</div>` : ""}
        <span class="bd" style="color:${lab === "fake" ? "#ffc2b3" : "#b9dcff"}">${lab === "fake" ? "ШІ" : "REAL"}</span><span class="sc2">${pct(r.score)}</span></div>`;
    }).join("") || '<div class="muted">Немає файлів.</div>';
  };
  renderFiles();
  $$("[data-f]").forEach((c) => c.addEventListener("click", () => { benchFilter = c.dataset.f; $$("[data-f]").forEach((x) => x.classList.toggle("active", x === c)); renderFiles(); }));
  bindTips();
}

function histogram(hist, band) {
  const W = 420, H = 190, P = { l: 28, r: 6, t: 8, b: 26 };
  const n = hist.real.length, max = Math.max(...hist.real, ...hist.fake, 1);
  const bw = (W - P.l - P.r) / n, x = (i) => P.l + i * bw, y = (v) => H - P.b - (v / max) * (H - P.t - P.b);
  const bars = (arr, col, off) => arr.map((v, i) => v ? `<rect x="${x(i) + off}" y="${y(v)}" width="${bw / 2 - 2}" height="${H - P.b - y(v)}" rx="2" fill="${col}"
      data-tip="${i * 5}–${(i + 1) * 5}% · ${col.includes("f06a4a") ? "згенеровані" : "справжні"}: ${v}"/>` : "").join("");
  const ticks = [0, .25, .5, .75, 1].map((t) => `<text x="${P.l + t * (W - P.l - P.r)}" y="${H - 8}" fill="#6f7590" font-size="10" text-anchor="middle">${t * 100}%</text>`).join("");
  const yt = [0, Math.round(max / 2), max].map((v) => `<text x="${P.l - 6}" y="${y(v) + 3}" fill="#6f7590" font-size="10" text-anchor="end">${v}</text><line x1="${P.l}" x2="${W - P.r}" y1="${y(v)}" y2="${y(v)}" stroke="rgba(255,255,255,.05)" stroke-width="1"/>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}">
    <rect x="${P.l + band[0] * (W - P.l - P.r)}" y="${P.t}" width="${(band[1] - band[0]) * (W - P.l - P.r)}" height="${H - P.t - P.b}" fill="rgba(242,181,58,.08)"/>
    ${yt}${bars(hist.real, "#3d9bf5", 1)}${bars(hist.fake, "#f06a4a", bw / 2 + 1)}
    <line x1="${P.l}" x2="${W - P.r}" y1="${H - P.b}" y2="${H - P.b}" stroke="rgba(255,255,255,.15)" stroke-width="1"/>${ticks}</svg>
    <div class="muted" style="font-size:12px">Ймовірність ШІ за оцінкою системи → кількість файлів</div>`;
}

function bindTips() {
  let tip = $(".tip"); if (!tip) { tip = h('<div class="tip"></div>'); document.body.append(tip); }
  $$("[data-tip]").forEach((el) => {
    el.addEventListener("mousemove", (e) => { tip.textContent = el.dataset.tip; tip.style.opacity = 1; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY - 34 + "px"; el.style.opacity = .8; });
    el.addEventListener("mouseleave", () => { tip.style.opacity = 0; el.style.opacity = 1; });
  });
}

/* ------------------------------------------------------------ init */
loadModels();
loadSamples();
if ("serviceWorker" in navigator && location.protocol === "https:" && !/claude/.test(location.hostname))
  navigator.serviceWorker.register("sw.js").catch(() => {});
let installEvt = null;
window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); installEvt = e; $("#installBtn")?.classList.remove("hidden"); });
$("#installBtn")?.addEventListener("click", async () => { if (!installEvt) return; installEvt.prompt(); installEvt = null; $("#installBtn").classList.add("hidden"); });
go((location.hash || "#check").slice(1) || "check");
