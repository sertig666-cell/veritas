/* Veritas engine: нейромережі (ONNX у браузері) + криміналістика + метадані. Без сервера. */
(() => {
const V = (window.Veritas = window.Veritas || {});
let LOW = 0.3, HIGH = 0.7;
let CFG = null, sessions = null, loading = null;

/* ------------------------------------------------------------ models */
async function fetchBytes(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Не вдалося завантажити ${url}`);
  const total = +r.headers.get("content-length") || 0;
  if (!r.body || !onProgress) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(); const parts = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; onProgress(got, total); }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

V.load = (onProgress) => loading || (loading = (async () => {
  CFG = await (await fetch("models/config.json")).json();
  if (CFG.band) [LOW, HIGH] = CFG.band;
  const base = new URL("lib/", location.href).href;
  ort.env.wasm.wasmPaths = { wasm: base + "ort-wasm-simd-threaded.wasm", mjs: base + "ort-wasm-simd-threaded.mjs" };
  try { ort.env.wasm.proxy = true; } catch {}  // інференс у Web Worker, щоб інтерфейс не підвисав
  ort.env.wasm.numThreads = (self.crossOriginIsolated && navigator.hardwareConcurrency > 1) ? Math.min(4, navigator.hardwareConcurrency) : 1;
  const totalBytes = CFG.models.reduce((s, m) => s + m.bytes, 0); let doneBytes = 0;
  sessions = [];
  for (const m of CFG.models) {
    const chunks = [];
    for (const f of m.files) {
      const before = doneBytes;
      chunks.push(await fetchBytes("models/" + f, (g) => onProgress && onProgress(Math.min(1, (before + g) / totalBytes), m.title)));
      doneBytes += chunks[chunks.length - 1].length;
    }
    const buf = chunks.length === 1 ? chunks[0] : (() => { const n = chunks.reduce((s, c) => s + c.length, 0); const b = new Uint8Array(n); let o = 0; for (const c of chunks) { b.set(c, o); o += c.length; } return b; })();
    onProgress && onProgress(doneBytes / totalBytes, m.title, true);
    const s = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    sessions.push({ cfg: m, s });
  }
  return CFG;
})());
V.config = () => CFG;

function preprocess(src, m) {
  // src: canvas/img/bitmap. resize short edge -> center crop (або squash), нормалізація
  const S = m.size, w = src.width || src.videoWidth, h = src.height || src.videoHeight;
  const c = document.createElement("canvas"); c.width = S; c.height = S;
  const g = c.getContext("2d", { willReadFrequently: true }); g.imageSmoothingQuality = "high";
  if (m.resize === "squash") g.drawImage(src, 0, 0, S, S);
  else {
    const short = m.short || S, k = short / Math.min(w, h), rw = w * k, rh = h * k;
    g.drawImage(src, (S - rw) / 2, (S - rh) / 2, rw, rh);
  }
  const d = g.getImageData(0, 0, S, S).data, n = S * S, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) x[ch * n + i] = (d[i * 4 + ch] / 255 - m.mean[ch]) / m.std[ch];
  return new ort.Tensor("float32", x, [1, 3, S, S]);
}
const sigmoid = (z) => 1 / (1 + Math.exp(-z));

async function runModel(entry, src) {
  const m = entry.cfg, feeds = { [entry.s.inputNames[0]]: preprocess(src, m) };
  const out = (await entry.s.run(feeds))[entry.s.outputNames[0]].data;
  if (m.output === "logit") return sigmoid(out[0] + (m.bias || 0));
  const mx = Math.max(...out), e = Array.from(out, (v) => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
  return e[m.fake_index] / s;
}

const logit = (p) => { p = Math.min(Math.max(p, 1e-6), 1 - 1e-6); return Math.log(p / (1 - p)); };

// Логістичне злиття моделей: коефіцієнти підібрані на окремій калібрувальній вибірці
V.score = async (src) => {
  const row = {}; let z = CFG.intercept || 0;
  for (const e of sessions) { const p = await runModel(e, src); row[e.cfg.id] = p; z += e.cfg.coef * logit(p); }
  row.ensemble = sigmoid(z);
  return row;
};

/* ------------------------------------------------------------ helpers */
const F = (level, title, detail, source) => ({ level, title, detail, source });
const INFERNO = [[0,0,4],[40,11,84],[101,21,110],[159,42,99],[212,72,66],[245,125,21],[250,193,39],[252,255,164]];
function inferno(t) {
  if (!(t >= 0)) t = 0;
  t = Math.max(0, Math.min(1, t)) * (INFERNO.length - 1); const i = Math.min(INFERNO.length - 2, Math.floor(t)), f = t - i;
  const a = INFERNO[i], b = INFERNO[i + 1]; return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
function canvasOf(src, maxSide = 1024) {
  const w = src.width || src.videoWidth, h = src.height || src.videoHeight, k = Math.min(1, maxSide / Math.max(w, h));
  const c = document.createElement("canvas"); c.width = Math.round(w * k); c.height = Math.round(h * k);
  c.getContext("2d", { willReadFrequently: true }).drawImage(src, 0, 0, c.width, c.height); return c;
}
function mapToURL(vals, w, h, norm) {
  const c = document.createElement("canvas"); c.width = w; c.height = h; const g = c.getContext("2d"); const im = g.createImageData(w, h);
  for (let i = 0; i < w * h; i++) { const [r, gg, b] = inferno(vals[i] / norm); im.data[i * 4] = r; im.data[i * 4 + 1] = gg; im.data[i * 4 + 2] = b; im.data[i * 4 + 3] = 255; }
  g.putImageData(im, 0, 0); return c.toDataURL("image/jpeg", 0.85);
}
function percentile(arr, p) { const a = Float32Array.from(arr).sort(); return a[Math.min(a.length - 1, Math.floor(p / 100 * a.length))] || 0; }
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : 0; };
function gray(c) {
  const d = c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, c.width, c.height).data, g = new Float32Array(c.width * c.height);
  for (let i = 0; i < g.length; i++) g[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  return g;
}

/* ------------------------------------------------------------ ELA */
async function ela(c) {
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.9));
  const bmp = await createImageBitmap(blob);
  const c2 = document.createElement("canvas"); c2.width = c.width; c2.height = c.height;
  const g2 = c2.getContext("2d", { willReadFrequently: true }); g2.drawImage(bmp, 0, 0);
  const a = c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, c.width, c.height).data, b = g2.getImageData(0, 0, c.width, c.height).data;
  const w = c.width, h = c.height, diff = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) diff[i] = Math.max(Math.abs(a[i * 4] - b[i * 4]), Math.abs(a[i * 4 + 1] - b[i * 4 + 1]), Math.abs(a[i * 4 + 2] - b[i * 4 + 2]));
  const p = percentile(diff, 99.5) || 1, bs = 32, blocks = [];
  for (let by = 0; by + bs <= h; by += bs) for (let bx = 0; bx + bs <= w; bx += bs) {
    let s = 0; for (let y = by; y < by + bs; y++) for (let x = bx; x < bx + bs; x++) s += diff[y * w + x]; blocks.push(s / (bs * bs));
  }
  const ratio = blocks.length ? percentile(blocks, 99) / (median(blocks) + 1e-3) : 0;
  const warn = ratio > 8;
  return { image: mapToURL(diff, w, h, p), ratio,
    finding: F(warn ? "warn" : "ok", "Аналіз рівня похибки (ELA)", warn
      ? `Окремі ділянки стискаються інакше, ніж решта кадру (контраст ${ratio.toFixed(1)}×). Це може вказувати на вставку чи ретуш — подивіться на яскраві плями.`
      : `Рівень похибки стиснення рівномірний по кадру (контраст ${ratio.toFixed(1)}×) — явних вклеєних фрагментів не видно.`, "ELA") };
}

/* ------------------------------------------------------------ noise */
function noise(c) {
  const w = c.width, h = c.height, g = gray(c), res = new Float32Array(w * h), lap = new Float32Array(w * h), win = new Float32Array(9);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    let k = 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) win[k++] = Math.round(g[(y + dy) * w + x + dx]);
    win.sort(); const i = y * w + x; res[i] = g[i] - win[4];
    lap[i] = Math.abs(4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w]);
  }
  const bs = 32, stds = [], tex = [];
  for (let by = 0; by + bs <= h; by += bs) for (let bx = 0; bx + bs <= w; bx += bs) {
    let s = 0, s2 = 0, t = 0; const n = bs * bs;
    for (let y = by; y < by + bs; y++) for (let x = bx; x < bx + bs; x++) { const v = res[y * w + x]; s += v; s2 += v * v; t += lap[y * w + x]; }
    stds.push(Math.sqrt(Math.max(0, s2 / n - (s / n) ** 2))); tex.push(t / n);
  }
  const tm = median(tex), flat = stds.filter((_, i) => tex[i] < tm);
  const level = median(flat), mean = flat.reduce((a, b) => a + b, 0) / (flat.length || 1);
  const cv = Math.sqrt(flat.reduce((a, b) => a + (b - mean) ** 2, 0) / (flat.length || 1)) / (mean + 1e-6);
  const abs = res.map(Math.abs);
  let f;
  if (level < 0.45) f = F("warn", "Майже немає сенсорного шуму", `У рівних ділянках шум дуже низький (σ≈${level.toFixed(2)}). Камери завжди дають зернистість; надто «чисті» площини типові для генерації або сильного шумодаву.`, "Шум");
  else if (cv > 1.2) f = F("warn", "Нерівномірний шум по кадру", `Рівень шуму помітно відрізняється між ділянками (CV=${cv.toFixed(2)}). Можлива склейка фрагментів з різних джерел.`, "Шум");
  else f = F("ok", "Шум рівномірний", `Зернистість присутня і розподілена рівно (σ≈${level.toFixed(2)}, CV=${cv.toFixed(2)}).`, "Шум");
  return { image: mapToURL(abs, w, h, percentile(abs, 99) + 1e-6), level, cv, finding: f };
}

/* ------------------------------------------------------------ FFT */
function fft1(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let len = 2; len <= n; len <<= 1) {
    const a = -2 * Math.PI / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) { let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) { const ur = re[i + k], ui = im[i + k], vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci, vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k] = ur + vr; im[i + k] = ui + vi; re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi; const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t; } }
  }
}
function spectrum(src) {
  const S = 256, c = document.createElement("canvas"); c.width = S; c.height = S;
  const w = src.width, h = src.height, side = Math.min(w, h, 512);
  c.getContext("2d", { willReadFrequently: true }).drawImage(src, (w - side) / 2, (h - side) / 2, side, side, 0, 0, S, S);
  const g = gray(c), re = new Float32Array(S * S), im = new Float32Array(S * S);
  // високі частоти: мінус розмиття 3x3
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    let s = 0, n = 0; for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const yy = y + dy, xx = x + dx; if (yy >= 0 && yy < S && xx >= 0 && xx < S) { s += g[yy * S + xx]; n++; } }
    const hw = (0.5 - 0.5 * Math.cos(2 * Math.PI * x / (S - 1))) * (0.5 - 0.5 * Math.cos(2 * Math.PI * y / (S - 1)));
    re[y * S + x] = (g[y * S + x] - s / n) * hw;
  }
  const rr = new Float32Array(S), ri = new Float32Array(S);
  for (let y = 0; y < S; y++) { rr.set(re.subarray(y * S, y * S + S)); ri.set(im.subarray(y * S, y * S + S)); fft1(rr, ri); re.set(rr, y * S); im.set(ri, y * S); }
  for (let x = 0; x < S; x++) { for (let y = 0; y < S; y++) { rr[y] = re[y * S + x]; ri[y] = im[y * S + x]; } fft1(rr, ri); for (let y = 0; y < S; y++) { re[y * S + x] = rr[y]; im[y * S + x] = ri[y]; } }
  const mag = new Float32Array(S * S); let mn = 1e9, mx = -1e9;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const sy = (y + S / 2) % S, sx = (x + S / 2) % S, v = Math.log1p(Math.hypot(re[sy * S + sx], im[sy * S + sx]));
    mag[y * S + x] = v; mn = Math.min(mn, v); mx = Math.max(mx, v);
  }
  // піки поза осями відносно радіального середнього
  const rad = new Float32Array(S), cnt = new Float32Array(S);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const r = Math.round(Math.hypot(y - S / 2, x - S / 2)); if (r < S) { rad[r] += mag[y * S + x]; cnt[r]++; } }
  const resid = []; const pos = [];
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const r = Math.round(Math.hypot(y - S / 2, x - S / 2)); if (r > S * 0.12 && r < S * 0.5 && Math.abs(x - S / 2) > 2 && Math.abs(y - S / 2) > 2) { resid.push(mag[y * S + x] - rad[r] / cnt[r]); } }
  const m = resid.reduce((a, b) => a + b, 0) / resid.length, sd = Math.sqrt(resid.reduce((a, b) => a + (b - m) ** 2, 0) / resid.length) + 1e-6;
  const peaks = resid.filter((v) => v > 5 * sd).length;
  const norm = mag.map((v) => ((v - mn) / (mx - mn + 1e-6)) ** 1.6);
  return { image: mapToURL(norm, S, S, 1), peaks,
    finding: peaks >= 10 ? F("info", "Частотний аналіз (FFT)", `У спектрі є ${peaks} періодичних піків поза осями. Такий «візерунок» залишає масштабування: і шари апсемплінгу нейромереж, і звичайний ресайз. Сигнал допоміжний.`, "Спектр")
      : F("ok", "Частотний аналіз (FFT)", "Частотний спектр гладкий, без регулярної сітки піків, характерної для апсемплінгу нейромереж.", "Спектр") };
}

/* ------------------------------------------------------------ region map */
async function regionMap(c) {
  if (Math.min(c.width, c.height) < 256) return null;
  const w = c.width, h = c.height, ww = Math.round(w / 2), wh = Math.round(h / 2), main = sessions[0];
  const acc = new Float32Array(w * h), cnt = new Float32Array(w * h); let lo = 1, hi = 0;
  for (const fy of [0, 0.5, 1]) for (const fx of [0, 0.5, 1]) {
    const x0 = Math.round((w - ww) * fx), y0 = Math.round((h - wh) * fy);
    const crop = document.createElement("canvas"); crop.width = ww; crop.height = wh; crop.getContext("2d").drawImage(c, x0, y0, ww, wh, 0, 0, ww, wh);
    const s = await runModel(main, crop); lo = Math.min(lo, s); hi = Math.max(hi, s); await tick();
    for (let y = y0; y < y0 + wh; y++) for (let x = x0; x < x0 + ww; x++) { acc[y * w + x] += s; cnt[y * w + x]++; }
  }
  // накладання на оригінал
  const out = document.createElement("canvas"); out.width = w; out.height = h; const g = out.getContext("2d");
  g.drawImage(c, 0, 0); const im = g.getImageData(0, 0, w, h);
  for (let i = 0; i < w * h; i++) {
    const v = acc[i] / cnt[i], [r, gg, b] = inferno(0.35 + 0.5 * v), a = 0.5 * Math.max(0, Math.min(1, (v - 0.15) / 0.85));
    im.data[i * 4] = im.data[i * 4] * (1 - a) + r * a; im.data[i * 4 + 1] = im.data[i * 4 + 1] * (1 - a) + gg * a; im.data[i * 4 + 2] = im.data[i * 4 + 2] * (1 - a) + b * a;
  }
  g.putImageData(im, 0, 0);
  return { image: out.toDataURL("image/jpeg", 0.85), min: lo, max: hi };
}

/* ------------------------------------------------------------ metadata */
const AI_MARKERS = { "stable diffusion": "Stable Diffusion", "sdxl": "Stable Diffusion XL", "comfyui": "ComfyUI", "automatic1111": "AUTOMATIC1111", "novelai": "NovelAI",
  "midjourney": "Midjourney", "dall-e": "DALL·E", "dall·e": "DALL·E", "openai": "OpenAI", "chatgpt": "ChatGPT", "gpt-4o": "GPT-4o", "gpt-image": "GPT Image", "firefly": "Adobe Firefly",
  "imagen": "Google Imagen", "gemini": "Google Gemini", "synthid": "Google SynthID", "nano banana": "Nano Banana", "flux": "FLUX", "leonardo.ai": "Leonardo.ai", "ideogram": "Ideogram",
  "runway": "Runway", "sora": "OpenAI Sora", "veo": "Google Veo", "kling": "Kling", "pika": "Pika", "invokeai": "InvokeAI", "fooocus": "Fooocus", "seedream": "Seedream", "grok": "xAI Grok",
  "trainedalgorithmicmedia": "IPTC: trainedAlgorithmicMedia", "compositewithtrainedalgorithmicmedia": "IPTC: compositeWithTrainedAlgorithmicMedia",
  "ai generated": "мітка «AI generated»", "ai-generated": "мітка «AI generated»", "made with ai": "мітка «Made with AI»" };
const GEN_KEYS = ["parameters", "prompt", "workflow", "negative_prompt", "sd-metadata", "invokeai_metadata", "dream", "generation_data"];
const EDITORS = ["photoshop", "gimp", "lightroom", "snapseed", "picsart", "facetune", "affinity", "pixelmator", "canva", "faceapp", "remini", "meitu", "photoroom", "capcut"];
const latin1 = (u8) => { let s = ""; for (let i = 0; i < u8.length; i += 8192) s += String.fromCharCode.apply(null, u8.subarray(i, i + 8192)); return s; };
const clean = (v) => { let s = v instanceof Uint8Array ? latin1(v) : Array.isArray(v) ? v.join(", ") : typeof v === "object" && v ? JSON.stringify(v) : String(v ?? ""); s = s.replace(/\0/g, "").trim(); return s.length > 300 ? s.slice(0, 300) + "…" : s; };

function pngText(u8) {
  const out = {}; if (u8[0] !== 0x89 || u8[1] !== 0x50) return out;
  let p = 8; const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  while (p + 8 < u8.length) {
    const len = dv.getUint32(p), type = latin1(u8.subarray(p + 4, p + 8)), data = u8.subarray(p + 8, p + 8 + len);
    if (type === "tEXt" || type === "iTXt") { const z = data.indexOf(0); const key = latin1(data.subarray(0, z)); let val = data.subarray(z + 1);
      if (type === "iTXt") { let q = 2; let n = 0; while (n < 2 && q < val.length) { if (val[q] === 0) n++; q++; } val = val.subarray(q); }
      try { out[key] = new TextDecoder().decode(val); } catch { out[key] = latin1(val); } }
    if (type === "IEND") break; p += 12 + len;
  }
  return out;
}

async function metadata(file, u8, dims) {
  let ex = {};
  try { ex = (await exifr.parse(file, { tiff: true, exif: true, gps: true, xmp: true, iptc: true, ifd1: false, icc: false, mergeOutput: true, translateValues: true, reviveValues: true })) || {}; } catch {}
  const png = pngText(u8);
  const head = latin1(u8.subarray(0, Math.min(u8.length, 4_000_000)));
  const tail = u8.length > 4_000_000 ? latin1(u8.subarray(u8.length - 1_000_000)) : "";
  const hasC2PA = /c2pa/.test(head + tail) || /jumb/.test(head.slice(0, 400000));
  const xmpM = head.match(/<x:xmpmeta[\s\S]*?<\/x:xmpmeta>/);
  const xmp = xmpM ? xmpM[0] : "";
  let blob = Object.values(ex).map(clean).join(" ") + " " + Object.values(png).join(" ") + " " + xmp;
  if (hasC2PA) { const i = head.indexOf("c2pa"); blob += " " + head.slice(Math.max(0, i - 2000), i + 60000); }
  blob = blob.toLowerCase();
  const ai = [...new Set(Object.entries(AI_MARKERS).filter(([k]) => new RegExp("(?<![a-z])" + k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "(?![a-z])").test(blob)).map(([, v]) => v))];
  const gen = Object.keys(png).filter((k) => GEN_KEYS.includes(k.toLowerCase()) && png[k].length > 20);
  const camera = !!(ex.Make || ex.Model);
  const rich = camera && ["ExposureTime", "FNumber", "ISO", "FocalLength", "DateTimeOriginal"].filter((k) => ex[k] != null).length >= 3;
  const software = clean(ex.Software || ex.CreatorTool || "");
  const edited = EDITORS.filter((e) => (software + " " + xmp).toLowerCase().includes(e));
  const strong = gen.length > 0 || ai.length > 0;
  const table = [];
  for (const k of ["Make", "Model", "LensModel", "Software", "DateTimeOriginal", "ExposureTime", "FNumber", "ISO", "FocalLength", "Artist", "ImageDescription", "latitude", "longitude"])
    if (ex[k] != null) table.push([k, k === "ExposureTime" && ex[k] < 1 ? `1/${Math.round(1 / ex[k])} c` : clean(ex[k] instanceof Date ? ex[k].toLocaleString("uk-UA") : ex[k])]);
  for (const [k, v] of Object.entries(png)) table.push(["PNG • " + k, clean(v)]);
  table.push(["Формат / розмір", `${(file.type || "").replace("image/", "").toUpperCase() || "?"} • ${dims[0]}×${dims[1]} • ${(file.size / 1024 / 1024).toFixed(2)} МБ`]);
  if (hasC2PA) table.push(["Content Credentials (C2PA)", "знайдено маніфест"]);
  const fs = [];
  if (gen.length) fs.push(F("alert", "Параметри генерації у файлі", `Знайдено службові поля генератора (${gen.join(", ")}) — так зберігають картинки Stable Diffusion / ComfyUI.`, "Метадані"));
  if (ai.length) fs.push(F("alert", "Підпис ШІ-інструменту в метаданих", "Згадки: " + ai.slice(0, 6).join(", ") + ".", "Метадані"));
  if (hasC2PA && !ai.length) fs.push(F("info", "Є Content Credentials (C2PA)", "Файл містить маніфест походження. Ознак ШІ у ньому не знайдено; повну перевірку підпису можна зробити на contentcredentials.org.", "Метадані"));
  if (rich) fs.push(F("ok", "Повні EXIF-дані камери", `${clean(ex.Make || "")} ${clean(ex.Model || "")}: витримка, діафрагма, ISO. Типово для справжнього фото, але EXIF можна підробити.`, "Метадані"));
  else if (camera) fs.push(F("info", "Вказано модель камери", `${clean(ex.Make || "")} ${clean(ex.Model || "")}, але технічних параметрів зйомки мало.`, "Метадані"));
  else if (!strong) fs.push(F("info", "Метадані відсутні", "EXIF немає. Так буває і у ШІ-картинок, і у фото після месенджерів чи соцмереж, — тому це нейтральний сигнал.", "Метадані"));
  if (edited.length) fs.push(F("warn", "Файл пройшов через редактор", `Software/XMP: ${edited.join(", ")}. Зображення могли змінювати.`, "Метадані"));
  const SZ = [512, 768, 832, 896, 1024, 1152, 1216, 1344, 1536, 1792, 2048];
  if (!camera && SZ.includes(dims[0]) && SZ.includes(dims[1])) fs.push(F("info", `Типовий для генераторів розмір ${dims[0]}×${dims[1]}`, "Сторони кратні 64 — стандарт для дифузійних моделей. Сам по собі це слабкий сигнал.", "Метадані"));
  return { table, findings: fs, strong_ai: strong, rich_camera: rich, ai };
}

/* ------------------------------------------------------------ decision */
function decide(scores, meta, extra = []) {
  const vals = CFG.models.map((m) => scores[m.id]);
  let score = scores.ensemble; const unsure = [];
  if (meta?.strong_ai) score = Math.max(score, 0.97);
  else if (meta?.rich_camera) score *= 0.8;
  if (!meta?.strong_ai) {
    if (vals.length > 1 && Math.max(...vals) - Math.min(...vals) > CFG.disagree) unsure.push(`моделі дали протилежні відповіді (${Math.round(Math.min(...vals) * 100)}% проти ${Math.round(Math.max(...vals) * 100)}%)`);
    if (score >= LOW && score <= HIGH) unsure.push("підсумкова оцінка близька до середини шкали");
    unsure.push(...extra);
  }
  const verdict = unsure.length ? "uncertain" : score > 0.5 ? "fake" : "real";
  let conf = Math.abs(score - 0.5) * 2; if (verdict === "uncertain") conf = Math.min(conf, 0.4);
  return { score, verdict, confidence: conf, unsure };
}
function summary(verdict, score, meta, unsure) {
  if (meta?.strong_ai) return "У файлі знайдено прямий слід ШІ-генератора в метаданих — це найсильніший доказ. Нейромережевий аналіз лише доповнює його.";
  if (verdict === "uncertain") return "Система не може дати надійну відповідь: " + unsure.join("; ") + ". Рекомендуємо знайти першоджерело (зворотний пошук зображень) перед поширенням.";
  if (verdict === "fake") return `Нейромережі оцінюють ймовірність генерації у ${Math.round(score * 100)}%. Подивіться на знахідки нижче та карту підозрілих ділянок, щоб побачити, що саме викликало підозру.`;
  return `Ймовірність генерації низька (${Math.round(score * 100)}%). Явних слідів ШІ чи монтажу не виявлено, але жоден детектор не дає 100% гарантії.`;
}
function modelFindings(scores, suffix = "") {
  return CFG.models.map((m) => { const p = scores[m.id];
    return F(p > 0.85 ? "alert" : p > 0.5 ? "warn" : "ok", `${m.title} (${m.arch}): ${Math.round(p * 100)}% ШІ${suffix}`,
      (p > 0.85 ? "Модель упевнено бачить ознаки синтезу" : p > 0.5 ? "Модель схиляється до «згенеровано»" : p > 0.15 ? "Модель схиляється до «справжнє»" : "Модель упевнено вважає зображення справжнім") + ".", "Нейромережа"); });
}
const ORDER = { alert: 0, warn: 1, info: 2, ok: 3 };
const tick = () => new Promise((r) => setTimeout(r, 0));

/* ------------------------------------------------------------ image */
V.analyzeImage = async (file, step = () => {}) => {
  const t0 = performance.now();
  const u8 = new Uint8Array(await file.arrayBuffer());
  let bmp;
  try { bmp = await createImageBitmap(file, { imageOrientation: "from-image" }); }
  catch { throw new Error("Браузер не зміг відкрити це зображення. Спробуйте JPG, PNG або WEBP."); }
  step(0); const meta = await metadata(file, u8, [bmp.width, bmp.height]); await tick();
  const c = canvasOf(bmp, 1024);
  step(1); const scores = await V.score(c); await tick();
  let d = decide(scores, meta);
  if (Math.min(bmp.width, bmp.height) < 200 && d.verdict !== "uncertain" && d.score > 0.15 && d.score < 0.85 && !meta.strong_ai)
    d = { ...d, verdict: "uncertain", unsure: ["зображення дуже мале, а оцінка не досить однозначна"], confidence: Math.min(d.confidence, 0.4) };
  step(2); const e = await ela(c); await tick(); const n = noise(c); await tick();
  step(3); const s = spectrum(c); await tick();
  const findings = [...meta.findings, ...modelFindings(scores), e.finding, s.finding, n.finding];
  findings.sort((a, b) => ORDER[a.level] - ORDER[b.level]);
  return { kind: "image", filename: file.name, size: [bmp.width, bmp.height], ...d, uncertain_reasons: d.unsure,
    summary: summary(d.verdict, d.score, meta, d.unsure),
    models: CFG.models.map((m) => ({ title: m.title, arch: m.arch, weight: m.weight, score: scores[m.id] })),
    findings, metadata: meta.table,
    visuals: { original: c.toDataURL("image/jpeg", 0.88), ela: e.image, noise: n.image, fft: s.image },
    // карта ділянок рахується окремо, вже після показу вердикту
    regionMap: async () => {
      const rm = await regionMap(c); if (!rm) return null;
      if (rm.max - rm.min > 0.5 && d.verdict !== "fake")
        return { image: rm.image, finding: F("warn", "Локальна підозріла ділянка", "Частина кадру оцінюється моделлю як згенерована значно сильніше за решту — можлива вставка чи ШІ-ретуш фрагмента. Див. вкладку «Карта ШІ».", "Нейромережа") };
      return { image: rm.image };
    },
    elapsed: +((performance.now() - t0) / 1000).toFixed(1) };
};

/* ------------------------------------------------------------ video */
function seek(v, t) { return new Promise((r) => { const on = () => { v.removeEventListener("seeked", on); r(); }; v.addEventListener("seeked", on); v.currentTime = t; }); }
V.analyzeVideo = async (file, step = () => {}) => {
  const t0 = performance.now(), url = URL.createObjectURL(file), v = document.createElement("video");
  v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url;
  await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = () => rej(new Error("Браузер не може відкрити це відео (кодек?). Спробуйте MP4 H.264.")); });
  step(0);
  const u8 = new Uint8Array(await file.slice(0, Math.min(file.size, 4_000_000)).arrayBuffer());
  const tailU8 = file.size > 4_000_000 ? new Uint8Array(await file.slice(file.size - 1_000_000).arrayBuffer()) : new Uint8Array();
  const txt = (latin1(u8) + latin1(tailU8)).toLowerCase();
  const ai = [...new Set(Object.entries(AI_MARKERS).filter(([k]) => new RegExp("(?<![a-z])" + k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "(?![a-z])").test(txt)).map(([, n]) => n))];
  const c2pa = txt.includes("c2pa"), camera = /com\.apple\.quicktime\.(make|model)|com\.android\.(manufacturer|model)/.test(txt), lavf = (txt.match(/lavf[0-9.]+/) || [])[0];
  const dur = v.duration || 0, N = Math.max(1, Math.min(10, Math.floor(dur * 2) || 1));
  const fs = []; const table = [["Тривалість", `${dur.toFixed(1)} c`], ["Відео", `${v.videoWidth}×${v.videoHeight}`], ["Розмір файлу", `${(file.size / 1024 / 1024).toFixed(2)} МБ`]];
  if (lavf) table.push(["encoder", lavf]); if (c2pa) table.push(["Content Credentials (C2PA)", "знайдено маніфест"]);
  if (ai.length) fs.push(F("alert", "Підпис ШІ-генератора у метаданих відео", ai.join(", "), "Метадані"));
  if (camera) fs.push(F("ok", "Відео з пристрою зйомки", "У контейнері є теги виробника/моделі камери чи телефона.", "Метадані"));
  if (lavf && !camera) fs.push(F("info", "Перекодовано через FFmpeg", `Encoder: ${lavf}. Відео пройшло перекодування — оригінальні теги втрачено.`, "Метадані"));
  if (c2pa && !ai.length) fs.push(F("info", "Є Content Credentials (C2PA)", "Файл містить маніфест походження.", "Метадані"));
  step(1);
  const frames = [];
  for (let i = 0; i < N; i++) {
    const t = N === 1 ? Math.min(0.1, dur / 2) : (dur - 0.05) * i / (N - 1);
    await seek(v, Math.max(0, t)); const c = canvasOf(v, 1024); const sc = await V.score(c);
    const th = canvasOf(c, 320); frames.push({ t, score: sc.ensemble, raw: sc, image: th.toDataURL("image/jpeg", 0.75), canvas: c });
    step(1, (i + 1) / N);
  }
  URL.revokeObjectURL(url);
  step(2);
  const agg = { ensemble: median(frames.map((f) => f.score)) }; for (const m of CFG.models) agg[m.id] = median(frames.map((f) => f.raw[m.id]));
  const ens = frames.map((f) => f.score), share = ens.filter((x) => x > 0.5).length / ens.length;
  const extra = share > 0.25 && share < 0.75 && frames.length >= 4 ? [`кадри суперечать один одному (${Math.round(share * 100)}% кадрів виглядають згенерованими)`] : [];
  const d = decide(agg, { strong_ai: ai.length > 0, rich_camera: camera }, extra);
  fs.push(...modelFindings(agg, " (медіана по кадрах)"));
  let jump = 0, k = 0; for (let i = 1; i < ens.length; i++) if (Math.abs(ens[i] - ens[i - 1]) > jump) { jump = Math.abs(ens[i] - ens[i - 1]); k = i - 1; }
  const sd = Math.sqrt(ens.reduce((a, b) => a + (b - agg.ensemble) ** 2, 0) / ens.length);
  fs.push(jump > 0.6 ? F("warn", "Різкий стрибок оцінки між кадрами", `Між ${frames[k].t.toFixed(1)} c і ${frames[k + 1].t.toFixed(1)} c оцінка змінюється на ${Math.round(jump * 100)}%. Можлива склейка або локальна підміна.`, "Час")
    : F(sd < 0.15 ? "ok" : "info", "Стабільність у часі", `Розкид оцінок між кадрами σ=${sd.toFixed(2)}.`, "Час"));
  step(3);
  const mid = frames[frames.length >> 1].canvas, n = noise(mid), s = spectrum(mid); fs.push(n.finding, s.finding);
  fs.sort((a, b) => ORDER[a.level] - ORDER[b.level]);
  return { kind: "video", filename: file.name, size: [v.videoWidth, v.videoHeight], ...d, uncertain_reasons: d.unsure,
    summary: summary(d.verdict, d.score, { strong_ai: ai.length > 0 }, d.unsure),
    models: CFG.models.map((m) => ({ title: m.title, arch: m.arch, weight: m.weight, score: agg[m.id] })),
    findings: fs, metadata: table, frames: frames.map(({ t, score, image }) => ({ t, score, image })),
    visuals: { original: mid.toDataURL("image/jpeg", 0.88), noise: n.image, fft: s.image },
    elapsed: +((performance.now() - t0) / 1000).toFixed(1) };
};
})();
