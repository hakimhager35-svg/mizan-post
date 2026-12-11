/* Content Analysis — the real engine
   Four pieces:
   1) WordPiece tokenizer, identical to the one used at training time.
   2) A small Arabic BERT fine-tuned on 9,694 Arabic tweets (ASTD), exported to ONNX int8.
   3) Sliding windows over the token stream, so long text is scored in model-sized
      chunks and the chunk scores are aggregated by how many tokens each one holds.
   4) Bilingual UI (Arabic / English) that computes the balance from the four probabilities.
   Everything runs in the browser; there is no server. */

// ---------- 1) tokenizer ----------
const TOK = window.__TOKENIZER;
const VOCAB = TOK.model.vocab;

const isControl = (cp) => (cp >= 0 && cp <= 31) || (cp >= 127 && cp <= 159) || cp === 0xfffd;
const isWhitespace = (ch) => /\s/.test(ch);
const isCJK = (cp) =>
  (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) ||
  (cp >= 0x20000 && cp <= 0x2a6df) || (cp >= 0x2a700 && cp <= 0x2b73f) ||
  (cp >= 0x2b740 && cp <= 0x2b81f) || (cp >= 0x2b820 && cp <= 0x2ceaf) ||
  (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x2f800 && cp <= 0x2fa1f);

function cleanText(text) {
  let out = "";
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (isControl(cp)) continue;
    out += isWhitespace(ch) ? " " : ch;
  }
  let spaced = "";
  for (const ch of out) spaced += isCJK(ch.codePointAt(0)) ? " " + ch + " " : ch;
  return spaced;
}

function normalize(text) {
  // same steps as the training tokenizer: clean, lowercase, drop diacritics
  return cleanText(text).toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");
}

function isPunctuation(ch) {
  const cp = ch.codePointAt(0);
  if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126)) return true;
  return /\p{P}/u.test(ch);
}

function preTokenize(text) {
  const out = [];
  for (const word of text.split(" ")) {
    if (!word) continue;
    let buf = "";
    for (const ch of word) {
      if (isPunctuation(ch) || isCJK(ch.codePointAt(0))) {
        if (buf) { out.push(buf); buf = ""; }
        out.push(ch);
      } else buf += ch;
    }
    if (buf) out.push(buf);
  }
  return out;
}

function wordPiece(word) {
  const chars = Array.from(word);
  if (chars.length > 100) return ["[UNK]"];
  const pieces = [];
  let start = 0;
  while (start < chars.length) {
    let end = chars.length;
    let found = null;
    while (start < end) {
      let sub = chars.slice(start, end).join("");
      if (start > 0) sub = "##" + sub;
      if (Object.prototype.hasOwnProperty.call(VOCAB, sub)) { found = sub; break; }
      end--;
    }
    if (found === null) return ["[UNK]"];
    pieces.push(found);
    start = end;
  }
  return pieces;
}

const MAX_LEN = 64;

// The whole text as word pieces, with no truncation. Windows are cut from this
// stream, so the same text always produces the same windows no matter where its
// sentence boundaries fall.
function tokenIds(text) {
  const ids = [];
  for (const word of preTokenize(normalize(text))) {
    for (const p of wordPiece(word)) ids.push(VOCAB[p] ?? VOCAB["[UNK]"]);
  }
  return ids;
}

function encodeIds(contentIds, maxLen = MAX_LEN) {
  const ids = [VOCAB["[CLS]"]].concat(contentIds.slice(0, maxLen - 2), [VOCAB["[SEP]"]]);
  return {
    input_ids: BigInt64Array.from(ids.map((i) => BigInt(i ?? VOCAB["[UNK]"]))),
    attention_mask: BigInt64Array.from(ids.map(() => 1n)),
    length: ids.length,
  };
}

// ---------- 2) model ----------
const LABELS = ["mixed", "objective", "positive", "negative"];
let session = null;

function base64ToBytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

async function loadModel() {
  if (!window.ort) throw new Error("runtime");
  ort.env.wasm.numThreads = 1;
  const bytes = window.__MODEL_B64
    ? base64ToBytes(window.__MODEL_B64)
    : new Uint8Array(await (await fetch("model.onnx")).arrayBuffer());
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

async function scoreIds(contentIds) {
  const { input_ids, attention_mask, length } = encodeIds(contentIds);
  const feeds = {
    input_ids: new ort.Tensor("int64", input_ids, [1, length]),
    attention_mask: new ort.Tensor("int64", attention_mask, [1, length]),
  };
  const out = await session.run(feeds);
  const logits = Array.from(out.logits.data);
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  const probs = {};
  LABELS.forEach((l, i) => { probs[l] = exps[i] / sum; });
  return probs;
}

function scoreText(text) {
  return scoreIds(tokenIds(text));
}

// ---------- 3) long text: sliding windows ----------
const WINDOW_TOKENS = 60; // content tokens per window; the model was trained at 64 including [CLS]/[SEP]
const MAX_WINDOWS = 80;
const MAX_SENTENCES = 40;

// Cut the token stream into overlapping windows the model can actually read.
// Overlap is chosen so a normal article is covered end to end within MAX_WINDOWS;
// only text far longer than that loses coverage, and the loss is reported.
function buildWindows(ids) {
  const n = ids.length;
  if (n === 0) return { windows: [], coverage: 0 };
  if (n <= WINDOW_TOKENS) return { windows: [{ ids, weight: n }], coverage: 1 };
  let stride = Math.ceil((n - WINDOW_TOKENS) / (MAX_WINDOWS - 1));
  stride = Math.max(12, Math.min(stride, WINDOW_TOKENS));
  const covered = new Uint8Array(n);
  const windows = [];
  for (let start = 0; start < n && windows.length < MAX_WINDOWS; start += stride) {
    const end = Math.min(start + WINDOW_TOKENS, n);
    const slice = ids.slice(start, end);
    for (let i = start; i < end; i += 1) covered[i] = 1;
    windows.push({ ids: slice, weight: slice.length });
    if (end >= n) break;
  }
  let hit = 0;
  for (let i = 0; i < n; i += 1) hit += covered[i];
  return { windows, coverage: hit / n };
}

function splitSentences(text) {
  // split on sentence enders in both languages, and on line breaks
  const rough = text
    .replace(/\r/g, "")
    .split(/(?<=[.!?؟।…])\s+|\n+/u)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  // a very long chunk with no punctuation is cut at a word boundary near 220 chars
  const out = [];
  for (const chunk of rough) {
    if (chunk.length <= 260) { out.push(chunk); continue; }
    let rest = chunk;
    while (rest.length > 260) {
      let cut = rest.lastIndexOf(" ", 220);
      if (cut < 80) cut = 220;
      out.push(rest.slice(0, cut).trim());
      rest = rest.slice(cut).trim();
    }
    if (rest) out.push(rest);
  }
  return out;
}

// Aggregate the window scores, weighting each by the tokens it actually holds,
// so one short emotional line cannot outweigh a long factual paragraph.
function weightedProbabilities(scored) {
  const total = scored.reduce((a, s) => a + s.weight, 0) || 1;
  const out = { mixed: 0, objective: 0, positive: 0, negative: 0 };
  for (const s of scored) LABELS.forEach((l) => { out[l] += (s.probs[l] * s.weight) / total; });
  return out;
}

// ---------- 4) balance ----------
function toPercents(probabilities) {
  const raw = {
    objective: probabilities.objective * 100,
    positive: probabilities.positive * 100,
    negative: probabilities.negative * 100,
    mixed: probabilities.mixed * 100,
  };
  const keys = Object.keys(raw);
  const floors = {};
  let used = 0;
  keys.forEach((k) => { floors[k] = Math.floor(raw[k]); used += floors[k]; });
  let rest = 100 - used;
  keys.slice()
    .sort((a, b) => (raw[b] - floors[b]) - (raw[a] - floors[a]))
    .forEach((k) => { if (rest > 0) { floors[k] += 1; rest -= 1; } });
  return {
    objective: floors.objective,
    positive: floors.positive,
    negative: floors.negative,
    mixed: floors.mixed,
    info: floors.objective,
    emotion: floors.positive + floors.negative,
  };
}

function cssColor(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function verdictKey(p) {
  if (p.mixed >= 50) return "mixed";
  if (p.info >= 55) return "balanced";
  if (p.info >= 35) return "warm";
  return "emotional";
}

// ---------- 5) copy ----------
const COPY = {
  ar: {
    dir: "rtl", lang: "ar",
    eyebrow: "تحليل عربي · قبل النشر",
    intro: "قيّم مشاعر ونية أي محتوى في ثوانٍ",
    inputLabel: "النص",
    placeholder: "الزقي البوست هنا...",
    button: "تحليل البوست",
    busy: "بحسب...",
    hint: "اكتبي حاجة الأول",
    loading: "بحمّل الموديل...",
    ready: "الموديل جاهز",
    loadError: "تعذّر تحميل الموديل",
    calcError: "حصلت مشكلة في الحساب",
    headline: "الميزان:",
    headlineUnit: "معلومة",
    threshold: "55% نقطة التوازن",
    info: "معلومة", emotion: "عاطفة", mixed: "مختلط",
    cells: { objective: "موضوعي", positive: "إيجابي", negative: "سلبي", mixed: "مختلط" },
    conf: "ثقة الموديل",
    confNote: " (الموديل مش واثق في النتيجة دي)",
    verdicts: {
      balanced: { label: "متوازن", message: "فيه معلومة كفاية والعاطفة في مكانها." },
      warm: { label: "فيه عاطفة زيادة شوية", message: "ضيفي رقم أو تفصيلة قبل ما تنشري." },
      emotional: { label: "كله عاطفة", message: "مفيش معلومة كفاية في النص دلوقتي." },
      mixed: { label: "مختلط", message: "فيه معلومة وإحساس مع بعض في نفس النص." },
    },
    warnings: {
      warm: "ضيفي رقم أو تفصيلة، وبعدها النص يبقى أهدى",
      emotional: "النص ده عاطفي جدا، راجعي قبل ما تنشري",
    },
    sentencesTitle: "جملة جملة",
    sentencesSub: "كل جملة لوحدها للتوضيح بس، مش هي اللي بتحسب الميزان فوق. الجمل اللي فيها عاطفة زيادة بتبان بالأحمر.",
    detailsTitle: "تفاصيل الاحتمالات",
    examplesTitle: "جرّبي على 3 بوستات",
    examples: [
      { label: "بوست فيه رقم", text: "الحجز متاح من يوم الأحد، وسعر التذكرة 150 جنيه للفرد." },
      { label: "بوست كله إحساس", text: "أنا مبسوطة أوي ومش مصدقة قد إيه الناس دي جميلة، بحبكم من قلبي!!!" },
      { label: "مقال قصير", text: "افتتح المعرض أبوابه يوم الخميس في تمام السادسة مساء، ويستمر حتى نهاية الشهر. الدخول مجاني للطلاب، والتذكرة العادية 40 جنيه.\nأنا شخصيا كنت متحمسة جدا للمعرض، والأعمال اللي فيه حسستني بفخر كبير إن في ناس بتشتغل بضمير كده.\nبس للأسف التنظيم كان متعب، والزحمة خلت التجربة مرهقة في الآخر." },
    ],
    footer1: "Content Analysis · مشروع من بورتفوليو هاجر",
    footer2: "موديل مدرَّب على 9,694 تويتة عربية · شغال بالكامل جوه المتصفح",
    words: (n) => `${n} كلمة`,
    longNote: (w, cov) => `الموديل اتدرّب على بوستات عربية قصيرة، فالنص الطويل بيتقيّم على ${w} نافذة (كل نافذة لحد 64 توكن) والنتيجة فوق مجمّعة على قد كلام كل نافذة. الموديل غطّى ${cov}% من النص.`,
    tooLong: (n) => `النص طويل جدا، فاتحسب أول ${n} جملة بس.`,
    sentenceInfo: "معلومة",
  },
  en: {
    dir: "ltr", lang: "en",
    eyebrow: "ARABIC ANALYSIS · BEFORE YOU POST",
    intro: "Evaluate sentiment and intent of any content in seconds",
    inputLabel: "Your text",
    placeholder: "Paste your post here...",
    button: "Analyze",
    busy: "Analyzing...",
    hint: "Type something first",
    loading: "Loading the model...",
    ready: "Model ready",
    loadError: "The model could not load",
    calcError: "Something went wrong while scoring",
    headline: "Balance:",
    headlineUnit: "information",
    threshold: "55% is the balance point",
    info: "Information", emotion: "Emotion", mixed: "Mixed",
    cells: { objective: "Objective", positive: "Positive", negative: "Negative", mixed: "Mixed" },
    conf: "Model confidence",
    confNote: " (the model is not confident in this one)",
    verdicts: {
      balanced: { label: "Balanced", message: "Enough information, and the feeling sits where it belongs." },
      warm: { label: "A little too emotional", message: "Add a number or a concrete detail before you publish." },
      emotional: { label: "All feeling", message: "There is not enough information in this text yet." },
      mixed: { label: "Mixed", message: "It carries both information and feeling at the same time." },
    },
    warnings: {
      warm: "Add a number or a detail, and the text will settle down",
      emotional: "This one runs on emotion. Read it once more before you post",
    },
    sentencesTitle: "Sentence by sentence",
    sentencesSub: "Each sentence on its own, for orientation. The balance above comes from the window scores, not from averaging these. Sentences with extra emotion show in red.",
    detailsTitle: "Probability breakdown",
    examplesTitle: "Try three examples",
    examples: [
      { label: "Post with a number", text: "Booking opens on Sunday, and a ticket is 150 EGP per person." },
      { label: "All feeling", text: "I am so happy and I still cannot believe how lovely these people are. I love you all from the bottom of my heart!!!" },
      { label: "Short article", text: "The exhibition opened its doors on Thursday at six in the evening, and it runs until the end of the month. Entry is free for students, and a regular ticket costs 40 EGP.\nI was genuinely excited about it, and the work on display made me proud that people are putting this much care into what they do.\nUnfortunately the organisation was exhausting, and the crowd made the whole visit tiring by the end." },
    ],
    footer1: "Content Analysis · a project from Hager's portfolio",
    footer2: "A model trained on 9,694 Arabic tweets · runs entirely in your browser",
    words: (n) => (n === 1 ? "1 word" : `${n} words`),
    longNote: (w, cov) => `The model was trained on short Arabic posts, so a long text is scored in ${w} windows of up to 64 tokens, weighted by how much text each window holds. It covered ${cov}% of your text.`,
    tooLong: (n) => `The text is very long, so only the first ${n} sentences were scored.`,
    sentenceInfo: "information",
  },
};

let lang = "ar";
const t = () => COPY[lang];
const el = (id) => document.getElementById(id);

const textarea = el("post-text");
const button = el("weigh-btn");
let lastResult = null;

function setBusy(busy) {
  button.disabled = busy || !textarea.value.trim() || !session;
  const label = el("analyze-label");
  if (label) label.textContent = busy ? t().busy : t().button;
}

function applyLang() {
  const c = t();
  document.documentElement.lang = c.lang;
  document.documentElement.dir = c.dir;
  el("intro").textContent = c.intro;
  el("input-label").textContent = c.inputLabel;
  textarea.placeholder = c.placeholder;
  el("hint").textContent = c.hint;
  el("headline-label").textContent = c.headline;
  el("headline-unit").textContent = c.headlineUnit;
  el("analyze-label").textContent = c.button;
  el("threshold-note").textContent = c.threshold;
  el("lbl-info").textContent = c.info;
  el("lbl-emotion").textContent = c.emotion;
  el("lbl-mixed").textContent = c.mixed;
  el("lbl-conf").textContent = c.conf;
  el("sentences-title").textContent = c.sentencesTitle;
  el("sentences-sub").textContent = c.sentencesSub;
  el("details-title").textContent = c.detailsTitle;
  el("footer-line1").textContent = c.footer1;
  el("footer-line2").textContent = c.footer2;
  document.querySelectorAll("[data-cell-label]").forEach((node) => {
    node.textContent = c.cells[node.getAttribute("data-cell-label")];
  });
  document.querySelectorAll("[data-example]").forEach((btn) => {
    btn.textContent = c.examples[Number(btn.getAttribute("data-example"))].label;
  });
  document.querySelectorAll("[data-lang]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.getAttribute("data-lang") === lang);
  });
  const status = el("status");
  if (session) status.classList.add("hidden");
  else status.textContent = c.loading;
  updateWordCount();
  if (lastResult) render(lastResult);
  setBusy(false);
}

function updateWordCount() {
  const words = textarea.value.trim() ? textarea.value.trim().split(/\s+/).length : 0;
  el("word-count").textContent = t().words(words);
}

function render(data) {
  const c = t();
  const p = data.percents;
  const v = c.verdicts[data.verdict];

  el("verdict-value").textContent = p.info + "%";
  el("verdict-value").style.color = data.color;
  const bar = el("bar-fill");
  bar.style.width = p.info + "%";
  bar.style.backgroundColor = data.color;
  el("gauge").setAttribute("aria-label", c.info + " " + p.info + "%");
  el("info-num").textContent = p.info + "%";
  el("emotion-num").textContent = p.emotion + "%";
  el("mixed-num").textContent = p.mixed + "%";
  el("verdict-line").textContent = v.label + ": " + v.message;
  el("verdict-line").style.color = data.color;

  const warning = el("warning");
  if (data.verdict === "emotional" || data.verdict === "warm") {
    warning.textContent = c.warnings[data.verdict];
    warning.className = data.verdict === "emotional" ? "warn warn-hot" : "warn warn-warm";
  } else {
    warning.textContent = "";
    warning.className = "hidden";
  }

  ["objective", "positive", "negative", "mixed"].forEach((k) => {
    const cell = el("cell-" + k);
    if (cell) cell.querySelector(".cell-pct").textContent = p[k] + "%";
  });

  el("confidence").textContent = data.confidence + "%";
  el("confidence").className = "mono";
  el("confidence").style.color = data.confidence < 50 ? "#B4762A" : "";
  el("confidence-note").textContent = data.confidence < 50 ? c.confNote : "";

  const longNote = el("long-note");
  let noteText = data.windowCount > 1 ? c.longNote(data.windowCount, data.coverage) : "";
  if (data.truncated) noteText += (noteText ? " " : "") + c.tooLong(data.truncated);
  if (noteText) { longNote.textContent = noteText; longNote.classList.remove("hidden"); }
  else { longNote.textContent = ""; longNote.classList.add("hidden"); }

  // per-sentence rows
  const card = el("sentences-card");
  const rows = el("sentence-rows");
  rows.innerHTML = "";
  if (data.sentences.length > 1) {
    card.classList.remove("hidden");
    data.sentences.forEach((s, i) => {
      const row = document.createElement("div");
      const colour = s.info >= 55 ? cssColor("--good", "#2F7D4F") : s.info >= 35 ? cssColor("--warm", "#B4762A") : cssColor("--hot", "#A63D2F");
      row.className = "s-row";
      row.innerHTML =
        '<div class="s-head">' +
        '<span class="s-num">' + (i + 1) + "</span>" +
        '<span class="s-score" style="color:' + colour + '">' + s.info + "% " + c.sentenceInfo + "</span></div>" +
        '<p class="s-text">' + escapeHtml(s.text) + "</p>" +
        '<div class="s-bar"><div style="width:' + s.info + "%;background-color:" + colour + '"></div></div>';
      rows.appendChild(row);
    });
  } else {
    card.classList.add("hidden");
  }

  const probRows = el("prob-rows");
  probRows.innerHTML = "";
  ["objective", "positive", "negative", "mixed"].forEach((k) => {
    const row = document.createElement("div");
    row.innerHTML =
      '<div class="p-row-head"><span>' + c.cells[k] + "</span><span>" + p[k] + "%</span></div>" +
      '<div class="p-bar"><div style="width:' + p[k] + '%"></div></div>';
    probRows.appendChild(row);
  });

  el("result").classList.remove("hidden");
  el("details").classList.remove("hidden");
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

async function weigh(text) {
  if (!text.trim() || !session) return;
  setBusy(true);
  try {
    const ids = tokenIds(text);
    const { windows, coverage } = buildWindows(ids);
    const scoredWindows = [];
    for (const w of windows) scoredWindows.push({ probs: await scoreIds(w.ids), weight: w.weight });
    const overall = weightedProbabilities(scoredWindows);
    const percents = toPercents(overall);
    let sentences = splitSentences(text);
    let truncated = 0;
    if (sentences.length > MAX_SENTENCES) {
      truncated = MAX_SENTENCES;
      sentences = sentences.slice(0, MAX_SENTENCES);
    }
    const sentenceRows = [];
    for (const s of sentences) {
      const p = await scoreText(s);
      sentenceRows.push({ text: s, info: toPercents(p).info });
    }
    const key = verdictKey(percents);
    const colour = key === "balanced" ? cssColor("--good", "#2F7D4F") : (key === "mixed" || key === "warm") ? cssColor("--warm", "#B4762A") : cssColor("--hot", "#A63D2F");
    const confidence = Math.round(Math.max(overall.objective, overall.positive, overall.negative, overall.mixed) * 100);
    lastResult = {
      percents, verdict: key, color: colour, confidence,
      sentenceCount: sentences.length, truncated,
      windowCount: windows.length, coverage: Math.round(coverage * 100), tokens: ids.length,
      sentences: sentenceRows,
    };
    render(lastResult);
  } catch (e) {
    el("status").classList.remove("hidden");
    el("status").textContent = t().calcError + ": " + e.message;
  } finally {
    setBusy(false);
  }
}

// ---------- wiring ----------
textarea.addEventListener("input", () => {
  updateWordCount();
  el("hint").classList.toggle("hidden", textarea.value.trim().length > 0);
  el("result").classList.add("hidden");
  el("details").classList.add("hidden");
  el("sentences-card").classList.add("hidden");
  lastResult = null;
  setBusy(false);
});

button.addEventListener("click", () => weigh(textarea.value));

document.querySelectorAll("[data-example]").forEach((btn) => {
  btn.addEventListener("click", () => {
    textarea.value = t().examples[Number(btn.getAttribute("data-example"))].text;
    textarea.dispatchEvent(new Event("input"));
    weigh(textarea.value);
  });
});

document.querySelectorAll("[data-lang]").forEach((btn) => {
  btn.addEventListener("click", () => {
    lang = btn.getAttribute("data-lang");
    applyLang();
  });
});

applyLang();

(async () => {
  try {
    await loadModel();
    el("status").classList.add("hidden");
    setBusy(false);
  } catch (e) {
    el("status").textContent = t().loadError + " (" + (e && e.message ? e.message : "runtime") + ")";
  }
})();
