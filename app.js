/* ميزان البوست — المحرّك الحقيقي
   يتكوّن من ثلاث قطع:
   1) مُقطِّع الكلمات (WordPiece) نفسه المستخدم في تدريب الموديل.
   2) موديل BERT صغير مدرَّب على 9,694 تويتة عربية (ASTD) ومصدَّر إلى ONNX.
   3) واجهة تحسب الميزان من الاحتمالات الأربعة.
   كل الحساب داخل المتصفح؛ مفيش أي سيرفر. */

// ---------- 1) التقطيع ----------
const TOK = window.__TOKENIZER;
const VOCAB = TOK.model.vocab;

const isControl = (cp) => {
  // Cc / Cf مثل محارف التحكم، مع استثناء المسافات
  return (cp >= 0 && cp <= 31) || (cp >= 127 && cp <= 159) || cp === 0xfffd;
};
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
  // مسافة حول الحروف الصينية كما في BERT
  let spaced = "";
  for (const ch of out) {
    spaced += isCJK(ch.codePointAt(0)) ? " " + ch + " " : ch;
  }
  return spaced;
}

function normalize(text) {
  let s = cleanText(text);
  s = s.toLowerCase();
  // strip_accents: NFD ثم حذف علامات التشكيل (وهو ما يفعله الموديل وقت التدريب)
  s = s.normalize("NFD").replace(/\p{Mn}/gu, "");
  return s;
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

function encode(text, maxLen = 64) {
  const ids = [VOCAB["[CLS]"]];
  for (const word of preTokenize(normalize(text))) {
    for (const p of wordPiece(word)) ids.push(VOCAB[p]);
    if (ids.length >= maxLen - 1) break;
  }
  ids.push(VOCAB["[SEP]"]);
  const truncated = ids.slice(0, maxLen);
  return {
    input_ids: BigInt64Array.from(truncated.map((i) => BigInt(i ?? VOCAB["[UNK]"]))),
    attention_mask: BigInt64Array.from(truncated.map(() => 1n)),
    length: truncated.length,
  };
}

// ---------- 2) الموديل ----------
const LABELS = ["mixed", "objective", "positive", "negative"];
let session = null;

function base64ToBytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

async function loadModel() {
  if (!window.ort) throw new Error("تعذّر تحميل مكتبة التشغيل (محتاجة إنترنت أول مرة)");
  ort.env.wasm.numThreads = 1;
  // الموديل بيتحمّل من ملف assets/model.onnx جنب الصفحة، أو من نسخة base64 لو موجودة
  const bytes = window.__MODEL_B64
    ? base64ToBytes(window.__MODEL_B64)
    : new Uint8Array(await (await fetch("model.onnx")).arrayBuffer());
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

async function classify(text) {
  const { input_ids, attention_mask, length } = encode(text);
  const feeds = {
    input_ids: new ort.Tensor("int64", input_ids, [1, length]),
    attention_mask: new ort.Tensor("int64", attention_mask, [1, length]),
  };
  const out = await session.run(feeds);
  const logits = Array.from(out.logits.data);
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((e) => e / sum);
  const probabilities = {};
  LABELS.forEach((l, i) => { probabilities[l] = probs[i]; });
  return probabilities;
}

// ---------- 3) حساب الميزان ----------
// الاحتمالات الأربعة بتجمع 100%: موضوعي = معلومة، إيجابي + سلبي = عاطفة، ومختلط لوحده.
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
  keys
    .slice()
    .sort((a, b) => (raw[b] - floors[b]) - (raw[a] - floors[a]))
    .forEach((k) => { if (rest > 0) { floors[k] += 1; rest -= 1; } });
  return {
    objective: floors.objective,
    info: floors.objective,
    positive: floors.positive,
    negative: floors.negative,
    mixed: floors.mixed,
    emotion: floors.positive + floors.negative,
  };
}

function verdict(p) {
  if (p.mixed >= 50) {
    return { label: "مختلط", message: "فيه معلومة وإحساس مع بعض في نفس البوست.", color: "#B4762A" };
  }
  if (p.info >= 55) {
    return { label: "متوازن", message: "فيه معلومة كفاية والعاطفة في مكانها.", color: "#2F7D4F" };
  }
  if (p.info >= 35) {
    return { label: "فيه عاطفة زيادة شوية", message: "ضيفي رقم أو تفصيلة قبل ما تنشري.", color: "#B4762A" };
  }
  return { label: "كله عاطفة", message: "مفيش معلومة كفاية في البوست دلوقتي.", color: "#A63D2F" };
}

// ---------- 4) الواجهة ----------
const AR = { objective: "موضوعي", positive: "إيجابي", negative: "سلبي", mixed: "مختلط" };
const ORDER = ["objective", "positive", "negative", "mixed"];

const el = (id) => document.getElementById(id);
const textarea = el("post-text");
const button = el("weigh-btn");
const wordCount = el("word-count");
const hint = el("hint");
const result = el("result");
const details = el("details");
const status = el("status");

function setBusy(busy) {
  button.disabled = busy || !textarea.value.trim();
  button.textContent = busy ? "بحسب..." : "اوزنه";
}

function render(p) {
  const v = verdict(p);
  el("verdict-value").textContent = p.info + "%";
  el("verdict-value").style.color = v.color;
  const bar = el("bar-fill");
  bar.style.width = p.info + "%";
  bar.style.backgroundColor = v.color;
  el("gauge").setAttribute("aria-label", "نسبة المعلومة " + p.info + "%");
  el("info-num").textContent = p.info + "%";
  el("emotion-num").textContent = p.emotion + "%";
  el("mixed-num").textContent = p.mixed + "%";
  el("verdict-line").textContent = v.label + ": " + v.message;
  el("verdict-line").style.color = v.color;

  const warning = el("warning");
  if (v.label === "كله عاطفة") {
    warning.textContent = "البوست ده عاطفي جدا، راجعي قبل ما تنشري";
    warning.className = "mt-4 rounded-[10px] border border-[#E5BDB7] bg-[#FBEDEC] px-3.5 py-3 text-sm leading-[1.8] text-[#A63D2F]";
  } else if (v.label === "فيه عاطفة زيادة شوية") {
    warning.textContent = "ضيفي رقم أو تفصيلة، وبعدها البوست يبقى أهدى";
    warning.className = "mt-4 rounded-[10px] border border-[#E8D3AE] bg-[#FBF4E8] px-3.5 py-3 text-sm leading-[1.8] text-[#B4762A]";
  } else {
    warning.textContent = "";
    warning.className = "hidden";
  }

  ORDER.forEach((k) => {
    const cell = el("cell-" + k);
    if (!cell) return;
    cell.querySelector(".cell-pct").textContent = p[k] + "%";
  });

  const conf = Math.round(Math.max(p.objective, p.positive, p.negative, p.mixed));
  el("confidence").textContent = conf + "%";
  el("confidence").className = "font-mono" + (conf < 50 ? " text-[#B4762A]" : "");
  el("confidence-note").textContent = conf < 50 ? " (الموديل مش واثق في النتيجة دي)" : "";

  const rows = el("prob-rows");
  rows.innerHTML = "";
  ORDER.forEach((k) => {
    const row = document.createElement("div");
    row.innerHTML =
      '<div class="mb-1.5 flex justify-between text-[13px] text-[#5B6B62]">' +
      '<span>' + AR[k] + "</span>" +
      '<span class="font-mono text-[#1F2A24]">' + p[k] + "%</span></div>" +
      '<div class="h-2 overflow-hidden rounded-[6px] bg-[#EFE3E9]">' +
      '<div class="h-full rounded-[6px] bg-[#24E146]" style="width:' + p[k] + '%"></div></div>';
    rows.appendChild(row);
  });

  result.classList.remove("hidden");
  details.classList.remove("hidden");
}

async function weigh(text) {
  if (!text.trim() || !session) return;
  setBusy(true);
  try {
    const probs = await classify(text);
    render(toPercents(probs));
  } catch (e) {
    status.textContent = "حصلت مشكلة في الحساب: " + e.message;
  } finally {
    setBusy(false);
  }
}

textarea.addEventListener("input", () => {
  const words = textarea.value.trim() ? textarea.value.trim().split(/\s+/).length : 0;
  wordCount.textContent = words + " كلمة";
  hint.classList.toggle("hidden", textarea.value.trim().length > 0);
  result.classList.add("hidden");
  details.classList.add("hidden");
  setBusy(false);
});

button.addEventListener("click", () => weigh(textarea.value));

document.querySelectorAll("[data-example]").forEach((b) => {
  b.addEventListener("click", () => {
    textarea.value = b.getAttribute("data-example");
    textarea.dispatchEvent(new Event("input"));
    weigh(textarea.value);
  });
});

(async () => {
  try {
    status.textContent = "بحمّل الموديل...";
    await loadModel();
    status.textContent = "الموديل جاهز";
    status.classList.add("hidden");
    button.disabled = !textarea.value.trim();
  } catch (e) {
    status.textContent = "تعذّر تحميل الموديل: " + e.message;
  }
})();
