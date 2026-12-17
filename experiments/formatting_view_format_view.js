// JS lightweight formatting mirror for latency estimate only (TEMP).
// Mirrors surface + sentence caps + main number/unit/percent/currency ITN paths.
// Server-side Python should remain the source of truth for full parity.
'use strict';

const RE_WS = /\s+/g;
const RE_SPACE_BEFORE_PUNCT = /[ \t]+([,.;:!?])/g;
const RE_DIGIT_PCT = /(\d)[ \t]+%/g;
const RE_PCT_GAP = /(?<=\d)[ \t]+%/g;
const RE_DOLLAR_GAP = /\$[ \t]+(?=\d)/g;
const RE_DOT_GLUE = /(?<=[a-z])\.(?=[A-Z])/g;
const RE_SPACE_AFTER_PUNCT = /([,;:!?])(?=[A-Za-z])/g;
const RE_COLON_DIGITS = /(?<=\d)[ \t]+:[ \t]+(?=\d)/g;
const RE_NEEDS = /^\s|\s$|\s{2,}|[\t\r\n]|[ \t]+[,.;:!?]|\d[ \t]+%|\$[ \t]+\d|(?<=[a-z])\.(?=[A-Z])|[,;:!?](?=[A-Za-z])|(?<=\d)[ \t]+:[ \t]+(?=\d)/;

function surface(text) {
  if (!text) return '';
  if (!RE_NEEDS.test(text)) return text;
  let s = text.replace(RE_WS, ' ').trim();
  if (!s) return '';
  s = s.replace(RE_SPACE_BEFORE_PUNCT, '$1').replace(RE_DIGIT_PCT, '$1%').replace(RE_PCT_GAP, '%')
       .replace(RE_DOLLAR_GAP, '$').replace(RE_DOT_GLUE, '. ').replace(RE_SPACE_AFTER_PUNCT, '$1 ')
       .replace(RE_COLON_DIGITS, ':');
  return s.replace(RE_WS, ' ').trim();
}

const ACRONYMS = {tv:'TV', tvs:'TVs', ui:'UI', uis:'UIs', ai:'AI', api:'API', cpu:'CPU', gpu:'GPU',
  ram:'RAM', ssd:'SSD', usb:'USB', hdmi:'HDMI', led:'LED', lcd:'LCD', ok:'OK', 'u.s.':'U.S.', 'u.k.':'U.K.'};
const PROTECTED = new Set(['iphone','ipad','ios','imac','macos','ebay','mrna','trna','rrna','ph','e.g.','i.e.','etc.','vs.']);
const ABBREV = new Set(['mr.','mrs.','ms.','dr.','prof.','sr.','jr.','st.','vs.','etc.','e.g.','i.e.','a.m.','p.m.',
  'approx.','fig.','dept.','est.','inc.','ltd.','co.','vol.','jan.','feb.','mar.','apr.','jun.','jul.','aug.','sep.','sept.','oct.','nov.','dec.']);
const DIALOGUE = new Set(['said','says','asked','asks','inquired','enquired','replied','answered','cried','called','shouted',
  'whispered','murmured','muttered','remarked','exclaimed','added','continued','began','returned','responded','repeated',
  'observed','suggested','insisted','declared','explained']);
const RE_DOTTED = /^(?:[a-z]\.){2,}$/;
const RE_INITIAL = /^[a-z]\.$/;
const RE_PRONOUN_I = /(?<![\w'’])i(?=(?:['’](?:m|ve|ll|d))?(?![\w'’]|\.\w))/g;

function isNonBoundaryDot(text, i) {
  let j = i;
  while (j > 0 && /[A-Za-z0-9.']/.test(text[j - 1])) j--;
  const tok = text.slice(j, i + 1).toLowerCase().replace(/^["'“”‘(\[{]+/, '');
  return ABBREV.has(tok) || RE_DOTTED.test(tok) || RE_INITIAL.test(tok);
}

function sentenceSpans(text) {
  if (!text) return [];
  const n = text.length, spans = [], closing = `"')]}”’`;
  let start = 0, i = 0;
  while (i < n) {
    const ch = text[i];
    if (ch === '.' || ch === '!' || ch === '?') {
      if (ch === '.' && i + 1 < n && text[i + 1] === '.') { i++; continue; }
      let end = i + 1;
      while (end < n && closing.includes(text[end])) end++;
      const nxtWs = end >= n || /\s/.test(text[end]);
      if (nxtWs && !(ch === '.' && isNonBoundaryDot(text, i))) {
        let s0 = start, s1 = end;
        while (s0 < end && /\s/.test(text[s0])) s0++;
        while (s1 > s0 && /\s/.test(text[s1 - 1])) s1--;
        if (s1 > s0) spans.push([s0, s1]);
        let k = end;
        while (k < n && /\s/.test(text[k])) k++;
        start = k; i = k; continue;
      }
    }
    i++;
  }
  let s0 = start, s1 = n;
  while (s0 < n && /\s/.test(text[s0])) s0++;
  while (s1 > s0 && /\s/.test(text[s1 - 1])) s1--;
  if (s1 > s0) spans.push([s0, s1]);
  return spans;
}

function caseFixWord(word) {
  if (!word) return null;
  let k = 0; while (k < word.length && `"'“”‘([{`.includes(word[k])) k++;
  const lead = word.slice(0, k), body = word.slice(k);
  const md = /^((?:[a-z]\.){2,})(.*)$/.exec(body);
  if (md) return lead + md[1].toUpperCase() + md[2];
  let j = word.length; while (j > k && `.,;:!?"'”’)]}`.includes(word[j - 1])) j--;
  const core = word.slice(k, j), trail = word.slice(j);
  if (!core || !/[a-z]/.test(core[0])) return null;
  const low = core.toLowerCase();
  if (PROTECTED.has(low)) return null;
  if (ACRONYMS[low]) return lead + ACRONYMS[low] + trail;
  if (!/^[a-z]+(?:['’][a-z]+)?$/.test(core)) return null;
  return lead + core[0].toUpperCase() + core.slice(1) + trail;
}

function capSpan(sentence, allowInitial) {
  if (!sentence) return sentence;
  if (allowInitial) {
    const m = /^(\s*)(\S+)([\s\S]*)$/.exec(sentence);
    if (m) { const f = caseFixWord(m[2]); if (f !== null) sentence = m[1] + f + m[3]; }
  }
  return sentence.replace(RE_PRONOUN_I, 'I');
}

function capitalizeSentences(text) {
  const spans = sentenceSpans(text);
  if (!spans.length) return text;
  let out = '', prev = 0, prevTerm = '';
  for (const [a, b] of spans) {
    const seg = text.slice(a, b);
    let skip = false;
    if (prevTerm === '?' || prevTerm === '!') {
      const toks = seg.split(/\s+/).slice(0, 4);
      if (toks.some(t => DIALOGUE.has(t.replace(/^["'“”‘(\[{]+|[\.,;:!?"'”’)\]}]+$/g, '').toLowerCase()))) skip = true;
    }
    out += text.slice(prev, a) + capSpan(seg, !skip);
    prev = b;
    let t = seg.trimEnd(), q = t.length - 1;
    while (q >= 0 && `"')]}”’`.includes(t[q])) q--;
    prevTerm = q >= 0 ? t[q] : '';
  }
  return out + text.slice(prev);
}

// ---- ITN (subset mirror: units, percent, currency, cardinal/decimal) ----
const ONES = {zero:0, one:1, two:2, three:3, four:4, five:5, six:6, seven:7, eight:8, nine:9, ten:10, eleven:11,
  twelve:12, thirteen:13, fourteen:14, fifteen:15, sixteen:16, seventeen:17, eighteen:18, nineteen:19};
const TENS = {twenty:20, thirty:30, forty:40, fifty:50, sixty:60, seventy:70, eighty:80, ninety:90};
const SCALES = {hundred:100, thousand:1000};
const UNITS = {inch:'inch', inches:'inch', watt:'watt', watts:'watt', gb:'GB', mb:'MB', tb:'TB', kb:'KB', hz:'Hz', khz:'kHz',
  mhz:'MHz', ghz:'GHz', kg:'kg', cm:'cm', mm:'mm', kilogram:'kg', kilograms:'kg', gigabyte:'GB', gigabytes:'GB',
  megabyte:'MB', megabytes:'MB', terabyte:'TB', terabytes:'TB', kilometer:'km', kilometers:'km', hertz:'Hz',
  kilohertz:'kHz', megahertz:'MHz', gigahertz:'GHz', kilowatt:'kW', kilowatts:'kW', megawatt:'MW', megawatts:'MW',
  millisecond:'ms', milliseconds:'ms', centimeter:'cm', centimeters:'cm', millimeter:'mm', millimeters:'mm'};
const CURRENCY = {dollars:'$', dollar:'$', euros:'€', euro:'€'};
const AMBIG_NOUNS = new Set(['pounds','pound','bucks','quid','cents','cent']);
const RANGE = new Set(['to','or','versus','vs','through']);
const TRAIL = `.,;:!?"'”’)]}`;
const LEAD = `"'“”‘([{`;
const RE_GLUED = /^(\d+(?:\.\d+)?)([A-Za-z]+)$/;
const RE_DIGIT = /^\d+(?:\.\d+)?$/;
const RE_CARD_HYPH = /^(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-(one|two|three|four|five|six|seven|eight|nine)$/;

function affix(tok) {
  let i = 0, n = tok.length;
  while (i < n && LEAD.includes(tok[i])) i++;
  let j = n;
  while (j > i && TRAIL.includes(tok[j - 1])) j--;
  return [tok.slice(0, i), tok.slice(i, j), tok.slice(j)];
}
function numTok(tok) {
  const [, core] = affix(tok); const low = core.toLowerCase();
  if (ONES[low] !== undefined) return ['ones', ONES[low]];
  if (TENS[low] !== undefined) return ['tens', TENS[low]];
  if (SCALES[low] !== undefined) return [low, SCALES[low]];
  if (low === 'and') return ['and', 0];
  const m = RE_CARD_HYPH.exec(low);
  if (m) return ['combo', TENS[m[1]] + ONES[m[2]]];
  return null;
}
function parseBelow100(tokens, i) {
  if (i >= tokens.length) return null;
  const t = numTok(tokens[i]); if (!t) return null;
  const [kind, val] = t; const trail = affix(tokens[i])[2];
  if (kind === 'ones' || kind === 'combo') return [val, i + 1];
  if (kind === 'tens') {
    let j = i + 1;
    if (trail === '' && j < tokens.length) {
      const t2 = numTok(tokens[j]);
      if (t2 && t2[0] === 'ones' && t2[1] >= 1 && t2[1] <= 9 && !LEAD.includes(tokens[j][0])) return [val + t2[1], j + 1];
    }
    return [val, j];
  }
  return null;
}
function parseUnder1000(tokens, i) {
  const r = parseBelow100(tokens, i); if (!r) return null;
  let [val, j] = r;
  if (j < tokens.length && affix(tokens[j - 1])[2] === '') {
    const t = numTok(tokens[j]);
    if (t && t[0] === 'hundred' && val >= 1 && val <= 9) {
      const hTrail = affix(tokens[j])[2]; val *= 100; j++;
      if (j < tokens.length && hTrail === '') {
        const tAnd = numTok(tokens[j]);
        if (tAnd && tAnd[0] === 'and' && affix(tokens[j])[2] === '') {
          const r2 = parseBelow100(tokens, j + 1); if (r2) return [val + r2[0], r2[1]];
        } else { const r2 = parseBelow100(tokens, j); if (r2) return [val + r2[0], r2[1]]; }
      }
      return [val, j];
    }
  }
  return [val, j];
}
function parseCardinal(tokens, i) {
  const r = parseUnder1000(tokens, i); if (!r) return null;
  let [val, j] = r;
  if (j < tokens.length && affix(tokens[j - 1])[2] === '') {
    const t = numTok(tokens[j]);
    if (t && t[0] === 'thousand' && val >= 1 && val <= 999) {
      const tTrail = affix(tokens[j])[2]; val *= 1000; j++;
      if (j < tokens.length && tTrail === '') {
        const tAnd = numTok(tokens[j]);
        if (tAnd && tAnd[0] === 'and' && affix(tokens[j])[2] === '') {
          const r2 = parseUnder1000(tokens, j + 1); if (r2) return [val + r2[0], r2[1]];
        } else { const r2 = parseUnder1000(tokens, j); if (r2) return [val + r2[0], r2[1]]; }
      }
      return [val, j];
    }
  }
  return [val, j];
}
function startsCardinal(tokens, i) {
  if (i >= tokens.length) return false;
  const [, core] = affix(tokens[i]); const low = core.toLowerCase();
  return ONES[low] !== undefined || TENS[low] !== undefined || RE_CARD_HYPH.test(low);
}
function itnTokens(tokens) {
  const n = tokens.length, out = []; let i = 0, lastWasNumber = false, lastCore = '';
  const rawThrough = (end) => { out.push(tokens.slice(i, end).join(' ')); i = end; };
  while (i < n) {
    const tok = tokens[i]; const [lead, core, trail] = affix(tok); const low = core.toLowerCase();
    if (core && /\d/.test(core[0])) {
      const m = RE_GLUED.exec(core);
      if (m && UNITS[m[2].toLowerCase()] !== undefined) { out.push(tok); lastWasNumber = true; lastCore = low; i++; continue; }
      if (RE_DIGIT.test(core) && i + 1 < n) {
        const [l2, c2, t2] = affix(tokens[i + 1]); const low2 = c2.toLowerCase();
        if (UNITS[low2] !== undefined && !l2) {
          out.push(`${lead}${core}-${UNITS[low2]}${t2}`); lastWasNumber = true; lastCore = core; i += 2; continue;
        }
        if (low2 === 'percent' && !l2) { out.push(`${lead}${core}%${t2}`); lastWasNumber = true; lastCore = core; i += 2; continue; }
      }
    }
    if (startsCardinal(tokens, i)) {
      const parsed = parseCardinal(tokens, i);
      if (parsed) {
        let [intVal, j] = parsed;
        // decimal
        let numStr = String(intVal), end = j;
        if (j < n) {
          const [pl, pc, pt] = affix(tokens[j]);
          if (!pl && !pt && pc.toLowerCase() === 'point') {
            let k = j + 1; let digits = '';
            while (k < n) {
              const [, c, ] = affix(tokens[k]); const cw = c.toLowerCase();
              if (ONES[cw] !== undefined && ONES[cw] <= 9) { digits += String(ONES[cw]); k++; }
              else if ((cw === 'oh' || cw === 'o') && digits === '') { digits += '0'; k++; }
              else break;
            }
            if (digits) { numStr = `${intVal}.${digits}`; end = k; }
          }
        }
        // unit / percent / currency
        if (end < n) {
          const [l2, c2, t2] = affix(tokens[end]); const low2 = c2.toLowerCase();
          if (!l2 && UNITS[low2] !== undefined) { out.push(`${lead}${numStr}-${UNITS[low2]}${t2}`); lastWasNumber = true; lastCore = numStr; i = end + 1; continue; }
          if (!l2 && low2 === 'percent') { out.push(`${lead}${numStr}%${t2}`); lastWasNumber = true; lastCore = numStr; i = end + 1; continue; }
          if (!l2 && CURRENCY[low2] !== undefined) {
            const isInt = !numStr.includes('.');
            if (!(low2 === 'dollar' || low2 === 'euro') || (isInt && intVal === 1)) {
              if (isInt && trail === '' && end + 1 < n && affix(tokens[end + 1])[1].toLowerCase() === 'and') {
                const c = parseCardinal(tokens, end + 2);
                if (c && c[0] <= 99 && c[1] < n && ['cents','cent'].includes(affix(tokens[c[1]])[1].toLowerCase())) {
                  const ct = affix(tokens[c[1]])[2];
                  out.push(`${lead}${CURRENCY[low2]}${intVal}.${String(c[0]).padStart(2,'0')}${ct}`); lastWasNumber = true; lastCore = numStr; i = c[1] + 1; continue;
                }
              }
              out.push(`${lead}${CURRENCY[low2]}${numStr}${t2}`); lastWasNumber = true; lastCore = numStr; i = end + 1; continue;
            }
          }
          if (!l2 && AMBIG_NOUNS.has(low2)) { rawThrough(end + 1); lastWasNumber = false; lastCore = ''; continue; }
        }
        // bare guards
        const prevTrail = affix(tokens[j - 1])[2];
        if (intVal < 100 && j < n && prevTrail === '' && affix(tokens[j])[1].toLowerCase() === 'and' && affix(tokens[j])[2] === '' && startsCardinal(tokens, j + 1)) {
          let r2 = parseCardinal(tokens, j + 1); let e2 = r2 ? r2[1] : j + 1;
          if (e2 < n && UNITS[affix(tokens[e2])[1].toLowerCase()] !== undefined) e2++;
          rawThrough(e2); lastWasNumber = false; lastCore = ''; continue;
        }
        if (end < n && startsCardinal(tokens, end)) {
          let e2 = end;
          while (e2 < n && startsCardinal(tokens, e2)) { const r2 = parseCardinal(tokens, e2); if (!r2 || r2[1] <= e2) break; e2 = r2[1]; }
          if (e2 < n && UNITS[affix(tokens[e2])[1].toLowerCase()] !== undefined) e2++;
          rawThrough(e2); lastWasNumber = false; lastCore = ''; continue;
        }
        const firstLow = affix(tokens[i])[1].toLowerCase();
        if (firstLow === 'one' && j === i + 1) {
          const nextCore = j < n ? affix(tokens[j])[1].toLowerCase() : '';
          const rangeNext = j < n && RANGE.has(nextCore) && affix(tokens[j])[2] === '' && startsCardinal(tokens, j + 1);
          const rangePrev = RANGE.has(lastCore) && lastWasNumber;
          if (!(rangeNext || rangePrev)) { out.push(tok); lastWasNumber = false; lastCore = firstLow; i++; continue; }
        }
        const lastTrail = affix(tokens[end - 1])[2];
        out.push(`${lead}${numStr}${lastTrail}`);
        lastWasNumber = true; lastCore = numStr; i = end; continue;
      }
    }
    out.push(tok);
    if (!(RANGE.has(low) && lastWasNumber)) lastWasNumber = false;
    lastCore = low; i++;
  }
  return out;
}

function itn(text) {
  const t = text.replace(RE_WS, ' ').trim();
  if (!t) return '';
  return itnTokens(t.split(' ')).filter(Boolean).join(' ').trim();
}

function formatText(raw) {
  if (!raw) return '';
  let s = surface(raw);
  s = capitalizeSentences(s);
  s = surface(itn(s));
  return s;
}

function formatParagraphs(raw, perPara = 3, maxWords = 70) {
  const fmt = formatText(raw);
  const spans = sentenceSpans(fmt).map(([a, b]) => fmt.slice(a, b));
  const paras = []; let cur = [], words = 0;
  for (const s of spans) {
    cur.push(s); words += s.split(/\s+/).length;
    if (cur.length >= perPara || words >= maxWords) { paras.push(cur.join(' ')); cur = []; words = 0; }
  }
  if (cur.length) paras.push(cur.join(' '));
  return paras;
}

module.exports = {surface, capitalizeSentences, itn, formatText, formatParagraphs, sentenceSpans};

if (require.main === module) {
  const fs = require('fs');
  const repo = 'C:/Users/Keshav suthar/Desktop/frost-asr';
  const local = JSON.parse(fs.readFileSync(repo + '/results/parakeet06b_v2_local.json', 'utf8'));
  const tv = local.testing_video_text, mic = local.mic_laptop_text;
  const probeObj = JSON.parse(fs.readFileSync(repo + '/results/stateful_harden_probe_long.json', 'utf8')).items;
  const probe = Object.values(probeObj).map(v => v.stream_text || '').filter(s => s.trim());
  const sweep = JSON.parse(fs.readFileSync(repo + '/results/combined_stream_eval_sweep_q16.json', 'utf8'));
  const u24 = [];
  for (const setn of ['test-clean', 'test-other']) for (const u of sweep.configs.U24.sets[setn].utts) u24.push(u.hyp);

  function makeChunks(raw, target) {
    const re = /\S+/g, spans = []; let m;
    while ((m = re.exec(raw))) spans.push([m.index, m.index + m[0].length]);
    if (!spans.length) return [];
    const chunks = []; let start = 0, i = 0;
    while (i < spans.length) {
      const j = Math.min(spans.length, i + target); const end = spans[j - 1][1];
      chunks.push(raw.slice(start, end)); start = end; i = j;
    }
    if (start < raw.length) chunks[chunks.length - 1] += raw.slice(start);
    return chunks;
  }
  function pct(xs, q) { xs = [...xs].sort((a,b)=>a-b); const k=(xs.length-1)*q, f=Math.floor(k), c=Math.min(f+1,xs.length-1); return xs[f]+(xs[c]-xs[f])*(k-f); }
  function bench(fn, items, inner, reps) {
    for (const x of items.slice(0, 5)) fn(x);
    const times = [];
    for (let r = 0; r < reps; r++) for (const x of items) {
      const t0 = process.hrtime.bigint();
      for (let k = 0; k < inner; k++) fn(x);
      times.push(Number(process.hrtime.bigint() - t0) / 1000 / inner);
    }
    return {measurements: times.length, mean_us: +(times.reduce((a,b)=>a+b,0)/times.length).toFixed(2),
            p50_us: +pct(times,0.5).toFixed(2), p95_us: +pct(times,0.95).toFixed(2), p99_us: +pct(times,0.99).toFixed(2)};
  }
  const full = {};
  for (const [name, items, inner, reps] of [['testing_video',[tv],40,40],['mic_laptop',[mic],40,40],['probe_65_utts',probe,15,6],['sweep_U24_90_utts',u24,15,6]]) {
    full[name] = {words_mean: +(items.reduce((a,x)=>a+x.split(/\s+/).length,0)/items.length).toFixed(1),
                  formatText: bench(formatText, items, inner, reps),
                  formatParagraphs: bench(formatParagraphs, items, Math.max(1, inner>>1), reps)};
  }
  const chunkSrc = [tv, mic, ...probe, ...u24];
  const chunks = {};
  for (const target of [20, 30, 40]) {
    let cs = []; for (const raw of chunkSrc) if (raw.split(/\s+/).length >= target) cs = cs.concat(makeChunks(raw, target));
    cs = cs.filter(c => c.split(/\s+/).length >= Math.max(5, target >> 1));
    chunks[target + 'w'] = {n_chunks: cs.length, formatText: bench(formatText, cs, 30, 4)};
  }
  const longRaw = Array(20).fill(tv).join(' ');
  const longB = bench(formatText, [longRaw], 2, 12);
  const out = {engine: process.version, clock: 'process.hrtime.bigint wall-clock batch mean (us/call)',
               full_transcripts: full, chunks, long_3160w: {words: longRaw.split(/\s+/).length, formatText: longB},
               sentences_tv: sentenceSpans(tv).length};
  fs.writeFileSync('C:/Users/Keshav suthar/AppData/Local/Temp/opencode/formatting_view/bench_js.json', JSON.stringify(out, null, 1));
  console.log(JSON.stringify(out, null, 1));
  console.log('\nTV raw   :', tv);
  console.log('TV js fmt:', formatText(tv));
  console.log('TV paras :', JSON.stringify(formatParagraphs(tv)));
  console.log('MIC js fmt:', formatText(mic));
}
