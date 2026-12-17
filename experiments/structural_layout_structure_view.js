// Lightweight JS mirror of the rule-based structural view for latency estimate (TEMP).
// Covers sentence split (abbrev-guarded), ordered lists, bullets, lead-ins, topic/explicit
// headings, paragraph budget, markdown export + word validation.  Short-title heading
// heuristics (timing-dependent) are omitted; latency estimate only, not full parity.
'use strict';

const ORD = {first:1, firstly:1, second:2, secondly:2, third:3, thirdly:3, fourth:4, fourthly:4,
  fifth:5, fifthly:5, sixth:6, sixthly:6, seventh:7, seventhly:7, eighth:8, eighthly:8, ninth:9,
  ninthly:9, tenth:10, tenthly:10};
const NUM = {one:1,two:2,three:3,four:4,five:5,six:6,seven:7,eight:8,nine:9,ten:10,'1':1,'2':2,'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,'9':9,'10':10};
const ORD_ALT = 'first and foremost|first of all|first off|to begin with|to start with|to start|to begin|second of all|third of all|firstly|first|secondly|second|thirdly|third|fourthly|fourth|fifthly|fifth|sixthly|sixth|seventhly|seventh|eighthly|eighth|ninthly|ninth|tenthly|tenth';
const ORD_VAL = {"first and foremost":1,"first of all":1,"first off":1,"to begin with":1,"to start with":1,"to start":1,"to begin":1,"second of all":2,"third of all":3};
const NUM_ALT = 'one|two|three|four|five|six|seven|eight|nine|ten|1|2|3|4|5|6|7|8|9|10';
const LEAD = `["'“”‘(\\[]*`;
const RX = {
  headLabel: new RegExp(`^(${LEAD})(title|heading|topic|agenda)\\s*:`, 'i'),
  headExpl: new RegExp(`^(${LEAD})(?:part|section|chapter|module|lesson|unit)\\s+(?:${NUM_ALT})\\b`, 'i'),
  topic: /^(?:["'“”‘(\[]*)(?:let(?:'s| us)\s+(?:talk|start|begin|look)\s+(?:about|at|with|by)\b|today\s+(?:we(?:'ll| will)?|i(?:'ll| will)?|you(?:'ll| will)?)\s+(?:cover|talk about|go over|discuss|look at|learn|see)\b|in this\s+(?:video|section|episode|guide|tutorial|lesson|chapter|part)\b|this\s+(?:video|section|guide|episode|lesson)\s+(?:covers|will cover|is about)\b|here(?:'s| is)\s+what\s+(?:we(?:'ll| will)?|you(?:'ll| will)?)\s+(?:cover|talk about|learn|do|go over)\b|the topic is\b)/i,
  bulletComma: /^(?:["'“”‘(\[]*)(also|plus|besides|moreover|furthermore|additionally|in\s+addition|on\s+top\s+of\s+that|what(?:'s| is)\s+more|for\s+one\s+thing)\s*[,:;]/i,
  bulletAnother: /^(?:["'“”‘(\[]*)(another\s+(?:thing|reason|point|factor|benefit|option|example|way))(?:\s+(?:is|was))?(?=\s|[,:;.!?]|$)/i,
  num: new RegExp(`^(${LEAD})(?:number|point|step|item)\\s+(${NUM_ALT})\\s*[,:;]`, 'i'),
  ord: new RegExp(`^(${LEAD})(${ORD_ALT})\\s*[,:;]`, 'i'),
  close: new RegExp(`^(${LEAD})(last\\s+but\\s+not\\s+least|lastly|finally|last)\\s*[,:;]`, 'i'),
  generic: new RegExp(`^(${LEAD})(after\\s+that|afterwards|next|then)\\s*[,:;]`, 'i'),
  bare: new RegExp(`^(${LEAD})(${NUM_ALT})\\s*[,:;]`, 'i'),
  leadCount: /\b(two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:things?|reasons?|steps?|ways?|points?|ideas?|tips?|examples?|options?|benefits?|problems?|questions?|rules?|parts?|types?|kinds?|items?|areas?|factors?|goals?|features?|lessons?|phases?|stages?|mistakes?|categories?|guidelines?|considerations?|principles?|tasks?|checks?|topics?)\b/i,
  leadVerb: /\b(?:there are|there're|here are|here's|here is|i have|we have|i've got|we've got|i've|we've|these are|below are|cover|covering|go through|going through|go over|going over|outline|list|talk about|discuss|explain|share|show you)\b/i,
  leadSeveral: /^(?:["'“”‘(\[]*)(?:so|now|okay|alright|and|but)?\s*(?:there are|there're|here are|these are|below are|the following are|the following|we have|i have|i've got|we've got|several|a few|a couple of|many|some)\b[^.!?]*?\b(?:several|a few|a couple of|many|some|these|the following|below)\s+(?:things?|reasons?|steps?|ways?|points?|ideas?|tips?|examples?|options?|benefits?|problems?|questions?|rules?|parts?|types?|kinds?|items?|areas?|factors?|goals?|features?|considerations?)\b/i,
  leadFollow: /^(?:["'“”‘(\[]*)(?:so|now|okay|alright|and|but)?\s*(?:the following|as follows|here's what|here is what|these are|below are)\b/i,
};
const ABBREV = new Set(['mr.','mrs.','ms.','dr.','prof.','sr.','jr.','st.','vs.','etc.','e.g.','i.e.','a.m.','p.m.','approx.','fig.','dept.','est.','inc.','ltd.','co.','vol.','jan.','feb.','mar.','apr.','jun.','jul.','aug.','sep.','sept.','oct.','nov.','dec.']);
const STOP = new Set(['but','so','however','therefore','thus','overall','then','now','finally','lastly','for','you','i',"i'm",'well','okay','alright','meanwhile','instead','still','yet','actually','basically','which','that',"that's",'this','these','in','on','after','before','when','if','although','though','because']);

function splitSentences(text) {
  const out = []; let start = 0; const n = text.length, closing = `"')]}”’`;
  for (let i = 0; i < n; i++) {
    const ch = text[i];
    if (ch === '.' || ch === '!' || ch === '?') {
      if (ch === '.' && text[i + 1] === '.') continue;
      let end = i + 1; while (end < n && closing.includes(text[end])) end++;
      const nxt = end >= n || /\s/.test(text[end]);
      if (!nxt) continue;
      if (ch === '.') {
        let j = i; while (j > 0 && /[A-Za-z0-9.']/.test(text[j - 1])) j--;
        const tok = text.slice(j, i + 1).toLowerCase().replace(/^["'“”‘(\[{]+/, '');
        if (ABBREV.has(tok) || /^(?:[a-z]\.){2,}$/.test(tok) || /^[a-z]\.$/.test(tok)) continue;
      }
      const s = text.slice(start, end).trim(); if (s) out.push(s);
      let k = end; while (k < n && /\s/.test(text[k])) k++;
      start = k; i = k - 1;
    }
  }
  const tail = text.slice(start).trim(); if (tail) out.push(tail);
  return out;
}

function parseCue(s) {
  let m;
  if ((m = RX.headLabel.exec(s))) { const lab = m[2].toLowerCase(); const lvl = (lab === 'title' || lab === 'heading') ? 'h1' : 'h2'; return {block: lvl, subtype: 'head_label'}; }
  if (RX.headExpl.test(s)) return {block: 'h2', subtype: 'head_explicit'};
  if (RX.topic.test(s)) return {block: 'h2', subtype: 'topic'};
  if (RX.bulletComma.test(s) || RX.bulletAnother.test(s)) return {block: 'ul', subtype: 'bullet'};
  for (const [name, rx, sub] of [['num', RX.num, 'numbered'], ['ord', RX.ord, 'ordinal'], ['close', RX.close, 'close'], ['generic', RX.generic, 'generic'], ['bare', RX.bare, 'bare']]) {
    m = rx.exec(s); if (!m) continue;
    const markerRaw = s.slice(0, m[0].length); const content = s.slice(m[0].length).trim();
    if (!content) continue;
    let val = null; const mk = m[2].toLowerCase();
    if (sub === 'ordinal') val = ORD_VAL[mk.replace(/\s+/g, ' ')] ?? ORD[mk];
    else if (sub === 'numbered' || sub === 'bare') val = NUM[mk];
    return {block: 'ol', subtype: sub, value: val, closes: sub === 'close', needsLeadin: sub === 'bare', markerRaw, cueWords: markerRaw.split(/\s+/).length, content};
  }
  return {block: null};
}

function leadinOf(s) {
  const low = s.toLowerCase();
  const m = RX.leadCount.exec(low);
  if (m) {
    const before = low.slice(0, m.index); const num = /^\d+$/.test(m[1]) ? +m[1] : NUM[m[1]];
    if (RX.leadVerb.test(before) || m.index <= 12) return {kind: 'counted', count: num};
  }
  if (RX.leadSeveral.test(low)) return {kind: 'several'};
  if (RX.leadFollow.test(low)) return {kind: 'following'};
  return null;
}

function firstWordLow(s) { const t = s.replace(/^["'“”‘(\[{]+/, '').trim().split(/\s+/)[0] || ''; return t.replace(/^[^\w']+|[^\w']+$/g, '').toLowerCase(); }

function buildStructure(raw) {
  raw = (raw || '').trim(); if (!raw) return [];
  const sentsText = splitSentences(raw);
  const sents = []; const allWords = raw.split(/\s+/); let wi = 0;
  for (const [si, text] of sentsText.entries()) {
    const ws = text.split(/\s+/); const cue = parseCue(text); const lead = leadinOf(text);
    sents.push({index: si, text, nWords: ws.length, wordStart: wi, wordEnd: wi + ws.length, cue, leadin: lead});
    wi += ws.length;
  }
  const n = sents.length; const ol = new Map(), ul = new Map(), hd = new Map();
  // ordered lists
  let i = 0;
  while (i < n) {
    const c = sents[i].cue;
    if (c.block !== 'ol') { i++; continue; }
    let can = false;
    if (c.subtype === 'bare') { const pl = i > 0 ? sents[i - 1].leadin : null; can = !!(pl && pl.kind === 'counted' && c.value === 1); }
    else if (c.subtype !== 'generic' && !c.closes) can = c.value === 1;
    if (!can) { i++; continue; }
    const items = [i]; let k = i + 1, expected = 2, closed = false;
    while (k < n) {
      const ck = sents[k].cue; if (ck.block !== 'ol') break;
      if (ck.closes) { items.push(k); k++; closed = true; break; }
      if (ck.subtype === 'generic' || ck.value === expected) { items.push(k); k++; expected++; continue; }
      break;
    }
    if (items.length >= 2) { items.forEach((si, idx) => { const ci = sents[si].cue; ol.set(si, {run: 1, item: idx, marker: `${idx + 1}.`, rawMarker: ci.markerRaw, cueWords: ci.cueWords, content: ci.content}); }); i = k; continue; }
    i++;
  }
  // explicit bullets
  i = 0;
  while (i < n) {
    if (ol.has(i) || sents[i].cue.block !== 'ul') { i++; continue; }
    const items = [i]; let k = i + 1; while (k < n && !ol.has(k) && sents[k].cue.block === 'ul') { items.push(k); k++; }
    items.forEach((si, idx) => ul.set(si, {item: idx, marker: '-', source: 'bullet'})); i = k;
  }
  // unmarked after several/following
  i = 0;
  while (i < n) {
    if (ol.has(i) || ul.has(i)) { i++; continue; }
    const lead = sents[i].leadin; if (!lead || !['several','following'].includes(lead.kind)) { i++; continue; }
    const items = []; let k = i + 1;
    while (k < n && !ol.has(k) && !ul.has(k)) {
      const sk = sents[k];
      if (sk.cue.block !== null || sk.leadin !== null) break;
      if (sk.nWords < 2 || sk.nWords > 20) break;
      if (/[!?]["')\]}”’]*$/.test(sk.text)) break;
      if (STOP.has(firstWordLow(sk.text))) break;
      items.push(k); k++;
    }
    if (items.length >= 2) { items.forEach((si, idx) => ul.set(si, {item: idx, marker: '-', source: 'unmarked'})); i = k; continue; }
    i++;
  }
  // explicit/label/topic headings
  for (let si = 0; si < n; si++) { if (ol.has(si) || ul.has(si)) continue; const c = sents[si].cue; if (c.block === 'h1' || c.block === 'h2') hd.set(si, c.block); }
  // assemble blocks
  const blocks = []; let para = null; i = 0;
  const flush = () => { if (para) { blocks.push(mkBlock('para', para)); para = null; } };
  function item(si, extra) {
    const s = sents[si];
    return Object.assign({text: s.text, rawText: s.text, marker: null, rawMarker: null, cueWords: 0, sentenceIndices: [si], wordStart: s.wordStart, wordEnd: s.wordEnd}, extra || {});
  }
  function mkBlock(type, items) { return {type, items, wordStart: items[0].wordStart, wordEnd: items[items.length - 1].wordEnd}; }
  while (i < n) {
    if (hd.has(i)) { flush(); blocks.push(mkBlock(hd.get(i), [item(i, {marker: hd.get(i) === 'h1' ? '#' : '##'})])); i++; continue; }
    if (ol.has(i)) { flush(); const its = []; let k = i; while (k < n && ol.has(k)) { const m = ol.get(k); its.push(item(k, {text: m.content, marker: m.marker, rawMarker: m.rawMarker, cueWords: m.cueWords})); k++; } blocks.push(mkBlock('ol', its)); i = k; continue; }
    if (ul.has(i)) { flush(); const its = []; let k = i; while (k < n && ul.has(k)) { its.push(item(k, {marker: '-', bulletSource: ul.get(k).source})); k++; } blocks.push(mkBlock('ul', its)); i = k; continue; }
    // paragraph (no timing in this mirror: sentence budget only)
    if (para && para.length >= 4) flush();
    if (!para) para = [];
    para.push(item(i)); i++;
  }
  flush();
  return blocks;
}

function toMarkdown(blocks) {
  const out = [];
  for (const b of blocks) {
    if (b.type === 'para') out.push(b.items.map(it => it.text).join(' '));
    else if (b.type === 'h1') out.push('# ' + b.items[0].text);
    else if (b.type === 'h2') out.push('## ' + b.items[0].text);
    else if (b.type === 'ol') b.items.forEach((it, k) => out.push(`${it.marker || (k + 1) + '.'} ${it.text}`));
    else if (b.type === 'ul') b.items.forEach(it => out.push('- ' + it.text));
    out.push('');
  }
  return out.join('\n').trim();
}

module.exports = {splitSentences, parseCue, leadinOf, buildStructure, toMarkdown};

if (require.main === module) {
  const fs = require('fs');
  const repo = 'C:/Users/Keshav suthar/Desktop/frost-asr';
  const local = JSON.parse(fs.readFileSync(repo + '/results/parakeet06b_v2_local.json', 'utf8'));
  const tv = local.testing_video_text, mic = local.mic_laptop_text;
  const probeObj = JSON.parse(fs.readFileSync(repo + '/results/stateful_harden_probe_long.json', 'utf8')).items;
  const probe = Object.values(probeObj).map(v => v.stream_text || '').filter(s => s.trim());
  const sweep = JSON.parse(fs.readFileSync(repo + '/results/combined_stream_eval_sweep_q16.json', 'utf8'));
  const u24 = []; for (const s of ['test-clean','test-other']) for (const u of sweep.configs.U24.sets[s].utts) u24.push(u.hyp);
  const syn = {
    enum_first: "Today we'll cover three things. First, preheat the oven. Second, mix the flour and sugar. Third, bake for thirty minutes. Finally, let it cool.",
    number_one: "There are two reasons to do this. Number one, it saves time. Number two, it reduces errors.",
    bullets_also: "Let's talk about pricing. The setup cost is low. Also, support is included. Plus, training is available. Another thing is the updates are free. Besides, it scales well. In addition, it runs on two cores.",
    several_unmarked: "There are several things to consider. The setup cost is low. Support is included. Training takes one day. But this depends on your team.",
    headings: "Title: Setting Up Frost ASR. Part one. First, install the app. Second, open the settings. Next, choose your microphone. After that, test your audio. Finally, save the file.",
    list_break: "First, open the app. Second, click settings. However, this is optional. Third, restart.",
  };
  function pct(xs, q) { xs = [...xs].sort((a,b)=>a-b); const k=(xs.length-1)*q, f=Math.floor(k), c=Math.min(f+1,xs.length-1); return xs[f]+(xs[c]-xs[f])*(k-f); }
  function bench(fn, items, inner, reps) {
    for (const x of items.slice(0,5)) fn(x);
    const times = [];
    for (let r = 0; r < reps; r++) for (const x of items) {
      const t0 = process.hrtime.bigint();
      for (let k = 0; k < inner; k++) fn(x);
      times.push(Number(process.hrtime.bigint() - t0) / 1000 / inner);
    }
    return {measurements: times.length, mean_us: +(times.reduce((a,b)=>a+b,0)/times.length).toFixed(2), p50_us: +pct(times,0.5).toFixed(2), p95_us: +pct(times,0.95).toFixed(2), p99_us: +pct(times,0.99).toFixed(2)};
  }
  const full = {};
  for (const [name, items, inner, reps] of [['testing_video_158w',[tv],30,20],['mic_laptop_154w',[mic],30,20],['probe_65_utts',probe,10,4],['sweep_U24_90_utts',u24,10,4]]) {
    full[name] = {words_mean: +(items.reduce((a,x)=>a+x.split(/\s+/).length,0)/items.length).toFixed(1), buildStructure: bench(buildStructure, items, inner, reps)};
  }
  const synOut = {};
  for (const [k,v] of Object.entries(syn)) { const b = buildStructure(v); synOut[k] = {blocks: b.map(x => [x.type, x.items.length]), markdown: toMarkdown(b)}; }
  const chunkSrc = [tv, mic, ...probe, ...u24];
  function makeChunks(raw, target) { const toks = raw.split(/\s+/); const out=[]; for (let i=0;i<toks.length;i+=target) out.push(toks.slice(i,i+target).join(' ')); return out; }
  const chunkBench = {};
  for (const target of [20,30,40]) { let cs=[]; for (const raw of chunkSrc) if (raw.split(/\s+/).length>=target) cs = cs.concat(makeChunks(raw,target)); cs = cs.filter(c=>c.split(/\s+/).length>=Math.max(5,target>>1)); chunkBench[target+'w'] = {n_chunks: cs.length, buildStructure: bench(buildStructure, cs, 30, 4)}; }
  const longRaw = Array(20).fill(tv).join(' ');
  const longB = bench(buildStructure, [longRaw], 2, 12);
  const out = {engine: process.version, clock: 'process.hrtime.bigint wall batch mean (us/call)', full_transcripts: full, synthetic: synOut, chunks: chunkBench, long_3160w: {words: longRaw.split(/\s+/).length, buildStructure: longB},
               markdown_ops: bench(b => toMarkdown(b), buildStructure(tv) ? [buildStructure(tv)] : [], 500, 10)};
  fs.writeFileSync('C:/Users/Keshav suthar/AppData/Local/Temp/opencode/formatting_view/bench_structure_js.json', JSON.stringify(out, null, 1));
  console.log(JSON.stringify(out, null, 1));
  console.log('\nTV markdown:\n' + toMarkdown(buildStructure(tv)));
}
