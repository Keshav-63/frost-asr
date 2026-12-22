import sys, os, re, json, time
from pathlib import Path
from collections import Counter, defaultdict
from rapidfuzz.distance import Levenshtein
W = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave13_work")
sys.path.insert(0, str(W))
from scoring_fast import load_e22, load_libri, FastOfficialScorer
root = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")

COMMON_PATH = Path(r"C:\Users\Keshav suthar\.local\share\opencode\tool-output\tool_2931ff7d3001Q8DA6mqzORNxHB")
COMMON = set(l.strip().lower() for l in open(COMMON_PATH, encoding="utf-8") if l.strip())
WORD = re.compile(r"[A-Za-z]+")

def apply_case(src_surface, canon_lower):
    if src_surface.isupper() and len(src_surface) > 1:
        return canon_lower.upper()
    if src_surface[:1].isupper():
        return canon_lower[:1].upper() + canon_lower[1:]
    return canon_lower

def stems_of(w):
    st = {w}
    if len(w) >= 5 and w.endswith("s") and not w.endswith("ss"):
        st.add(w[:-1])
    if len(w) >= 6 and w.endswith("es"):
        st.add(w[:-2])
    if len(w) >= 6 and w.endswith("ed"):
        st.add(w[:-2])
        if len(w) >= 7 and w[-3] == w[-4]:
            st.add(w[:-3])
    if len(w) >= 6 and w.endswith("ing"):
        st.add(w[:-3])
        if len(w) >= 7 and w[-4] == w[-5]:
            st.add(w[:-4])
    # drop only stems of length>=4 to avoid tiny collisions
    return {s for s in st if len(s) >= 4}

def group_tokens(cnt, surf, cfg):
    min_len = cfg.get("min_len", 5)
    k = cfg.get("k", 5)
    k_canon = cfg.get("k_canon", None)  # None means no cap on canonical count
    edit = cfg.get("edit", 1)
    mode = cfg.get("mode", "d1_pair")
    same_first = cfg.get("same_first", False)
    min_canon = cfg.get("min_canon", 2)
    upper_only = cfg.get("upper_only", False)

    def is_oov(w):
        return w not in COMMON and w.isalpha()

    def is_tickerish(w):
        if upper_only == "majority":
            vals = surf[w]
            n = sum(vals.values())
            up = sum(v for s, v in vals.items() if s.isupper() and len(s) > 1)
            return up > 0 and up * 2 >= n
        return all(s.isupper() and len(s) > 1 for s in surf[w])

    def can_canon(w):
        if not is_oov(w) or len(w) < min_len:
            return False
        if k_canon is not None and cnt[w] > k_canon:
            return False
        if upper_only and not is_tickerish(w):
            return False
        return True

    def eligible(w):
        return can_canon(w) and cnt[w] <= k

    elig = sorted(w for w in cnt if eligible(w))
    target_to_canon = {}
    groups_out = []
    if mode == "d1_pair":
        for w in elig:
            best = None
            for c in sorted(cnt):
                if c == w: continue
                if not can_canon(c): continue
                if cnt[c] < min_canon or cnt[c] <= cnt[w]: continue
                if abs(len(c) - len(w)) > edit: continue
                if same_first and c[0] != w[0]: continue
                if Levenshtein.distance(w, c) <= edit:
                    if best is None or cnt[c] > best[1] or (cnt[c] == best[1] and c < best[0]):
                        best = (c, cnt[c])
            if best is not None:
                target_to_canon[w] = best[0]
                groups_out.append({"canonical": best[0], "canonical_count": cnt[best[0]], "targets": {w: cnt[w]}, "same_first": same_first, "edit": edit})
    elif mode == "component":
        bits = [w for w in elig if can_canon(w)]
        adj = {w: set() for w in bits}
        for i, a in enumerate(bits):
            for b in bits[i+1:]:
                if abs(len(a)-len(b)) <= edit and (not same_first or a[0] == b[0]) and Levenshtein.distance(a, b) <= edit:
                    adj[a].add(b); adj[b].add(a)
        seen = set()
        for w in bits:
            if w in seen: continue
            stack = [w]; comp = []; seen.add(w)
            while stack:
                x = stack.pop(); comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y); stack.append(y)
            if len(comp) < 2: continue
            counts = sorted(((cnt[x], x) for x in comp), reverse=True)
            top_c, top_w = counts[0]
            if len(counts) > 1 and counts[1][0] == top_c:
                continue  # tie -> skip whole component
            if top_c < min_canon: continue
            targets = {x: cnt[x] for x in comp if x != top_w}
            for x in targets: target_to_canon[x] = top_w
            groups_out.append({"canonical": top_w, "canonical_count": top_c, "targets": targets, "component": sorted(comp)})
    elif mode == "morph":
        # group by shared stem string among eligible tokens
        stem_map = defaultdict(set)
        for w in elig:
            for s in stems_of(w):
                stem_map[s].add(w)
        # collect maximal groups of size>=2; avoid duplicate subgroups by connected components of sharing
        adj = {w: set() for w in elig}
        for s, ws in stem_map.items():
            if len(ws) < 2: continue
            wl = sorted(ws)
            for i, a in enumerate(wl):
                for b in wl[i+1:]:
                    adj[a].add(b); adj[b].add(a)
        seen = set()
        for w in elig:
            if w in seen: continue
            stack = [w]; comp = []; seen.add(w)
            while stack:
                x = stack.pop(); comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y); stack.append(y)
            if len(comp) < 2: continue
            counts = sorted(((cnt[x], x) for x in comp), reverse=True)
            top_c, top_w = counts[0]
            if len(counts) > 1 and counts[1][0] == top_c:
                continue
            if top_c < min_canon: continue
            targets = {x: cnt[x] for x in comp if x != top_w}
            for x in targets: target_to_canon[x] = top_w
            groups_out.append({"canonical": top_w, "canonical_count": top_c, "targets": targets, "component": sorted(comp)})
    return target_to_canon, groups_out

def apply_rare_to_parent(chunks, cfg):
    cnt = Counter(); surf = defaultdict(Counter)
    for ch in chunks:
        for m in WORD.finditer(ch["text"] or ""):
            w = m.group(0); lw = w.lower()
            cnt[lw] += 1; surf[lw][w] += 1
    t2c, groups = group_tokens(cnt, surf, cfg)
    fires = []
    new_texts = {}
    if not t2c:
        for ch in chunks: new_texts[ch["chunk_index"]] = ch["text"]
        return new_texts, fires, groups
    for ch in chunks:
        text = ch["text"] or ""
        out = []; last = 0; changed = False
        for m in WORD.finditer(text):
            w = m.group(0); lw = w.lower()
            if lw in t2c:
                rep = apply_case(w, t2c[lw])
                if rep != w:
                    out.append(text[last:m.start()]); out.append(rep); last = m.end(); changed = True
                    fires.append({"chunk_index": ch["chunk_index"], "old": w, "new": rep, "chunk_before": text[max(0,m.start()-35):m.end()+35]})
        out.append(text[last:])
        new_texts[ch["chunk_index"]] = "".join(out) if changed else text
    return new_texts, fires, groups

CONFIGS = {
    "rare_d1_len5_k3_maj": dict(mode="d1_pair", edit=1, min_len=5, k=3, k_canon=3, min_canon=2, same_first=False),
    "rare_d1_len5_k5_maj": dict(mode="d1_pair", edit=1, min_len=5, k=5, k_canon=5, min_canon=2, same_first=False),
    "rare_d1_len5_target_k3_canon_open_samefirst": dict(mode="d1_pair", edit=1, min_len=5, k=3, k_canon=None, min_canon=2, same_first=True),
    "rare_morph_len4_k8_maj": dict(mode="morph", min_len=4, k=8, k_canon=8, min_canon=2),
    "rare_comp_len4_k5_maj": dict(mode="component", edit=1, min_len=4, k=5, k_canon=5, min_canon=2),
    "ticker_comp_len3_k25_maj": dict(mode="component", edit=1, min_len=3, k=25, k_canon=25, min_canon=2, upper_only=True),
}

def run_e22_configs(configs=CONFIGS, score=True):
    rows, offline, rescue, parents = load_e22()
    sc = FastOfficialScorer(rows, parents)
    by = defaultdict(list)
    for r in rows: by[r["parent_id"]].append({"chunk_index": r["chunk_index"], "text": r.get("text") or ""})
    for pid in by: by[pid].sort(key=lambda x: x["chunk_index"])
    out = {}
    for name, cfg in configs.items():
        print("\n=====", name, cfg, flush=True)
        chunk_texts = {}
        all_fires = []
        all_groups = []
        for pid in sorted(by):
            new_texts, fires, groups = apply_rare_to_parent(by[pid], cfg)
            if fires:
                for ci, t in new_texts.items():
                    if t != next(x["text"] for x in by[pid] if x["chunk_index"] == ci):
                        chunk_texts[(pid, ci)] = t
                for f in fires: f["parent_id"] = pid
                all_fires.extend(fires)
                all_groups.extend([dict(g, parent_id=pid) for g in groups])
        print("fires", len(all_fires), "chunks changed", len(chunk_texts), "groups", len(all_groups), flush=True)
        for f in all_fires[:40]:
            print("   ", f["parent_id"], "c%s" % f["chunk_index"], f["old"], "->", f["new"], "|", f["chunk_before"])
        res = None
        if score:
            jm = sc.join_from_chunks(chunk_texts)
            res = sc.score_texts(jm, label=name)
            o = res["oasr_official"]; l = res["legacy_whisper_naive"]; fr = res["frost_wer"]
            base_o = sc.baseline["baseline"]["oasr_official"]; base_l = sc.baseline["baseline"]["legacy_whisper_naive"]
            print(f"  OASR pooled {100*o['pooled_wer']:.4f} (delta {100*(o['pooled_wer']-base_o['pooled_wer']):+.4f} pp) dw {100*o['duration_weighted_wer']:.4f} (delta {100*(o['duration_weighted_wer']-base_o['duration_weighted_wer']):+.4f} pp) edits {o['total_edits']}", flush=True)
            print(f"  legacy {100*l['pooled_wer']:.4f} (delta {100*(l['pooled_wer']-base_l['pooled_wer']):+.4f}) edits {l['edits']} | frost edits {fr['edits']}", flush=True)
            for p, bp in zip(res["per_parent"], sc.baseline["baseline"]["per_parent"]):
                if p["oasr_edits"] != bp["oasr_edits"] or p["legacy_whisper_edits"] != bp["legacy_whisper_edits"]:
                    print("    parent", p["parent_id"], "OASR", p["oasr_edits"], "-", bp["oasr_edits"], "=", p["oasr_edits"]-bp["oasr_edits"], "| legacy", p["legacy_whisper_edits"]-bp["legacy_whisper_edits"], flush=True)
        out[name] = {"config": cfg, "fires": all_fires, "groups": all_groups, "chunks_changed": len(chunk_texts), "result": res}
    return out, sc

if __name__ == "__main__":
    out, sc = run_e22_configs()
    # Libri fire check
    lib = load_libri()
    print("\n=== LIBRI FIRE CHECK ===")
    for name, cfg in CONFIGS.items():
        fires = []
        for r in lib:
            chunks = [{"chunk_index": 0, "text": r.get("text") or ""}]
            nt, fs, gs = apply_rare_to_parent(chunks, cfg)
            if fs:
                fires.extend([dict(f, id=r.get("id"), split=r.get("split")) for f in fs])
        print(name, "libri fires", len(fires))
        for f in fires[:8]:
            print("   ", f.get("id"), f["old"], "->", f["new"], "|", f["chunk_before"])
