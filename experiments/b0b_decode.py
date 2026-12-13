#!/usr/bin/env python3
"""B0b decoder-stack measurement on whole-file EN logits (P2, dev stage).

Configs (dev-tuned, frozen for test):
  greedy            argmax collapse (A2 baseline on OUR frontend)
  beam              prefix beam, alpha=beta=0
  beam_lm_a{alpha}  prefix beam + LM shallow fusion
  greedy_ws_b{boost} greedy words + CTC word spotter (TECH_PACK)
Metrics: WER on monsoon dev clips (dataset refs), entity presence on clip1
(manifest wrong/correct forms), false accepts on dev (canonical emitted
where ref lacks it). Test stage (--stage test --alpha A --boost B) runs the
frozen chosen config only on monsoon test clips.

Run on VM (solo; check load first):
  PYTHONPATH=$HOME/frost-asr ~/stt-research/venv/bin/python \
    experiments/b0b_decode.py --stage dev --out results/b0b_devgrid.json
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

HOME = Path.home()
STT = HOME / "stt-research"
REPO = HOME / "frost-asr"
LM_CORPUS = [
    "docs/FROST_COMPLETE.md", "docs/FROST_V2_SPEC.md", "docs/FROST_V3_INNOVATIONS.md",
    "docs/CONTEXT_WINDOW.md", "docs/MODEL_RANKING.md", "docs/PHASE1_FALSIFICATION.md",
]

ENTITIES = [
    {"correct": "mini LED", "wrong_forms": ["mini ity", "miniality"]},
    {"correct": "UIs", "wrong_forms": ["U eyes"]},
    {"correct": "50-watt", "wrong_forms": ["fifty word"]},
    {"correct": "DDR", "wrong_forms": ["GBDI", "GBDR", "GVI", "GVDDR"]},
    {"correct": "MediaTek Pentonic", "wrong_forms": ["media te pentonic se", "pentonic sever"]},
    {"correct": "Loomio Vision Nine", "wrong_forms": ["Lumo", "Lomio"]},
]


def read_wav16(path):
    with wave.open(str(path), "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        idx = np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    return x


def entity_presence(text, entities):
    low = text.lower()
    return {e["correct"]: {"correct_present": e["correct"].lower() in low,
                            "wrong_present": [w for w in e["wrong_forms"] if w.lower() in low]}
            for e in entities}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], default="dev")
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--boost", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import sherpa_onnx  # noqa: F401  (ensure VM env; not used for decode here)
    import torch

    from frost.context_engine import _load_frontend_tensors
    from frost.decode.ctc_ws import greedy_word_spans, spot_hotwords
    from frost.decode.hotwords import TECH_PACK, hotword_paths
    from frost.decode.lm import NGramLM
    from frost.decode.prefix_beam import decode_prefix, prefix_beam_search
    from frost.nemo_conformer import mel_frontend
    from frost.wer import corpus_wer

    torch.set_num_threads(1)
    tokens_path = STT / "models/parismita-en/tokens.txt"
    tokens = [ln.split()[0] for ln in tokens_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    blank = len(tokens) - 1
    fb, win = _load_frontend_tensors(frontend_path=str(STT / "models/frontend_hi.pt"))
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(STT / "models/parismita-en/model.int8.onnx"), sess_options=so,
                                providers=["CPUExecutionProvider"])
    iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name

    corpus_texts = []
    for rel in LM_CORPUS:
        p = REPO / rel
        if p.exists():
            corpus_texts.append(p.read_text(encoding="utf-8", errors="replace"))
    lm = NGramLM.build(corpus_texts)
    paths = hotword_paths(TECH_PACK, tokens)
    print(f"[b0b] LM vocab={lm.vocab_size} hotword_paths={len(paths)}", flush=True)

    manifest = json.loads((REPO / "data/jargon/manifest.json").read_text(encoding="utf-8"))
    if args.stage == "dev":
        clips = [c for c in manifest["clips"] if c.get("split") == "dev"]
        configs = [("greedy", {}), ("beam", {"alpha": 0.0}),
                   ("beam_lm_a0.3", {"alpha": 0.3}), ("beam_lm_a0.7", {"alpha": 0.7}),
                   ("beam_lm_a1.0", {"alpha": 1.0}),
                   ("greedy_ws_b5", {"ws_boost": 5.0}), ("greedy_ws_b10", {"ws_boost": 10.0}),
                   ("greedy_ws_b20", {"ws_boost": 20.0})]
    else:
        clips = [c for c in manifest["clips"] if c.get("split") == "test"]
        configs = [("greedy", {}), ("chosen_beam_lm_ws",
                                     {"alpha": args.alpha, "ws_boost": args.boost})]

    results = {name: {"refs": [], "hyps": [], "clip1_entities": None, "false_accepts": 0,
                      "texts": {}} for name, _ in configs}
    for clip in clips:
        wav_path = clip.get("wav_vm") or clip.get("wav")
        x = read_wav16(wav_path)
        with torch.no_grad():
            mel = mel_frontend(torch.from_numpy(x), fb, win, normalize="per_feature")
        outs = sess.run(None, {iname: mel.numpy()[None].astype(np.float32),
                               lname: np.array([mel.shape[1]], dtype=np.int64)})
        logp = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
        # log-softmax normalize (graph emits log-probs; renormalize defensively)
        m = logp.max(axis=-1, keepdims=True)
        lp = logp - (m + np.log(np.exp(logp - m).sum(axis=-1, keepdims=True)))
        ids = lp.argmax(-1)
        gwords = greedy_word_spans(ids.tolist(), tokens, blank)
        greedy_text = " ".join(w["text"] for w in gwords)
        for name, cfg in configs:
            if name == "greedy":
                text = greedy_text
            elif "ws_boost" in cfg and "alpha" not in cfg:
                texts, acc = spot_hotwords(lp, gwords, paths, blank, boost=cfg["ws_boost"], margin=0.0)
                text = " ".join(texts)
            else:
                best, _ = prefix_beam_search(lp, tokens, blank, beam_width=16,
                                             alpha=cfg.get("alpha", 0.0), beta=0.0, lm=lm)
                text = decode_prefix(best, tokens)
                if "ws_boost" in cfg:
                    # spot on greedy spans, then keep beam text unless WS fired:
                    # (combined config: WS acceptance measured on greedy spans)
                    texts, acc = spot_hotwords(lp, gwords, paths, blank, boost=cfg["ws_boost"], margin=0.0)
                    if acc:
                        text = " ".join(texts)
            results[name]["texts"][clip["id"]] = text
            if clip.get("ref"):
                results[name]["refs"].append(clip["ref"])
                results[name]["hyps"].append(text)
                if "ws_boost" in cfg:
                    _, acc = spot_hotwords(lp, gwords, paths, blank, boost=cfg["ws_boost"], margin=0.0)
                    ref_low = clip["ref"].lower()
                    for a in acc:
                        if a["canonical"].lower() not in ref_low:
                            results[name]["false_accepts"] += 1
            if clip["id"].startswith("testing_video"):
                results[name]["clip1_entities"] = entity_presence(text, clip.get("entities") or ENTITIES)
        print(f"[b0b] {clip['id']} done", flush=True)

    summary = {}
    for name, r in results.items():
        summary[name] = {
            "wer": round(corpus_wer(r["refs"], r["hyps"]), 4) if r["refs"] else None,
            "n_ref_clips": len(r["refs"]),
            "false_accepts": r["false_accepts"],
            "clip1_entities": r["clip1_entities"],
            "clip1_text": r["texts"].get("testing_video_english_001", "")[:400],
        }
        print(f"[b0b] {name}: WER={summary[name]['wer']} FA={r['false_accepts']} "
              f"clip1_entities={r['clip1_entities']}", flush=True)

    payload = {"evidence_status": "MEASURED-LOCAL (VM solo ORT logits)",
               "stage": args.stage, "lm_corpus": LM_CORPUS,
               "lm_vocab": lm.vocab_size, "configs": [n for n, _ in configs],
               "summary": summary}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[b0b] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
