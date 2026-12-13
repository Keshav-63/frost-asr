#!/usr/bin/env python3
"""Build JARGON v0 manifest (FROST_V2_SPEC §7.2, P0 scope).

Clip 1: testing_video_english (43.4 s tech review). Reference intentionally
null (needs human correction — labelled, never fabricated). Entity wrong
forms annotated from the measured v1 output.
Clips 2-11: first 10 Monsoon bench clips with their dataset references
(general Indian-English speech; used as regression/dev material, NOT tech
jargon — stated honestly in the manifest). Dev/test split by clip index.

Writes data/jargon/manifest.json (no audio committed; wav paths point at
VM locations for clips 2-11 and the /tmp extracted wav for clip 1).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
refs_path = Path.home() / "AppData/Local/Temp/opencode/monsoon_refs.json"
refs = {r["id"]: r["text"] for r in json.loads(refs_path.read_text(encoding="utf-8"))}
ids = sorted(refs)[:10]

clips = [{
    "id": "testing_video_english_001",
    "wav_vm": "/tmp/testing_video_english_16k.wav",
    "wav_local": "C:/Users/Keshav suthar/Downloads/testing_video_english.mp4 (extract: ffmpeg -ac 1 -ar 16000)",
    "duration_s": 43.4,
    "ref": None,
    "ref_status": "needs_human_correction",
    "split": "dev",
    "entities": [
        {"correct": "mini LED", "wrong_forms": ["mini ity", "miniality"]},
        {"correct": "UIs", "wrong_forms": ["U eyes"]},
        {"correct": "50-watt", "wrong_forms": ["fifty word"]},
        {"correct": "DDR", "wrong_forms": ["GBDI", "GBDR", "GVI", "GVDDR"]},
        {"correct": "MediaTek Pentonic", "wrong_forms": ["media te pentonic se", "pentonic seer", "pentonic sever"]},
        {"correct": "Loomio Vision Nine", "wrong_forms": ["Lomio", "Lumo", "loomo", "ummio", "Loumio", "Loummio"]},
    ],
}]
for i, cid in enumerate(ids):
    clips.append({
        "id": f"monsoon_{cid}",
        "wav_vm": f"/home/keshav/stt-research/data/bench/monsoon/{cid}.wav",
        "duration_s": None,
        "ref": refs[cid],
        "ref_status": "dataset_reference",
        "split": "dev" if i < 5 else "test",
        "entities": [],
    })

manifest = {
    "version": "jargon-v0",
    "notes": ("Clip 1 reference is null pending human correction (agent cannot listen); "
              "entity wrong_forms are from measured v1 output. Monsoon clips are general "
              "Indian-English regression material with dataset references, not tech jargon."),
    "clips": clips,
}
out = ROOT / "data" / "jargon" / "manifest.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"wrote {out} ({len(clips)} clips)")
