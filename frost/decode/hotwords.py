"""Hotword packs and BPE piece-path tokenization for CTC word spotting.

Entries carry spelling/pronunciation variants because CTC-WS can only spot
token paths the acoustic model gives probability to (P0 rescuability showed
whole-word tokens usually don't exist in the EN 1024-BPE vocab — paths are
piece sequences). Tokenization is greedy longest-match over the model vocab
with ▁ word-start prefix, lowercase (EN vocab is lowercase BPE).
"""

from __future__ import annotations

TECH_PACK: list[dict] = [
    {"canonical": "LED", "variants": ["LED", "led", "L E D", "el-ee-dee"]},
    {"canonical": "mini LED", "variants": ["mini LED", "mini-LED", "miniled"]},
    {"canonical": "OLED", "variants": ["OLED", "oled"]},
    {"canonical": "QLED", "variants": ["QLED", "qled"]},
    {"canonical": "UI", "variants": ["UI", "U I", "yu ai"]},
    {"canonical": "UIs", "variants": ["UIs", "UI's", "U I s"]},
    {"canonical": "UX", "variants": ["UX", "U X"]},
    {"canonical": "DDR", "variants": ["DDR", "D D R"]},
    {"canonical": "eMMC", "variants": ["eMMC", "emmc"]},
    {"canonical": "HDMI", "variants": ["HDMI", "hdmi"]},
    {"canonical": "MediaTek Pentonic", "variants": ["MediaTek Pentonic", "mediatek pentonic", "media tech pentonic"]},
    {"canonical": "MediaTek", "variants": ["MediaTek", "mediatek", "media tech"]},
    {"canonical": "Pentonic", "variants": ["Pentonic", "pentonic", "pentonik"]},
    {"canonical": "watt", "variants": ["watt", "watts", "W"]},
    {"canonical": "Loomio", "variants": ["Loomio", "loomio", "lumio"]},
]


def tokenize_variant(text: str, tokens: list[str], token_to_id: dict[str, int]) -> list[int] | None:
    """Greedy longest-match tokenization of a (multi-word) variant.

    Returns token-id path or None if any piece is missing from vocab."""
    path: list[int] = []
    for word in text.split():
        s = "▁" + word.lower().strip("-")
        i = 0
        while i < len(s):
            found = None
            for j in range(len(s), i, -1):
                if s[i:j] in token_to_id:
                    found = s[i:j]
                    break
            if found is None:
                return None
            path.append(token_to_id[found])
            i += len(found)
    return path or None


def hotword_paths(pack: list[dict], tokens: list[str]) -> list[dict]:
    """[{canonical, path}] for every variant that tokenizes in this vocab."""
    token_to_id = {t: i for i, t in enumerate(tokens)}
    out = []
    for entry in pack:
        for variant in entry.get("variants", []):
            path = tokenize_variant(variant, tokens, token_to_id)
            if path:
                out.append({"canonical": entry["canonical"], "variant": variant, "path": path})
    return out
