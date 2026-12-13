#!/usr/bin/env python3
"""List every sounddevice device; flag likely headset/bluetooth mics."""
import sounddevice as sd

apis = sd.query_hostapis()
default_in = sd.default.device[0]
print(f"default input device index: {default_in}\n")
print(f"{'idx':>3}  {'in':>2} {'out':>3}  {'sr':>7}  hostapi            name")
for d in sd.query_devices():
    if d["max_input_channels"] <= 0 and d["max_output_channels"] <= 0:
        continue
    api = apis[d["hostapi"]]["name"]
    name = d["name"]
    low = name.lower()
    flag = ""
    if any(k in low for k in ("ptr", "headset", "hands", "bluetooth", "buds", "tws", "hfp", "headphone")):
        flag = "  <== HEADSET/BT CANDIDATE"
    if d["index"] == default_in:
        flag += "  <== DEFAULT INPUT"
    print(f"{d['index']:>3}  {d['max_input_channels']:>2} {d['max_output_channels']:>3}  {d['default_samplerate']:>7.0f}  {api:<18} {name}{flag}")
