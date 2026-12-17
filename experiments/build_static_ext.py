"""Build static-DQL encoder as a *tiny* patched ONNX whose weights are external
references (offset/length) into a hardlink of the original encoder.int8.onnx
(weights.bin, zero extra disk). Temp only.
Usage: python build_static_ext.py <calib.json> <out_dir>
"""
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

M = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
ORIG = M / "encoder.int8.onnx"


def read_varint(buf, i):
    shift = 0
    val = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7


def iter_fields(buf, start, end):
    i = start
    while i < end:
        key, i = read_varint(buf, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            val, i = read_varint(buf, i)
            yield fn, wt, val, None, None
        elif wt == 1:
            s = i; i += 8
            yield fn, wt, None, s, i
        elif wt == 2:
            ln, i = read_varint(buf, i)
            s = i; i += ln
            yield fn, wt, None, s, i
        elif wt == 5:
            s = i; i += 4
            yield fn, wt, None, s, i
        else:
            raise ValueError(f"wire type {wt} at {i}")


def scan_weight_spans(path):
    """name -> (abs_offset, length) of raw_data in the original model file."""
    data = path.read_bytes()
    spans = {}
    graph = None
    for fn, wt, val, s, e in iter_fields(data, 0, len(data)):
        if fn == 7 and wt == 2:
            graph = (s, e)
        elif fn == 1 and wt == 0:
            pass
    assert graph is not None
    n_init = 0
    n_raw = 0
    for fn, wt, val, s, e in iter_fields(data, graph[0], graph[1]):
        if fn != 5 or wt != 2:
            continue
        n_init += 1
        name = None
        raw = None
        for f2, w2, v2, s2, e2 in iter_fields(data, s, e):
            if f2 == 8 and w2 == 2:
                name = data[s2:e2].decode("utf-8")
            elif f2 == 9 and w2 == 2:
                raw = (s2, e2 - s2)
        if name is not None and raw is not None:
            assert name not in spans, name
            spans[name] = raw
            n_raw += 1
    print(f"original file: {n_init} initializers, {n_raw} with raw_data spans", flush=True)
    return spans


def main():
    calib = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    spans = scan_weight_spans(ORIG)
    m = onnx.load(str(ORIG), load_external_data=False)
    g = m.graph
    params = {p["name"]: p for p in calib["params"]}
    assert len(params) == 223
    init_names = {i.name for i in g.initializer}
    vi_remove = set()
    n_repl = 0
    new_nodes = []
    for n in g.node:
        if n.op_type == "DynamicQuantizeLinear":
            p = params.get(n.name)
            assert p is not None, n.name
            x, y, s, z = list(n.input)[0], list(n.output)[0], list(n.output)[1], list(n.output)[2]
            assert p["x"] == x and p["y"] == y, n.name
            assert s not in init_names and z not in init_names, (s, z)
            g.initializer.append(numpy_helper.from_array(np.array(p["scale"], dtype=np.float32), s))
            g.initializer.append(numpy_helper.from_array(np.array(p["zp"], dtype=np.uint8), z))
            init_names.add(s); init_names.add(z)
            vi_remove.add(s); vi_remove.add(z)
            new_nodes.append(onnx.helper.make_node(
                "QuantizeLinear", [x, s, z], [y], name=n.name))
            n_repl += 1
        else:
            new_nodes.append(n)
    assert n_repl == 223
    del g.node[:]
    g.node.extend(new_nodes)
    kept = [vi for vi in g.value_info if vi.name not in vi_remove]
    del g.value_info[:]
    g.value_info.extend(kept)
    names = [i.name for i in g.initializer]
    assert len(names) == len(set(names))

    # convert initializers that exist in the original file to external refs into weights.bin
    n_ext = 0
    n_embed = 0
    wb = out / "weights.bin"
    if wb.exists():
        wb.unlink()
    try:
        wb.hardlink_to(ORIG)
    except Exception:
        shutil.copyfile(ORIG, wb)
    for init in g.initializer:
        if init.name in spans and len(init.raw_data) > 0:
            off, ln = spans[init.name]
            assert ln == len(init.raw_data), (init.name, ln, len(init.raw_data))
            del init.external_data[:]
            for k, v in (("location", "weights.bin"), ("offset", str(off)), ("length", str(ln))):
                ent = init.external_data.add()
                ent.key = k
                ent.value = v
            init.data_location = TensorProto.EXTERNAL
            init.ClearField("raw_data")
            n_ext += 1
        else:
            # new scale/zp initializers (and any non-raw tensors)
            assert len(init.raw_data) < 1024, (init.name, len(init.raw_data))
            n_embed += 1
    print(f"externalized {n_ext} weights, embedded {n_embed}", flush=True)
    enc_out = out / "encoder.int8.onnx"
    onnx.save(m, str(enc_out))
    del m
    gc.collect()
    # NOTE: onnx.checker / onnx.load reject hardlinked external-data files
    # ("hardlink attack"); ORT (verified separately) loads the hardlink weights.bin
    # fine. Structural validity is checked by ORT session creation + parity test.
    for f in ("decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        dst = out / f
        if dst.exists():
            dst.unlink()
        src = M / f
        try:
            dst.hardlink_to(src)
        except Exception:
            shutil.copyfile(src, dst)
    print(json.dumps({"ok": True, "calib": str(sys.argv[1]), "out": str(enc_out),
                      "replaced": n_repl, "model_mb": round(enc_out.stat().st_size / 2**20, 2),
                      "weights_mb": round(wb.stat().st_size / 2**20, 1),
                      "elapsed_s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
