"""Build static-DQL encoder: replace all 223 DynamicQuantizeLinear with
QuantizeLinear(x, const_scale, const_zp) and export the original scale/zp
output names as initializers so consumers are unchanged. Temp only.
Usage: python build_static.py <calib.json> <out_dir>
"""
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

M = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
D = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\dql_static")


def main():
    calib = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = onnx.load(str(M / "encoder.int8.onnx"), load_external_data=False)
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
    print("value_info removed:", len(g.value_info) - len(kept), "kept", len(kept), flush=True)
    del g.value_info[:]
    g.value_info.extend(kept)
    # sanity: no duplicate initializer names
    names = [i.name for i in g.initializer]
    assert len(names) == len(set(names))
    onnx.checker.check_model(m)
    enc_out = out / "encoder.int8.onnx"
    onnx.save(m, str(enc_out))
    del m
    gc.collect()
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
                      "replaced": n_repl, "size_mb": round(enc_out.stat().st_size / 2**20, 1),
                      "elapsed_s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
