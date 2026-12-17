"""Profile one variant (or baseline) with ORT profiler: top ops/nodes + timing."""
import json, gc, time, sys, traceback, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import gopt_lib as G

OUT = G.GOPT / "profile_one.json"
LOG = G.GOPT / "profile_one.log"


def parse_profile(path):
    ev = json.loads(Path(path).read_text())
    # count Session "model_run" events for number of runs
    runs = sum(1 for e in ev if e.get("cat") == "Session" and e.get("name") in ("model_run", "SequentialExecutor::Execute"))
    sess_ev = [(e.get("name"), e.get("dur")) for e in ev if e.get("cat") == "Session"]
    node_tot = 0.0; by_op = defaultdict(float); by_grp = defaultdict(float); by_node = defaultdict(float)
    cats = defaultdict(float)
    for e in ev:
        if e.get("cat") == "Node":
            d = e.get("dur", 0) / 1000.0
            op = e.get("args", {}).get("op_name", "")
            nm = e.get("name", "")
            node_tot += d; by_op[op] += d
            g = re.sub(r"layers\.\d+", "layers.N", nm)
            g = re.sub(r"gopt/dw/\d+", "gopt/dw/N", g)
            g = re.sub(r"kvb/(slice_key|slice_value)_\d+", r"kvb/\1_N", g)
            g = re.sub(r"kvb/(k_full|v_full)_\d+", r"kvb/\1_N", g)
            by_grp[(op, g)] += d; by_node[nm] += d
        elif e.get("cat"):
            cats[e["cat"]] += e.get("dur", 0) / 1000.0
    return {"runs": runs, "session_events": sess_ev[:8], "cats_ms": {k: round(v, 2) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])},
            "node_ms": round(node_tot, 2), "by_op": sorted(((k, round(v, 2)) for k, v in by_op.items()), key=lambda x: -x[1])[:18],
            "top_grp": [(op, g, round(v, 2)) for (op, g), v in sorted(by_grp.items(), key=lambda kv: -kv[1])[:35]],
            "top_node": [(nm, round(v, 2)) for nm, v in sorted(by_node.items(), key=lambda kv: -kv[1])[:15]]}


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    transforms = [] if label == "baseline" else label.split("+")
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    rec = {"label": label, "transforms": transforms}
    lock = G.HeavyLock(); lock.acquire()
    try:
        import onnxruntime as ort
        conv, pk, pv = G.build_base_arrays()
        feed = G.make_feed(40, conv, pk, pv, past=128, seed=7)
        b, info = G.build_model_bytes(transforms)
        log(f"{label} built {info}")
        rec["info"] = info
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = True; so.enable_mem_pattern = True
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        prof_prefix = str(G.GOPT / f"prof_{label.replace(':', '_').replace('+', '_')}")
        so.enable_profiling = True; so.profile_file_prefix = prof_prefix
        t0 = time.perf_counter()
        sess = ort.InferenceSession(b, sess_options=so, providers=["CPUExecutionProvider"])
        rec["session_create_s"] = round(time.perf_counter() - t0, 2)
        del b; gc.collect()
        # add extra feeds if needed
        extra = {}
        vnames = [i.name for i in sess.get_inputs()]
        if "core_keep" in vnames: extra["core_keep"] = np.array(16, dtype=np.int64)
        if "linear_pos_0" in vnames:
            from frost.stream import stateful_encoder as se
            m = se.build_patched_model(lookahead_q=16, verbose=False, check=False)
            buf, params = G.extract_linpos_params(m); del m; gc.collect()
            pm = G.build_linpos_prefix_model(buf, params); del buf, params; gc.collect()
            cache = G.LinPosCache(pm.SerializeToString()); del pm; gc.collect()
            outs = cache.get(168)
            for k in range(24): extra[f"linear_pos_{k}"] = outs[k]
            rec["linpos_prefix_compute_ms"] = cache.compute_ms
            del cache; gc.collect()
        feed = dict(feed, **extra)
        for _ in range(2): outs = sess.run(None, feed)
        del outs; gc.collect()
        times = []
        for _ in range(n):
            t0 = time.perf_counter_ns(); outs = sess.run(None, feed); times.append((time.perf_counter_ns() - t0) / 1e6)
            del outs
        rec["times_ms"] = [round(x, 2) for x in times]
        rec["mean"] = round(float(np.mean(times)), 2); rec["median"] = round(float(np.median(times)), 2)
        prof_file = sess.end_profiling()
        rec["profile_file"] = str(prof_file)
        rec["profile"] = parse_profile(prof_file)
        log(f"{label}: mean {rec['mean']} med {rec['median']} runs {rec['profile']['runs']} node_ms {rec['profile']['node_ms']} session_events {rec['profile']['session_events'][:4]}")
        log("  by_op: " + ", ".join(f"{k}={v}" for k, v in rec["profile"]["by_op"][:12]))
        for op, g, v in rec["profile"]["top_grp"][:25]:
            log(f"    {v:8.2f} ms {op:22s} {g}")
        del sess; gc.collect()
    except Exception as e:
        rec["error"] = str(e); rec["trace"] = traceback.format_exc()[-1500:]
        log(f"FAILED {e}\n{rec['trace']}")
    finally:
        OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        lock.release()


if __name__ == "__main__":
    main()
