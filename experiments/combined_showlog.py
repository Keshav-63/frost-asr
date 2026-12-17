import re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
p = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
t = open(p, "rb").read().decode("utf-8", "replace").replace("\x00", "")
lines = []
for l in t.splitlines():
    l = re.sub(r"\x1b\[[0-9;]*m", "", l)
    if any(x in l for x in ("[W:onnxruntime", "Validate usage", ".pth", "Traceback", 'File "', "AttributeError",
                            "importlib", "Remainder", "Error processing", "site-packages")):
        continue
    if l.strip():
        lines.append(l[:300])
for l in lines[-n:]:
    print(l)
