import re, pathlib
p = pathlib.Path("analysis/outputs/c2_full.txt")
b = p.read_bytes()
t = b.decode("utf-16", errors="ignore") if b[:2] == b"\xff\xfe" else b.decode("utf-8", errors="ignore")
pat = re.compile(r"\(\s*(\d+)\s*,\s*'(\w+)'\s*,\s*(\d+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)")
rows = pat.findall(t)
print("parsed", len(rows))
import collections
acc = collections.defaultdict(list)
acc_m = collections.defaultdict(list)
nonempty = 0
for idx, rgb, nb, dg, dm in rows:
    nb = int(nb); dg = float(dg); dm = float(dm)
    if rgb != "minmax" and rgb != "legacy":
        continue
    # grid doubt: use dm for multibox
    if nb == 0:
        continue
    if rgb == "legacy":
        acc["legacy"].append(dm)
    else:
        acc_m["minmax"].append(dm)
    nonempty += 0
import numpy as np
for k in ("legacy",):
    print(k, len(acc[k]), round(float(np.mean(acc[k])), 4))
print("minmax", len(acc_m["minmax"]), round(float(np.mean(acc_m["minmax"])), 4))
print("gain", round(float(np.mean(acc_m["minmax"]) - np.mean(acc["legacy"])), 4))
print("wins", sum(1 for a, b in zip(acc["legacy"], acc_m["minmax"]) if b > a), "/", len(acc["legacy"]))
