#!/usr/bin/env python3
# Buggy optimizer: trusts stats.nulls == 0 as if it were not_null, dropping ISNULL/NVL checks
import sys, json
with open(sys.argv[1], "r", encoding="utf-8") as f:
    lines = f.readlines()
with open(sys.argv[2], "r", encoding="utf-8") as f:
    schema = json.load(f)
# Replace NVL d, a, b with GATHER/ADD-0 or IF-like? Simply replace ISNULL d, x -> FILL d, FALSE, x when x came from LOAD of col with stats.nulls==0
loaded = {}
out = []
for ln in lines:
    s = ln.strip()
    parts = [p.strip() for p in s.split(",")]
    op_first = parts[0].split() if parts else []
    if len(op_first) == 2 and op_first[0].upper() == "LOAD":
        t, c = parts[1].split(".")
        loaded[op_first[1]] = (t, c)
    if len(op_first) == 2 and op_first[0].upper() == "ISNULL" and len(parts) == 2:
        src = parts[1]
        if src in loaded:
            t, c = loaded[src]
            if schema[t]["stats"]["columns"][c]["nulls"] == 0:
                out.append(f"FILL {op_first[1]}, FALSE, {src}\n")
                continue
    out.append(ln)
sys.stdout.write("".join(out))
