#!/usr/bin/env python3
# Buggy optimizer: drops SORT instructions unconditionally (violating order!)
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    lines = f.readlines()
out = []
for ln in lines:
    if ln.strip().upper().startswith("SORT "):
        # Replace SORT d, ... with IOTA d, first_key_reg
        parts = ln.strip().split(",", 1)
        dest = parts[0].split()[1]
        kreg = parts[1].strip().split()[0]
        out.append(f"IOTA {dest}, {kreg}\n")
    else:
        out.append(ln)
sys.stdout.write("".join(out))
