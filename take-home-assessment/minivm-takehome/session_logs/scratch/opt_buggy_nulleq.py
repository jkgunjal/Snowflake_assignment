#!/usr/bin/env python3
# Buggy optimizer: strips NULLEQ from joins
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    text = f.read()
text = text.replace(", NULLEQ", "").replace(",NULLEQ", "")
sys.stdout.write(text)
