#!/usr/bin/env python3
"""Faithful pure-Python reference implementation of MiniVM.

Implements MiniVM parsing, execution, type/range/constraint checking, and the
exact cycle cost model from docs/.
"""

from __future__ import annotations

import datetime
import json
import math
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

INT128_MIN = -(1 << 127)
INT128_MAX = (1 << 127) - 1
NUM_UNSCALED_MAX = (1 << 96) - 1
NUM_MAX_SCALE = 28
POW10 = [10 ** i for i in range(60)]
NUM_LIMIT_AT_SCALE = [10 ** (28 + s) for s in range(NUM_MAX_SCALE + 1)]

KEYWORDS = frozenset({
    "NULL", "TRUE", "FALSE", "ASC", "DESC", "NF", "NL", "NULLEQ"
})

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
INT_LIT_RE = re.compile(r"^-?[0-9]+$")
NUM_LIT_RE = re.compile(r"^-?[0-9]+\.[0-9]+$")
DATE_LIT_RE = re.compile(r"^#([0-9]{4})-([0-9]{2})-([0-9]{2})#$")
DATE_STR_RE = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})$")


class MiniVMError(Exception):
    """Runtime or validation error matching MiniVM error behavior."""


@dataclass(frozen=True)
class NumVal:
    """Exact 96-bit decimal matching MiniVM NUM semantics."""
    unscaled: int
    scale: int

    def __post_init__(self) -> None:
        if not (0 <= self.scale <= NUM_MAX_SCALE):
            raise MiniVMError("numeric overflow")
        if abs(self.unscaled) > NUM_UNSCALED_MAX:
            raise MiniVMError("numeric overflow")
        if abs(self.unscaled) >= NUM_LIMIT_AT_SCALE[self.scale]:
            raise MiniVMError("numeric overflow")

    def to_str(self) -> str:
        neg = self.unscaled < 0
        mag = -self.unscaled if neg else self.unscaled
        if self.scale == 0:
            s = str(mag)
        else:
            p = POW10[self.scale]
            whole = mag // p
            frac = mag % p
            s = f"{whole}.{frac:0{self.scale}d}"
        return ("-" + s) if neg and mag != 0 else s

    def to_float(self) -> float:
        return self.unscaled / POW10[self.scale]


@dataclass(frozen=True)
class DateVal:
    """Calendar date 0001-01-01 .. 9999-12-31."""
    ordinal: int  # Python datetime.date.toordinal()

    @staticmethod
    def from_ymd(y: int, m: int, d: int) -> "DateVal":
        if not (1 <= y <= 9999):
            raise MiniVMError("invalid date")
        try:
            dt = datetime.date(y, m, d)
        except ValueError as e:
            raise MiniVMError(f"invalid date: {e}") from e
        return DateVal(dt.toordinal())

    def to_date(self) -> datetime.date:
        return datetime.date.fromordinal(self.ordinal)

    def to_str(self) -> str:
        return self.to_date().isoformat()


# Tagged values:
# ('INT', int)
# ('NUM', NumVal)
# ('STR', str)
# ('DATE', DateVal)
# ('BOOL', bool)
# None represents NULL.
Val = Optional[Tuple[str, Any]]


def _round_div_half_even(num: int, den: int) -> int:
    """Round num / den to nearest integer, ties to even."""
    if den < 0:
        num = -num
        den = -den
    neg = num < 0
    anum = -num if neg else num
    q, r = divmod(anum, den)
    twice_r = r * 2
    if twice_r > den or (twice_r == den and (q & 1) == 1):
        q += 1
    return -q if neg else q


def _make_num_rounded(unscaled: int, scale: int) -> NumVal:
    """Round (unscaled, scale) half-to-even to the most digits after the point that fit."""
    while scale > NUM_MAX_SCALE:
        unscaled = _round_div_half_even(unscaled, 10)
        scale -= 1
    while scale > 0 and (
        abs(unscaled) > NUM_UNSCALED_MAX or abs(unscaled) >= NUM_LIMIT_AT_SCALE[scale]
    ):
        unscaled = _round_div_half_even(unscaled, 10)
        scale -= 1
    return NumVal(unscaled, scale)


def parse_num_str(s: str, drop_trailing_zeros: bool = True) -> NumVal:
    if not NUM_LIT_RE.match(s) and not INT_LIT_RE.match(s):
        raise MiniVMError(f"invalid NUM: {s}")
    neg = s.startswith("-")
    body = s[1:] if neg else s
    if "." in body:
        whole_s, frac_s = body.split(".", 1)
    else:
        whole_s, frac_s = body, ""
    if drop_trailing_zeros:
        while len(frac_s) > NUM_MAX_SCALE and frac_s.endswith("0"):
            frac_s = frac_s[:-1]
        if len(frac_s) > NUM_MAX_SCALE:
            raise MiniVMError(f"NUM precision exceeded: {s}")
        scale = len(frac_s)
        digits = whole_s + frac_s
        unscaled = int(digits)
        if neg:
            unscaled = -unscaled
        while scale > 0 and (
            abs(unscaled) > NUM_UNSCALED_MAX or abs(unscaled) >= NUM_LIMIT_AT_SCALE[scale]
        ):
            if unscaled % 10 != 0:
                raise MiniVMError(f"NUM not exact: {s}")
            unscaled //= 10
            scale -= 1
        return NumVal(unscaled, scale)
    else:
        if len(frac_s) > NUM_MAX_SCALE:
            raise MiniVMError(f"NUM precision exceeded: {s}")
        unscaled = int(whole_s + frac_s)
        if neg:
            unscaled = -unscaled
        return NumVal(unscaled, len(frac_s))


def check_int128(v: int) -> int:
    if v < INT128_MIN or v > INT128_MAX:
        raise MiniVMError("numeric overflow")
    return v


def int_to_num(v: int) -> NumVal:
    if abs(v) > NUM_UNSCALED_MAX:
        raise MiniVMError("numeric overflow")
    return NumVal(v, 0)


def compare_non_null(a: Tuple[str, Any], b: Tuple[str, Any]) -> int:
    ta, va = a
    tb, vb = b
    if ta == "INT" and tb == "INT":
        return -1 if va < vb else (1 if va > vb else 0)
    if ta in ("INT", "NUM") and tb in ("INT", "NUM"):
        if ta == "INT":
            u1, s1 = va, 0
        else:
            u1, s1 = va.unscaled, va.scale
        if tb == "INT":
            u2, s2 = vb, 0
        else:
            u2, s2 = vb.unscaled, vb.scale
        if s1 < s2:
            u1 *= POW10[s2 - s1]
        elif s2 < s1:
            u2 *= POW10[s1 - s2]
        return -1 if u1 < u2 else (1 if u1 > u2 else 0)
    if ta == "STR" and tb == "STR":
        ba = va.encode("utf-8")
        bb = vb.encode("utf-8")
        return -1 if ba < bb else (1 if ba > bb else 0)
    if ta == "DATE" and tb == "DATE":
        return -1 if va.ordinal < vb.ordinal else (1 if va.ordinal > vb.ordinal else 0)
    if ta == "BOOL" and tb == "BOOL":
        ia = 1 if va else 0
        ib = 1 if vb else 0
        return -1 if ia < ib else (1 if ia > ib else 0)
    raise MiniVMError(f"cannot compare {ta} with {tb}")


def canonical_key(v: Val) -> Any:
    """Hashable canonical key matching MiniVM equality/ordering."""
    if v is None:
        return ("NULL",)
    t, x = v
    if t == "INT":
        # Rational canonical form: numerator * 10^0 -> compare equal with NUM 1.00
        return ("N", x, 0)
    if t == "NUM":
        u, s = x.unscaled, x.scale
        if u == 0:
            return ("N", 0, 0)
        while s > 0 and u % 10 == 0:
            u //= 10
            s -= 1
        return ("N", u, s)
    if t == "STR":
        return ("STR", x)
    if t == "DATE":
        return ("DATE", x.ordinal)
    if t == "BOOL":
        return ("BOOL", x)
    raise MiniVMError(f"unsupported key type {t}")


def canonical_key_type(v: Val) -> Optional[str]:
    if v is None:
        return None
    t = v[0]
    return "NUM" if t in ("INT", "NUM") else t


def str_bytes(v: Val) -> int:
    if v is not None and v[0] == "STR":
        return len(v[1].encode("utf-8"))
    return 0


def val_to_json(v: Val) -> Any:
    if v is None:
        return None
    t, x = v
    if t == "INT":
        if -(1 << 63) <= x <= (1 << 63) - 1:
            return x
        return str(x)
    if t == "NUM":
        return x.to_str()
    if t == "STR":
        return x
    if t == "DATE":
        return x.to_str()
    if t == "BOOL":
        return x
    raise MiniVMError(f"bad value type {t}")


@dataclass
class Operand:
    kind: str  # 'reg', 'lit', 'col', 'sort_key', 'kw', 'int_lit'
    raw: str
    value: Any = None  # For lit: Val; for col: (table, col); for sort_key: (reg, desc, nf); for int_lit: int


@dataclass
class Instr:
    line_no: int
    op: str
    operands: List[Operand]


def _split_operands(rest: str, line_no: int) -> List[str]:
    """Split comma-separated operands respecting single-quoted string literals."""
    parts: List[str] = []
    cur: List[str] = []
    i = 0
    n = len(rest)
    in_str = False
    while i < n:
        ch = rest[i]
        if in_str:
            cur.append(ch)
            if ch == "'":
                if i + 1 < n and rest[i + 1] == "'":
                    cur.append("'")
                    i += 1
                else:
                    in_str = False
        else:
            if ch == "'":
                in_str = True
                cur.append(ch)
            elif ch == ",":
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        i += 1
    if in_str:
        raise MiniVMError(f"line {line_no}: unterminated string literal")
    parts.append("".join(cur).strip())
    return parts


def _strip_comment(line: str) -> str:
    """Strip ';' comment outside single-quoted strings."""
    in_str = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_str:
            if ch == "'":
                if i + 1 < n and line[i + 1] == "'":
                    i += 1
                else:
                    in_str = False
        else:
            if ch == "'":
                in_str = True
            elif ch == ";":
                return line[:i]
        i += 1
    return line


def parse_literal(tok: str) -> Optional[Val]:
    """Return Val if tok is a literal, or None if not a literal."""
    up = tok.upper()
    if up == "NULL":
        return None  # wait - distinguish None return vs NULL literal via helper
    raise NotImplementedError


def try_parse_literal(tok: str) -> Tuple[bool, Val]:
    up = tok.upper()
    if up == "NULL":
        return True, None
    if up == "TRUE":
        return True, ("BOOL", True)
    if up == "FALSE":
        return True, ("BOOL", False)
    if tok.startswith("'") and tok.endswith("'") and len(tok) >= 2:
        inner = tok[1:-1].replace("''", "'")
        return True, ("STR", inner)
    m = DATE_LIT_RE.match(tok)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return True, ("DATE", DateVal.from_ymd(y, mo, d))
    if INT_LIT_RE.match(tok):
        v = int(tok)
        check_int128(v)
        return True, ("INT", v)
    if NUM_LIT_RE.match(tok):
        return True, ("NUM", parse_num_str(tok, drop_trailing_zeros=True))
    return False, None


def is_valid_reg(tok: str) -> bool:
    return bool(IDENT_RE.match(tok)) and tok.upper() not in KEYWORDS


def parse_program(text: str) -> List[Instr]:
    lines = text.splitlines()
    instrs: List[Instr] = []
    for idx, raw_line in enumerate(lines, 1):
        code = _strip_comment(raw_line).strip()
        if not code:
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:[ \t]+(.*))?$", code)
        if not m:
            raise MiniVMError(f"line {idx}: syntax error")
        op = m.group(1).upper()
        rest = (m.group(2) or "").strip()
        if not rest:
            raise MiniVMError(f"line {idx}: {op}: missing operands")
        raw_ops = _split_operands(rest, idx)
        if any(p == "" for p in raw_ops):
            raise MiniVMError(f"line {idx}: {op}: empty operand")

        ops: List[Operand] = []
        if op in ("SORT", "TOPK"):
            # dest, [n,] key...
            if not is_valid_reg(raw_ops[0]):
                raise MiniVMError(f"line {idx}: {op}: invalid dest register {raw_ops[0]}")
            ops.append(Operand("reg", raw_ops[0], raw_ops[0]))
            start_k = 1
            if op == "TOPK":
                if len(raw_ops) < 3 or not re.match(r"^[0-9]+$", raw_ops[1]):
                    raise MiniVMError(f"line {idx}: TOPK: invalid count")
                ops.append(Operand("int_lit", raw_ops[1], int(raw_ops[1])))
                start_k = 2
            if len(raw_ops) <= start_k:
                raise MiniVMError(f"line {idx}: {op}: missing sort keys")
            for ktok in raw_ops[start_k:]:
                parts = ktok.split()
                if len(parts) != 3:
                    raise MiniVMError(f"line {idx}: {op}: invalid sort key '{ktok}'")
                reg_s, dir_s, null_s = parts[0], parts[1].upper(), parts[2].upper()
                if not is_valid_reg(reg_s) or dir_s not in ("ASC", "DESC") or null_s not in ("NF", "NL"):
                    raise MiniVMError(f"line {idx}: {op}: invalid sort key '{ktok}'")
                ops.append(Operand("sort_key", ktok, (reg_s, dir_s == "DESC", null_s == "NF")))
        elif op == "LOAD":
            if len(raw_ops) != 2 or not is_valid_reg(raw_ops[0]):
                raise MiniVMError(f"line {idx}: LOAD: bad operands")
            ops.append(Operand("reg", raw_ops[0], raw_ops[0]))
            if "." not in raw_ops[1]:
                raise MiniVMError(f"line {idx}: LOAD: expected table.column")
            tbl, col = raw_ops[1].split(".", 1)
            if not IDENT_RE.match(tbl) or not IDENT_RE.match(col):
                raise MiniVMError(f"line {idx}: LOAD: invalid table.column")
            ops.append(Operand("col", raw_ops[1], (tbl.lower(), col.lower())))
        else:
            for oi, tok in enumerate(raw_ops):
                if op in ("NLJOIN", "HJOIN") and oi == 4:
                    if tok.upper() != "NULLEQ":
                        raise MiniVMError(f"line {idx}: {op}: expected NULLEQ")
                    ops.append(Operand("kw", tok, "NULLEQ"))
                    continue
                if op in ("LEFT", "SLICE") and oi == 2:
                    if not re.match(r"^[0-9]+$", tok):
                        raise MiniVMError(f"line {idx}: {op}: expected non-negative integer")
                    ops.append(Operand("int_lit", tok, int(tok)))
                    continue
                if op == "SUBSTR" and oi in (2, 3):
                    if not re.match(r"^[0-9]+$", tok):
                        raise MiniVMError(f"line {idx}: SUBSTR: expected integer")
                    iv = int(tok)
                    if oi == 2 and iv < 1:
                        raise MiniVMError(f"line {idx}: SUBSTR: start must be >= 1")
                    ops.append(Operand("int_lit", tok, iv))
                    continue
                if op == "DATEADD" and oi == 2:
                    if not INT_LIT_RE.match(tok):
                        raise MiniVMError(f"line {idx}: DATEADD: expected integer literal")
                    ops.append(Operand("int_lit", tok, int(tok)))
                    continue
                is_lit, val = try_parse_literal(tok)
                if is_lit:
                    ops.append(Operand("lit", tok, val))
                elif is_valid_reg(tok):
                    ops.append(Operand("reg", tok, tok))
                else:
                    raise MiniVMError(f"line {idx}: {op}: invalid operand {tok}")
        instrs.append(Instr(idx, op, ops))
        if len(instrs) > 20000:
            raise MiniVMError("too many instructions")

    if not instrs or instrs[-1].op != "OUT":
        raise MiniVMError("last instruction must be OUT")
    for ins in instrs[:-1]:
        if ins.op == "OUT":
            raise MiniVMError(f"line {ins.line_no}: OUT must be the last instruction")
    return instrs


@dataclass
class Table:
    name: str
    col_names: List[str]
    col_types: Dict[str, str]
    cols: Dict[str, List[Val]]
    nrows: int
    key: Optional[List[str]]


def load_tables(data_obj: Dict[str, Any]) -> Dict[str, Table]:
    if not isinstance(data_obj, dict):
        raise MiniVMError("table set must be JSON object")
    tables: Dict[str, Table] = {}
    seen_tbl_lower: Dict[str, str] = {}
    allowed_keys = {"columns", "rows", "key", "not_null", "refs", "check", "sorted"}

    for tname, tobj in data_obj.items():
        if not IDENT_RE.match(tname):
            raise MiniVMError(f"invalid table name {tname}")
        tl = tname.lower()
        if tl in seen_tbl_lower:
            raise MiniVMError(f"duplicate table {tname}")
        seen_tbl_lower[tl] = tname
        if not isinstance(tobj, dict):
            raise MiniVMError(f"table {tname} must be object")
        extra = set(tobj.keys()) - allowed_keys
        if extra:
            raise MiniVMError(f"table {tname} unexpected keys: {extra}")
        cols_def = tobj.get("columns")
        if not isinstance(cols_def, list) or not cols_def:
            raise MiniVMError(f"table {tname} missing columns")
        col_names: List[str] = []
        col_types: Dict[str, str] = {}
        for cdef in cols_def:
            cname = cdef["name"]
            ctype = cdef["type"]
            if not IDENT_RE.match(cname) or ctype not in ("INT", "NUM", "STR", "DATE"):
                raise MiniVMError(f"invalid column {cname}")
            cl = cname.lower()
            if cl in col_types:
                raise MiniVMError(f"duplicate column {cname}")
            col_names.append(cl)
            col_types[cl] = ctype
        raw_rows = tobj.get("rows", [])
        if len(raw_rows) > 10000:
            raise MiniVMError(f"table {tname} exceeds 10000 rows")
        cols: Dict[str, List[Val]] = {c: [] for c in col_names}
        for row in raw_rows:
            if len(row) != len(col_names):
                raise MiniVMError(f"row width mismatch in {tname}")
            for c, raw_v in zip(col_names, row):
                if raw_v is None:
                    cols[c].append(None)
                else:
                    ct = col_types[c]
                    if ct == "INT":
                        if isinstance(raw_v, bool) or not isinstance(raw_v, int):
                            raise MiniVMError(f"expected INT in {tname}.{c}")
                        if raw_v < -(1 << 31) or raw_v > (1 << 31) - 1:
                            raise MiniVMError(f"INT out of 32-bit range in {tname}.{c}")
                        cols[c].append(("INT", raw_v))
                    elif ct == "NUM":
                        if isinstance(raw_v, bool):
                            raise MiniVMError(f"expected NUM in {tname}.{c}")
                        if isinstance(raw_v, (int, float)):
                            s = repr(raw_v)
                            if "e" in s or "E" in s:
                                raise MiniVMError(f"invalid NUM in {tname}.{c}")
                            cols[c].append(("NUM", parse_num_str(s, drop_trailing_zeros=True)))
                        elif isinstance(raw_v, str):
                            cols[c].append(("NUM", parse_num_str(raw_v, drop_trailing_zeros=True)))
                        else:
                            raise MiniVMError(f"expected NUM in {tname}.{c}")
                    elif ct == "STR":
                        if not isinstance(raw_v, str):
                            raise MiniVMError(f"expected STR in {tname}.{c}")
                        cols[c].append(("STR", raw_v))
                    elif ct == "DATE":
                        if not isinstance(raw_v, str):
                            raise MiniVMError(f"expected DATE in {tname}.{c}")
                        m = DATE_STR_RE.match(raw_v)
                        if not m:
                            raise MiniVMError(f"invalid DATE in {tname}.{c}")
                        cols[c].append(("DATE", DateVal.from_ymd(int(m.group(1)), int(m.group(2)), int(m.group(3)))))

        key_cols = None
        if "key" in tobj:
            key_cols = [c.lower() for c in tobj["key"]]
            if len(key_cols) != len(set(key_cols)) or any(c not in col_types for c in key_cols):
                raise MiniVMError(f"invalid key in {tname}")
            seen_keys = set()
            for r in range(len(raw_rows)):
                k = []
                for c in key_cols:
                    v = cols[c][r]
                    if v is None:
                        raise MiniVMError(f"NULL in key {tname}.{c}")
                    k.append(canonical_key(v))
                kt = tuple(k)
                if kt in seen_keys:
                    raise MiniVMError(f"duplicate key in {tname}")
                seen_keys.add(kt)

        if "not_null" in tobj:
            nn_cols = [c.lower() for c in tobj["not_null"]]
            if len(nn_cols) != len(set(nn_cols)) or any(c not in col_types for c in nn_cols):
                raise MiniVMError(f"invalid not_null in {tname}")
            for c in nn_cols:
                if any(v is None for v in cols[c]):
                    raise MiniVMError(f"NULL in not_null {tname}.{c}")

        if "check" in tobj:
            for cname, bounds in tobj["check"].items():
                cl = cname.lower()
                if cl not in col_types:
                    raise MiniVMError(f"invalid check column {tname}.{cname}")
                ct = col_types[cl]
                if ct not in ("INT", "NUM", "DATE"):
                    raise MiniVMError(f"check not allowed on {ct}")
                lo_raw, hi_raw = bounds
                lo_val = _parse_bound(lo_raw, ct) if lo_raw is not None else None
                hi_val = _parse_bound(hi_raw, ct) if hi_raw is not None else None
                for v in cols[cl]:
                    if v is None:
                        continue
                    if lo_val is not None and compare_non_null(v, lo_val) < 0:
                        raise MiniVMError(f"check failed on {tname}.{cl}")
                    if hi_val is not None and compare_non_null(v, hi_val) > 0:
                        raise MiniVMError(f"check failed on {tname}.{cl}")

        if "sorted" in tobj:
            scols = [c.lower() for c in tobj["sorted"]]
            if len(scols) != len(set(scols)) or any(c not in col_types for c in scols):
                raise MiniVMError(f"invalid sorted in {tname}")
            for r in range(1, len(raw_rows)):
                prev_r = r - 1
                for c in scols:
                    a = cols[c][prev_r]
                    b = cols[c][r]
                    if a is None and b is None:
                        continue
                    if a is None:
                        break
                    if b is None:
                        raise MiniVMError(f"sorted constraint violated in {tname}")
                    cmp = compare_non_null(a, b)
                    if cmp < 0:
                        break
                    if cmp > 0:
                        raise MiniVMError(f"sorted constraint violated in {tname}")

        tables[tl] = Table(tl, col_names, col_types, cols, len(raw_rows), key_cols)

    # Check refs after all tables loaded
    for tname, tobj in data_obj.items():
        if "refs" not in tobj:
            continue
        tl = tname.lower()
        t = tables[tl]
        for cname, target in tobj["refs"].items():
            cl = cname.lower()
            if cl not in t.col_types:
                raise MiniVMError(f"invalid refs column {tname}.{cname}")
            rtbl, rcol = target.split(".", 1)
            rtl, rcl = rtbl.lower(), rcol.lower()
            if rtl not in tables:
                raise MiniVMError(f"refs unknown table {rtbl}")
            rt = tables[rtl]
            if rt.key != [rcl]:
                raise MiniVMError(f"refs target must be single-column key {target}")
            lt = t.col_types[cl]
            rt_t = rt.col_types[rcl]
            if lt != rt_t and not ({lt, rt_t} == {"INT", "NUM"}):
                raise MiniVMError(f"refs type mismatch {tname}.{cl} -> {target}")
            valid = {canonical_key(v) for v in rt.cols[rcl]}
            for v in t.cols[cl]:
                if v is not None and canonical_key(v) not in valid:
                    raise MiniVMError(f"refs violation {tname}.{cl} -> {target}")

    return tables


def _parse_bound(raw_v: Any, ct: str) -> Val:
    if ct == "INT":
        if isinstance(raw_v, int) and not isinstance(raw_v, bool):
            return ("INT", raw_v)
        if isinstance(raw_v, str) and INT_LIT_RE.match(raw_v):
            return ("INT", int(raw_v))
    if ct in ("INT", "NUM"):
        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool):
            return ("NUM", parse_num_str(repr(raw_v)))
        if isinstance(raw_v, str):
            if INT_LIT_RE.match(raw_v):
                return ("INT", int(raw_v))
            return ("NUM", parse_num_str(raw_v))
    if ct == "DATE":
        m = DATE_STR_RE.match(raw_v)
        if m:
            return ("DATE", DateVal.from_ymd(int(m.group(1)), int(m.group(2)), int(m.group(3))))
    raise MiniVMError(f"invalid check bound {raw_v} for {ct}")


@dataclass
class GroupSet:
    row_groups: List[int]
    groups: List[List[int]]
    nrows: int


def _compare_rows(
    i: int, j: int, key_specs: List[Tuple[List[Val], bool, bool]]
) -> Tuple[int, int]:
    """Compare row i and row j on key_specs, returning (cmp, comparison_cost)."""
    cost = 0
    for col, desc, nf in key_specs:
        a = col[i]
        b = col[j]
        cost += 2
        if a is not None and b is not None and a[0] == "STR" and b[0] == "STR":
            cost += min(len(a[1].encode("utf-8")), len(b[1].encode("utf-8")))
        if a is None and b is None:
            continue
        if a is None:
            return (-1 if nf else 1), cost
        if b is None:
            return (1 if nf else -1), cost
        cmp = compare_non_null(a, b)
        if cmp != 0:
            return (-cmp if desc else cmp), cost
    return 0, cost


def _merge_sort(indices: List[int], key_specs: List[Tuple[List[Val], bool, bool]]) -> Tuple[List[int], int]:
    n = len(indices)
    if n <= 1:
        return indices, 0
    mid = n // 2
    left, cl = _merge_sort(indices[:mid], key_specs)
    right, cr = _merge_sort(indices[mid:], key_specs)
    cost = cl + cr
    out: List[int] = []
    i = j = 0
    nl, nr = len(left), len(right)
    while i < nl and j < nr:
        cmp, c = _compare_rows(left[i], right[j], key_specs)
        cost += c
        if cmp <= 0:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    if i < nl:
        out.extend(left[i:])
    if j < nr:
        out.extend(right[j:])
    return out, cost


def run_program(program_text: str, data_obj: Dict[str, Any]) -> Dict[str, Any]:
    instrs = parse_program(program_text)
    tables = load_tables(data_obj)

    regs: Dict[str, Union[List[Val], GroupSet]] = {}
    cycles = 0

    def get_col(op: Operand, line_no: int) -> List[Val]:
        if op.kind != "reg":
            raise MiniVMError(f"line {line_no}: expected register")
        v = regs.get(op.value)
        if v is None:
            raise MiniVMError(f"line {line_no}: unset register {op.value}")
        if isinstance(v, GroupSet):
            raise MiniVMError(f"line {line_no}: expected column, got group set")
        return v

    def get_gs(op: Operand, line_no: int) -> GroupSet:
        if op.kind != "reg":
            raise MiniVMError(f"line {line_no}: expected register")
        v = regs.get(op.value)
        if v is None:
            raise MiniVMError(f"line {line_no}: unset register {op.value}")
        if not isinstance(v, GroupSet):
            raise MiniVMError(f"line {line_no}: expected group set, got column")
        return v

    def resolve_elem_ops(ops: Sequence[Operand], line_no: int) -> Tuple[int, List[Tuple[bool, Any]]]:
        """Returns (nrows, [(is_lit, col_or_val), ...])."""
        nrows: Optional[int] = None
        resolved: List[Tuple[bool, Any]] = []
        for o in ops:
            if o.kind == "lit":
                resolved.append((True, o.value))
            elif o.kind == "reg":
                col = get_col(o, line_no)
                if nrows is None:
                    nrows = len(col)
                elif len(col) != nrows:
                    raise MiniVMError(f"line {line_no}: column length mismatch")
                resolved.append((False, col))
            else:
                raise MiniVMError(f"line {line_no}: bad element-wise operand")
        if nrows is None:
            raise MiniVMError(f"line {line_no}: at least one operand must be a register")
        return nrows, resolved

    for ins in instrs:
        op = ins.op
        ln = ins.line_no
        ops = ins.operands
        cycles += 4

        if op == "LOAD":
            dest = ops[0].value
            tbl, col = ops[1].value
            if tbl not in tables or col not in tables[tbl].cols:
                raise MiniVMError(f"line {ln}: unknown column {ops[1].raw}")
            res = list(tables[tbl].cols[col])
            regs[dest] = res
            cycles += len(res)

        elif op == "FILL":
            if len(ops) != 3 or ops[0].kind != "reg" or ops[1].kind != "lit":
                raise MiniVMError(f"line {ln}: FILL bad operands")
            s = get_col(ops[2], ln)
            res = [ops[1].value] * len(s)
            regs[ops[0].value] = res
            cycles += len(res)

        elif op == "IOTA":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: IOTA bad operands")
            s = get_col(ops[1], ln)
            res = [("INT", i) for i in range(len(s))]
            regs[ops[0].value] = res
            cycles += len(res)

        elif op == "IDX":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: IDX bad operands")
            s = get_col(ops[1], ln)
            res: List[Val] = []
            for idx_i, v in enumerate(s):
                if v is not None:
                    if v[0] != "BOOL":
                        raise MiniVMError(f"line {ln}: IDX expected BOOL")
                    if v[1]:
                        res.append(("INT", idx_i))
            regs[ops[0].value] = res
            cycles += len(s)

        elif op == "GATHER":
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: GATHER bad operands")
            s = get_col(ops[1], ln)
            i_col = get_col(ops[2], ln)
            slen = len(s)
            res = []
            for iv in i_col:
                if iv is None or iv[0] != "INT":
                    raise MiniVMError(f"line {ln}: GATHER bad index")
                pos = iv[1]
                if pos < 0 or pos >= slen:
                    raise MiniVMError(f"line {ln}: GATHER index out of range")
                res.append(s[pos])
            regs[ops[0].value] = res
            cycles += len(res)

        elif op == "SLICE":
            if len(ops) != 3 or ops[0].kind != "reg" or ops[2].kind != "int_lit":
                raise MiniVMError(f"line {ln}: SLICE bad operands")
            s = get_col(ops[1], ln)
            n = ops[2].value
            res = s[:n]
            regs[ops[0].value] = res
            cycles += len(res)

        elif op == "OUT":
            cols = [get_col(o, ln) for o in ops]
            nrows = len(cols[0])
            for c in cols[1:]:
                if len(c) != nrows:
                    raise MiniVMError(f"line {ln}: OUT column length mismatch")
            rows = [[val_to_json(c[r]) for c in cols] for r in range(nrows)]
            return {"ncols": len(cols), "rows": rows, "cycles": cycles}

        elif op in ("ADD", "SUB", "MUL"):
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: {op} bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                if a is None or b is None:
                    res.append(None)
                    continue
                ta, va = a
                tb, vb = b
                if ta not in ("INT", "NUM") or tb not in ("INT", "NUM"):
                    raise MiniVMError(f"line {ln}: {op}: expected numbers")
                if ta == "INT" and tb == "INT":
                    if op == "ADD":
                        out_i = va + vb
                    elif op == "SUB":
                        out_i = va - vb
                    else:
                        out_i = va * vb
                    res.append(("INT", check_int128(out_i)))
                else:
                    na = int_to_num(va) if ta == "INT" else va
                    nb = int_to_num(vb) if tb == "INT" else vb
                    u1, s1 = na.unscaled, na.scale
                    u2, s2 = nb.unscaled, nb.scale
                    if op in ("ADD", "SUB"):
                        if s1 < s2:
                            u1 *= POW10[s2 - s1]
                            s = s2
                        elif s2 < s1:
                            u2 *= POW10[s1 - s2]
                            s = s1
                        else:
                            s = s1
                        u = u1 + u2 if op == "ADD" else u1 - u2
                        res.append(("NUM", _make_num_rounded(u, s)))
                    else:
                        res.append(("NUM", _make_num_rounded(u1 * u2, s1 + s2)))
            regs[ops[0].value] = res
            cycles += nrows

        elif op == "DIV":
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: DIV bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                if a is None or b is None:
                    res.append(None)
                    continue
                ta, va = a
                tb, vb = b
                if ta not in ("INT", "NUM") or tb not in ("INT", "NUM"):
                    raise MiniVMError(f"line {ln}: DIV: expected numbers")
                na = int_to_num(va) if ta == "INT" else va
                nb = int_to_num(vb) if tb == "INT" else vb
                if nb.unscaled == 0:
                    raise MiniVMError(f"line {ln}: division by zero")
                # Compute na / nb at highest scale s in 0..28 that fits
                num_base = na.unscaled * POW10[nb.scale]
                den_base = nb.unscaled * POW10[na.scale]
                found: Optional[NumVal] = None
                # Start with largest scale s=28 down to 0
                for s in range(NUM_MAX_SCALE, -1, -1):
                    q = _round_div_half_even(num_base * POW10[s], den_base)
                    if abs(q) <= NUM_UNSCALED_MAX and abs(q) < NUM_LIMIT_AT_SCALE[s]:
                        found = NumVal(q, s)
                        break
                if found is None:
                    raise MiniVMError(f"line {ln}: numeric overflow")
                res.append(("NUM", found))
            regs[ops[0].value] = res
            cycles += 6 * nrows

        elif op in ("IDIV", "MOD"):
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: {op} bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                if a is None or b is None:
                    res.append(None)
                    continue
                if a[0] != "INT" or b[0] != "INT":
                    raise MiniVMError(f"line {ln}: {op}: expected INT")
                va, vb = a[1], b[1]
                if vb == 0:
                    raise MiniVMError(f"line {ln}: division by zero")
                q = abs(va) // abs(vb)
                if (va < 0) ^ (vb < 0):
                    q = -q
                if op == "IDIV":
                    res.append(("INT", check_int128(q)))
                else:
                    res.append(("INT", va - q * vb))
            regs[ops[0].value] = res
            cycles += 6 * nrows

        elif op == "NEG":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: NEG bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa) = r_ops[0]
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                elif a[0] == "INT":
                    res.append(("INT", check_int128(-a[1])))
                elif a[0] == "NUM":
                    res.append(("NUM", NumVal(-a[1].unscaled, a[1].scale)))
                else:
                    raise MiniVMError(f"line {ln}: NEG expected number")
            regs[ops[0].value] = res
            cycles += nrows

        elif op == "WRAP":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: WRAP bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa) = r_ops[0]
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                elif a[0] == "INT":
                    w = a[1] & 0xFFFFFFFF
                    if w >= 0x80000000:
                        w -= 0x100000000
                    res.append(("INT", w))
                else:
                    raise MiniVMError(f"line {ln}: WRAP expected INT")
            regs[ops[0].value] = res
            cycles += nrows

        elif op == "TRUNC":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: TRUNC bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa) = r_ops[0]
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                elif a[0] == "INT":
                    res.append(a)
                elif a[0] == "NUM":
                    nv = a[1]
                    p = POW10[nv.scale]
                    q = abs(nv.unscaled) // p
                    if nv.unscaled < 0:
                        q = -q
                    res.append(("INT", q))
                else:
                    raise MiniVMError(f"line {ln}: TRUNC expected number")
            regs[ops[0].value] = res
            cycles += 2 * nrows

        elif op in ("EQ", "NE", "LT", "LE", "GT", "GE"):
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: {op} bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            extra = 0
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                extra += 1 + min(str_bytes(a), str_bytes(b))
                if a is None or b is None:
                    res.append(None)
                    continue
                cmp = compare_non_null(a, b)
                if op == "EQ":
                    ok = cmp == 0
                elif op == "NE":
                    ok = cmp != 0
                elif op == "LT":
                    ok = cmp < 0
                elif op == "LE":
                    ok = cmp <= 0
                elif op == "GT":
                    ok = cmp > 0
                else:
                    ok = cmp >= 0
                res.append(("BOOL", ok))
            regs[ops[0].value] = res
            cycles += extra

        elif op == "IS":
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: IS bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            extra = 0
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                extra += 1 + min(str_bytes(a), str_bytes(b))
                if a is None and b is None:
                    res.append(("BOOL", True))
                elif a is None or b is None:
                    res.append(("BOOL", False))
                else:
                    res.append(("BOOL", compare_non_null(a, b) == 0))
            regs[ops[0].value] = res
            cycles += extra

        elif op in ("AND", "OR"):
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: {op} bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                if a is not None and a[0] != "BOOL":
                    raise MiniVMError(f"line {ln}: {op} expected BOOL")
                if b is not None and b[0] != "BOOL":
                    raise MiniVMError(f"line {ln}: {op} expected BOOL")
                if op == "AND":
                    if (a is not None and not a[1]) or (b is not None and not b[1]):
                        res.append(("BOOL", False))
                    elif a is None or b is None:
                        res.append(None)
                    else:
                        res.append(("BOOL", True))
                else:
                    if (a is not None and a[1]) or (b is not None and b[1]):
                        res.append(("BOOL", True))
                    elif a is None or b is None:
                        res.append(None)
                    else:
                        res.append(("BOOL", False))
            regs[ops[0].value] = res
            cycles += nrows

        elif op == "NOT":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: NOT bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa) = r_ops[0]
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                elif a[0] == "BOOL":
                    res.append(("BOOL", not a[1]))
                else:
                    raise MiniVMError(f"line {ln}: NOT expected BOOL")
            regs[ops[0].value] = res
            cycles += nrows

        elif op == "ISNULL":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: ISNULL bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa) = r_ops[0]
            res = [("BOOL", (oa if la else oa[r]) is None) for r in range(nrows)]
            regs[ops[0].value] = res
            cycles += nrows

        elif op == "NVL":
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: NVL bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                res.append(b if a is None else a)
            regs[ops[0].value] = res
            cycles += nrows

        elif op == "IF":
            if len(ops) != 4 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: IF bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (lc, oc), (la, oa), (lb, ob) = r_ops
            res = []
            for r in range(nrows):
                c = oc if lc else oc[r]
                if c is not None and c[0] != "BOOL":
                    raise MiniVMError(f"line {ln}: IF condition expected BOOL")
                if c is not None and c[1]:
                    res.append(oa if la else oa[r])
                else:
                    res.append(ob if lb else ob[r])
            regs[ops[0].value] = res
            cycles += nrows

        elif op == "NULLIF":
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: NULLIF bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                if a is None and b is None:
                    res.append(None)
                elif a is None or b is None:
                    res.append(a)
                else:
                    res.append(None if compare_non_null(a, b) == 0 else a)
            regs[ops[0].value] = res
            cycles += nrows

        elif op == "NULLIFE":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: NULLIFE bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa) = r_ops[0]
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                elif a[0] == "STR":
                    res.append(None if a[1] == "" else a)
                else:
                    raise MiniVMError(f"line {ln}: NULLIFE expected STR")
            regs[ops[0].value] = res
            cycles += nrows

        elif op in ("UPPER", "RTRIM", "TRIM"):
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: {op} bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa) = r_ops[0]
            res = []
            extra = 0
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                    extra += 1
                    continue
                if a[0] != "STR":
                    raise MiniVMError(f"line {ln}: {op} expected STR")
                s_in = a[1]
                if op == "UPPER":
                    s_out = s_in.upper()
                elif op == "RTRIM":
                    s_out = s_in.rstrip(" ")
                else:
                    s_out = s_in.strip(" ")
                out_v = ("STR", s_out)
                res.append(out_v)
                extra += 1 + len(s_in.encode("utf-8")) + len(s_out.encode("utf-8"))
            regs[ops[0].value] = res
            cycles += extra

        elif op == "LEFT":
            if len(ops) != 3 or ops[0].kind != "reg" or ops[2].kind != "int_lit":
                raise MiniVMError(f"line {ln}: LEFT bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:2], ln)
            (la, oa) = r_ops[0]
            n = ops[2].value
            res = []
            extra = 0
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                    extra += 1
                    continue
                if a[0] != "STR":
                    raise MiniVMError(f"line {ln}: LEFT expected STR")
                s_in = a[1]
                s_out = s_in[:n]
                res.append(("STR", s_out))
                extra += 1 + len(s_in.encode("utf-8")) + len(s_out.encode("utf-8"))
            regs[ops[0].value] = res
            cycles += extra

        elif op == "SUBSTR":
            if len(ops) != 4 or ops[0].kind != "reg" or ops[2].kind != "int_lit" or ops[3].kind != "int_lit":
                raise MiniVMError(f"line {ln}: SUBSTR bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:2], ln)
            (la, oa) = r_ops[0]
            start = ops[2].value - 1
            slen = ops[3].value
            res = []
            extra = 0
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                    extra += 1
                    continue
                if a[0] != "STR":
                    raise MiniVMError(f"line {ln}: SUBSTR expected STR")
                s_in = a[1]
                s_out = s_in[start : start + slen]
                res.append(("STR", s_out))
                extra += 1 + len(s_in.encode("utf-8")) + len(s_out.encode("utf-8"))
            regs[ops[0].value] = res
            cycles += extra

        elif op == "LEN":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: LEN bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa) = r_ops[0]
            res = []
            extra = 0
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                    extra += 1
                    continue
                if a[0] != "STR":
                    raise MiniVMError(f"line {ln}: LEN expected STR")
                res.append(("INT", len(a[1])))
                extra += 1 + len(a[1].encode("utf-8"))
            regs[ops[0].value] = res
            cycles += extra

        elif op == "CAT":
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: CAT bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            extra = 0
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                extra += 1 + str_bytes(a) + str_bytes(b)
                if a is None or b is None:
                    res.append(None)
                    continue
                if a[0] != "STR" or b[0] != "STR":
                    raise MiniVMError(f"line {ln}: CAT expected STR")
                s_out = a[1] + b[1]
                res.append(("STR", s_out))
                extra += len(s_out.encode("utf-8"))
            regs[ops[0].value] = res
            cycles += extra

        elif op in ("YEAR", "MONTH", "DAY", "DOW"):
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: {op} bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa) = r_ops[0]
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                    continue
                if a[0] != "DATE":
                    raise MiniVMError(f"line {ln}: {op} expected DATE")
                dt = a[1].to_date()
                if op == "YEAR":
                    res.append(("INT", dt.year))
                elif op == "MONTH":
                    res.append(("INT", dt.month))
                elif op == "DAY":
                    res.append(("INT", dt.day))
                else:
                    res.append(("INT", dt.isoweekday()))
            regs[ops[0].value] = res
            cycles += 2 * nrows

        elif op == "DATEADD":
            if len(ops) != 3 or ops[0].kind != "reg" or ops[2].kind != "int_lit":
                raise MiniVMError(f"line {ln}: DATEADD bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:2], ln)
            (la, oa) = r_ops[0]
            days = ops[2].value
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                if a is None:
                    res.append(None)
                    continue
                if a[0] != "DATE":
                    raise MiniVMError(f"line {ln}: DATEADD expected DATE")
                new_ord = a[1].ordinal + days
                if new_ord < 1 or new_ord > 3652059:  # 0001-01-01 .. 9999-12-31
                    raise MiniVMError(f"line {ln}: DATEADD out of range")
                res.append(("DATE", DateVal(new_ord)))
            regs[ops[0].value] = res
            cycles += 2 * nrows

        elif op == "DATEDIFF":
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: DATEDIFF bad operands")
            nrows, r_ops = resolve_elem_ops(ops[1:], ln)
            (la, oa), (lb, ob) = r_ops
            res = []
            for r in range(nrows):
                a = oa if la else oa[r]
                b = ob if lb else ob[r]
                if a is None or b is None:
                    res.append(None)
                    continue
                if a[0] != "DATE" or b[0] != "DATE":
                    raise MiniVMError(f"line {ln}: DATEDIFF expected DATE")
                res.append(("INT", a[1].ordinal - b[1].ordinal))
            regs[ops[0].value] = res
            cycles += 2 * nrows

        elif op == "SORT":
            dest = ops[0].value
            key_specs: List[Tuple[List[Val], bool, bool]] = []
            nrows_sort: Optional[int] = None
            for ko in ops[1:]:
                rname, desc, nf = ko.value
                col = regs.get(rname)
                if col is None or isinstance(col, GroupSet):
                    raise MiniVMError(f"line {ln}: SORT invalid key reg {rname}")
                if nrows_sort is None:
                    nrows_sort = len(col)
                elif len(col) != nrows_sort:
                    raise MiniVMError(f"line {ln}: SORT key length mismatch")
                key_specs.append((col, desc, nf))
            assert nrows_sort is not None
            sorted_idx, cmp_cost = _merge_sort(list(range(nrows_sort)), key_specs)
            regs[dest] = [("INT", i) for i in sorted_idx]
            cycles += 2 * nrows_sort + cmp_cost

        elif op == "TOPK":
            dest = ops[0].value
            k_n = ops[1].value
            key_specs = []
            nrows_tk: Optional[int] = None
            for ko in ops[2:]:
                rname, desc, nf = ko.value
                col = regs.get(rname)
                if col is None or isinstance(col, GroupSet):
                    raise MiniVMError(f"line {ln}: TOPK invalid key reg {rname}")
                if nrows_tk is None:
                    nrows_tk = len(col)
                elif len(col) != nrows_tk:
                    raise MiniVMError(f"line {ln}: TOPK key length mismatch")
                key_specs.append((col, desc, nf))
            assert nrows_tk is not None
            buf: List[int] = []
            cmp_cost = 0
            shift_cost = 0
            if k_n > 0:
                for idx_r in range(nrows_tk):
                    if len(buf) == k_n:
                        cmp, c = _compare_rows(idx_r, buf[-1], key_specs)
                        cmp_cost += c
                        if cmp >= 0:
                            continue
                        # Binary search insertion position in buf[:-1] (since buf[-1] will drop)
                        lo, hi = 0, len(buf) - 1
                        while lo < hi:
                            mid = (lo + hi) // 2
                            mc, cc = _compare_rows(idx_r, buf[mid], key_specs)
                            cmp_cost += cc
                            if mc < 0:
                                hi = mid
                            else:
                                lo = mid + 1
                        shift_cost += (len(buf) - 1 - lo)
                        buf.insert(lo, idx_r)
                        buf.pop()
                    else:
                        lo, hi = 0, len(buf)
                        while lo < hi:
                            mid = (lo + hi) // 2
                            mc, cc = _compare_rows(idx_r, buf[mid], key_specs)
                            cmp_cost += cc
                            if mc < 0:
                                hi = mid
                            else:
                                lo = mid + 1
                        shift_cost += (len(buf) - lo)
                        buf.insert(lo, idx_r)
            regs[dest] = [("INT", i) for i in buf]
            cycles += 2 * nrows_tk + cmp_cost + shift_cost

        elif op in ("NLJOIN", "HJOIN"):
            if len(ops) not in (4, 5):
                raise MiniVMError(f"line {ln}: {op} bad operands")
            li_reg = ops[0].value
            ri_reg = ops[1].value
            lk = get_col(ops[2], ln)
            rk = get_col(ops[3], ln)
            nulleq = len(ops) == 5

            # Validate key type compatibility on non-NULL keys
            l_type: Optional[str] = None
            for v in lk:
                kt = canonical_key_type(v)
                if kt is not None:
                    if l_type is None:
                        l_type = kt
                    elif l_type != kt:
                        raise MiniVMError(f"line {ln}: {op} mixed key types")
            r_type: Optional[str] = None
            for v in rk:
                kt = canonical_key_type(v)
                if kt is not None:
                    if r_type is None:
                        r_type = kt
                    elif r_type != kt:
                        raise MiniVMError(f"line {ln}: {op} mixed key types")
            if l_type is not None and r_type is not None and l_type != r_type:
                raise MiniVMError(f"line {ln}: {op} incompatible key types")

            li_out: List[Val] = []
            ri_out: List[Val] = []

            if op == "NLJOIN":
                extra = 0
                for i, lv in enumerate(lk):
                    lb = str_bytes(lv)
                    for j, rv in enumerate(rk):
                        rb = str_bytes(rv)
                        extra += 1 + (lb if lb < rb else rb)
                        if lv is None and rv is None:
                            if nulleq:
                                li_out.append(("INT", i))
                                ri_out.append(("INT", j))
                        elif lv is not None and rv is not None:
                            if compare_non_null(lv, rv) == 0:
                                li_out.append(("INT", i))
                                ri_out.append(("INT", j))
                cycles += extra + 2 * len(li_out)
            else:
                extra = 0
                rmap: Dict[Any, List[int]] = {}
                for j, rv in enumerate(rk):
                    extra += 6 + str_bytes(rv)
                    if rv is None and not nulleq:
                        continue
                    k = canonical_key(rv)
                    rmap.setdefault(k, []).append(j)
                for i, lv in enumerate(lk):
                    extra += 6 + str_bytes(lv)
                    if lv is None and not nulleq:
                        continue
                    k = canonical_key(lv)
                    matches = rmap.get(k)
                    if matches:
                        for j in matches:
                            li_out.append(("INT", i))
                            ri_out.append(("INT", j))
                cycles += extra + 2 * len(li_out)

            if len(li_out) > 4_000_000:
                raise MiniVMError(f"line {ln}: join output exceeds 4,000,000")
            regs[li_reg] = li_out
            regs[ri_reg] = ri_out

        elif op == "GROUP":
            if len(ops) < 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: GROUP bad operands")
            dest = ops[0].value
            key_cols = [get_col(o, ln) for o in ops[1:]]
            nrows_g = len(key_cols[0])
            for kc in key_cols[1:]:
                if len(kc) != nrows_g:
                    raise MiniVMError(f"line {ln}: GROUP key length mismatch")
            # Check key types per column
            for kc in key_cols:
                kt0: Optional[str] = None
                for v in kc:
                    kt = canonical_key_type(v)
                    if kt is not None:
                        if kt0 is None:
                            kt0 = kt
                        elif kt0 != kt:
                            raise MiniVMError(f"line {ln}: GROUP mixed key types")
            gmap: Dict[Any, int] = {}
            groups: List[List[int]] = []
            row_groups: List[int] = []
            extra = 0
            for r in range(nrows_g):
                extra += 6
                ktup = []
                for kc in key_cols:
                    v = kc[r]
                    extra += str_bytes(v)
                    ktup.append(canonical_key(v))
                kt = tuple(ktup)
                gid = gmap.get(kt)
                if gid is None:
                    gid = len(groups)
                    gmap[kt] = gid
                    groups.append([r])
                else:
                    groups[gid].append(r)
                row_groups.append(gid)
            regs[dest] = GroupSet(row_groups, groups, nrows_g)
            cycles += extra

        elif op == "GALL":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: GALL bad operands")
            s = get_col(ops[1], ln)
            nrows_g = len(s)
            regs[ops[0].value] = GroupSet([0] * nrows_g, [list(range(nrows_g))], nrows_g)
            cycles += nrows_g

        elif op == "GID":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: GID bad operands")
            gs = get_gs(ops[1], ln)
            regs[ops[0].value] = [("INT", g) for g in gs.row_groups]
            cycles += gs.nrows

        elif op == "GFIRST":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: GFIRST bad operands")
            gs = get_gs(ops[1], ln)
            res = [("INT", grp[0]) if grp else None for grp in gs.groups]
            regs[ops[0].value] = res
            cycles += gs.nrows

        elif op == "GCOUNT":
            if len(ops) != 2 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: GCOUNT bad operands")
            gs = get_gs(ops[1], ln)
            regs[ops[0].value] = [("INT", len(grp)) for grp in gs.groups]
            cycles += 2 * gs.nrows

        elif op == "GCOUNTV":
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: GCOUNTV bad operands")
            gs = get_gs(ops[1], ln)
            s = get_col(ops[2], ln)
            if len(s) != gs.nrows:
                raise MiniVMError(f"line {ln}: GCOUNTV length mismatch")
            res = [("INT", sum(1 for r in grp if s[r] is not None)) for grp in gs.groups]
            regs[ops[0].value] = res
            cycles += 2 * gs.nrows

        elif op == "GSUM":
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: GSUM bad operands")
            gs = get_gs(ops[1], ln)
            s = get_col(ops[2], ln)
            if len(s) != gs.nrows:
                raise MiniVMError(f"line {ln}: GSUM length mismatch")
            res = []
            for grp in gs.groups:
                has_num = False
                max_scale = 0
                non_null = []
                for r in grp:
                    v = s[r]
                    if v is None:
                        continue
                    if v[0] == "INT":
                        non_null.append(v)
                    elif v[0] == "NUM":
                        has_num = True
                        if v[1].scale > max_scale:
                            max_scale = v[1].scale
                        non_null.append(v)
                    else:
                        raise MiniVMError(f"line {ln}: GSUM expected numbers")
                if not non_null:
                    res.append(None)
                elif not has_num:
                    tot = sum(v[1] for v in non_null)
                    res.append(("INT", check_int128(tot)))
                else:
                    total_u = 0
                    for v in non_null:
                        if v[0] == "INT":
                            total_u += v[1] * POW10[max_scale]
                        else:
                            total_u += v[1].unscaled * POW10[max_scale - v[1].scale]
                    res.append(("NUM", _make_num_rounded(total_u, max_scale)))
            regs[ops[0].value] = res
            cycles += 2 * gs.nrows

        elif op in ("GMIN", "GMAX"):
            if len(ops) != 3 or ops[0].kind != "reg":
                raise MiniVMError(f"line {ln}: {op} bad operands")
            gs = get_gs(ops[1], ln)
            s = get_col(ops[2], ln)
            if len(s) != gs.nrows:
                raise MiniVMError(f"line {ln}: {op} length mismatch")
            extra = 2 * gs.nrows
            for v in s:
                extra += str_bytes(v)
            res = []
            for grp in gs.groups:
                best: Val = None
                for r in grp:
                    v = s[r]
                    if v is None:
                        continue
                    if best is None:
                        best = v
                    else:
                        cmp = compare_non_null(v, best)
                        if (op == "GMIN" and cmp < 0) or (op == "GMAX" and cmp > 0):
                            best = v
                res.append(best)
            regs[ops[0].value] = res
            cycles += extra

        else:
            raise MiniVMError(f"line {ln}: unknown opcode {op}")

    raise MiniVMError("program did not end with OUT")


def compute_schema(data_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a schema.json dict (constraints + stats) from a table-set dict."""
    tables = load_tables(data_obj)
    schema: Dict[str, Any] = {}
    for tname, tobj in data_obj.items():
        tl = tname.lower()
        tbl = tables[tl]
        entry: Dict[str, Any] = {"columns": tobj["columns"]}
        for k in ("key", "not_null", "refs", "check", "sorted"):
            if k in tobj:
                entry[k] = tobj[k]
        col_stats: Dict[str, Any] = {}
        for cdef in tobj["columns"]:
            cname = cdef["name"]
            cl = cname.lower()
            ctype = cdef["type"]
            vals = tbl.cols[cl]
            nulls = sum(1 for v in vals if v is None)
            non_null = [v for v in vals if v is not None]
            # Sort non-null values using MiniVM Ordering
            from functools import cmp_to_key
            sorted_nn = sorted(non_null, key=cmp_to_key(compare_non_null))
            # Count frequencies by canonical_key
            freq: Dict[Any, Tuple[Val, int]] = {}
            for v in sorted_nn:
                ck = canonical_key(v)
                if ck in freq:
                    freq[ck] = (freq[ck][0], freq[ck][1] + 1)
                else:
                    freq[ck] = (v, 1)
            distinct = len(freq)
            min_v = val_to_json(sorted_nn[0]) if sorted_nn else None
            max_v = val_to_json(sorted_nn[-1]) if sorted_nn else None

            # common: up to 8 values with count > 1, most frequent first, ties in value order
            multi = [(cnt, v) for (v, cnt) in freq.values() if cnt > 1]
            multi.sort(key=cmp_to_key(lambda a, b: (-1 if a[0] > b[0] else (1 if a[0] < b[0] else compare_non_null(a[1], b[1])))))
            common = [[val_to_json(v), cnt] for cnt, v in multi[:8]]

            st: Dict[str, Any] = {
                "nulls": nulls,
                "distinct": distinct,
                "min": min_v,
                "max": max_v,
            }
            if ctype == "STR":
                avg_b = round(sum(len(v[1].encode("utf-8")) for v in non_null) / len(non_null), 2) if non_null else 0
                st["avg_bytes"] = avg_b
            st["common"] = common
            if ctype in ("INT", "NUM", "DATE") and sorted_nn:
                m = len(sorted_nn)
                hist = [val_to_json(sorted_nn[(i * (m - 1)) // 10]) for i in range(11)]
                st["histogram"] = hist
            col_stats[cname] = st
        entry["stats"] = {"rows": tbl.nrows, "columns": col_stats}
        schema[tname] = entry
    return schema


def main(argv: List[str]) -> int:
    if len(argv) != 3:
        sys.stderr.write("usage: minivm_ref.py PROGRAM.mini TABLES.json\n")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as f:
            prog = f.read()
        with open(argv[2], "r", encoding="utf-8") as f:
            data = json.load(f)
        out = run_program(prog, data)
        sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
        return 0
    except Exception as e:
        sys.stderr.write(f"error: {e}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
