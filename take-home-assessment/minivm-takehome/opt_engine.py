#!/usr/bin/env python3
"""Schema-aware MiniVM optimizer engine.

Converts MiniVM programs into SSA IR and applies sound optimization passes:
1. NLJOIN -> HJOIN
2. Constraint folding (not_null, check, sorted) & algebraic/constant folding
3. Common Subexpression Elimination (CSE)
4. Dead SORT elimination (for order-independent aggregates/outputs)
5. Self-join + Group rewrites:
   - Pattern A: self-join + GROUP(li) + GMAX/GMIN/GSUM/GCOUNT/GCOUNTV -> O(N) GROUP
   - Pattern B: self-join + GROUP(li) + GSUM(cmp) < K -> O(K*N) peeled GROUP+GMAX/GMIN
   - Pattern C: self-join + downstream unique semi-join/join -> push join onto left side
6. Semi-join dedup rewrite (HJOIN + SORT + GROUP(key_L) + GFIRST -> dedup R first)
7. Filter pushdown (splitting AND, pushing past HJOIN and SORT)
8. Join reordering (cardinality-driven using schema stats; preserves order when needed)
9. SORT + IOTA + SLICE K -> TOPK K
10. Defer pure error-free element-wise ops past IDX / SLICE / TOPK
11. Dead Code Elimination (DCE)
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import minivm_ref
from minivm_ref import MiniVMError, compare_non_null


# ---------------------------------------------------------------------------
# Schema Model (strictly separates hard constraints from heuristic stats)
# ---------------------------------------------------------------------------

@dataclass
class TableSchema:
    name: str
    col_types: Dict[str, str]
    not_null: Set[str]
    keys: List[List[str]]
    refs: Dict[str, Tuple[str, str]]
    checks: Dict[str, Tuple[Optional[minivm_ref.Val], Optional[minivm_ref.Val]]]
    sorted_cols: List[str]
    stat_rows: int
    stat_cols: Dict[str, Dict[str, Any]]


def parse_schema(schema_obj: Dict[str, Any]) -> Dict[str, TableSchema]:
    out: Dict[str, TableSchema] = {}
    for tname, tobj in schema_obj.items():
        tl = tname.lower()
        col_types: Dict[str, str] = {}
        for cdef in tobj.get("columns", []):
            col_types[cdef["name"].lower()] = cdef["type"]
        nn: Set[str] = {c.lower() for c in tobj.get("not_null", [])}
        keys: List[List[str]] = []
        if "key" in tobj:
            kcols = [c.lower() for c in tobj["key"]]
            keys.append(kcols)
            nn.update(kcols)
        refs: Dict[str, Tuple[str, str]] = {}
        for c, tgt in tobj.get("refs", {}).items():
            rt, rc = tgt.split(".", 1)
            refs[c.lower()] = (rt.lower(), rc.lower())
        checks: Dict[str, Tuple[Optional[minivm_ref.Val], Optional[minivm_ref.Val]]] = {}
        for c, bounds in tobj.get("check", {}).items():
            cl = c.lower()
            ct = col_types[cl]
            lo = minivm_ref._parse_bound(bounds[0], ct) if bounds[0] is not None else None
            hi = minivm_ref._parse_bound(bounds[1], ct) if bounds[1] is not None else None
            checks[cl] = (lo, hi)
        sorted_cols = [c.lower() for c in tobj.get("sorted", [])]
        stats = tobj.get("stats", {})
        stat_rows = int(stats.get("rows", 100))
        stat_cols = {k.lower(): v for k, v in stats.get("columns", {}).items()}
        out[tl] = TableSchema(
            name=tl,
            col_types=col_types,
            not_null=nn,
            keys=keys,
            refs=refs,
            checks=checks,
            sorted_cols=sorted_cols,
            stat_rows=stat_rows,
            stat_cols=stat_cols,
        )
    return out


# ---------------------------------------------------------------------------
# SSA IR
# ---------------------------------------------------------------------------

@dataclass
class Arg:
    kind: str  # 'val', 'lit', 'col', 'sort_key', 'int_lit', 'kw'
    value: Any
    raw: str = ""

    def clone(self) -> "Arg":
        return Arg(self.kind, self.value, self.raw)


@dataclass
class SSAInstr:
    id: int
    op: str
    args: List[Arg]
    dests: List[int]
    typ: str = "ANY"
    not_null: bool = False
    const_lit: Optional[Tuple[bool, minivm_ref.Val]] = None
    bounds: Tuple[Optional[minivm_ref.Val], Optional[minivm_ref.Val]] = (None, None)
    rowset: Optional[Tuple[Any, ...]] = None
    dead: bool = False


def format_val_literal(v: minivm_ref.Val) -> str:
    if v is None:
        return "NULL"
    t, x = v
    if t == "BOOL":
        return "TRUE" if x else "FALSE"
    if t == "INT":
        return str(x)
    if t == "NUM":
        return x.to_str()
    if t == "STR":
        return "'" + x.replace("'", "''") + "'"
    if t == "DATE":
        return f"#{x.to_str()}#"
    raise MiniVMError(f"cannot format literal {v}")


class SSAProgram:
    def __init__(self, schemas: Dict[str, TableSchema]) -> None:
        self.schemas = schemas
        self.instrs: List[SSAInstr] = []
        self.val_def: Dict[int, SSAInstr] = {}
        self.next_val = 0
        self.next_id = 0
        self.out_args: List[int] = []

    def fresh_val(self) -> int:
        v = self.next_val
        self.next_val += 1
        return v

    def make_instr(self, op: str, args: List[Arg], ndests: int = 1) -> SSAInstr:
        dests = [self.fresh_val() for _ in range(ndests)]
        ins = SSAInstr(id=self.next_id, op=op, args=args, dests=dests)
        self.next_id += 1
        for d in dests:
            self.val_def[d] = ins
        return ins

    def add_instr(self, op: str, args: List[Arg], ndests: int = 1, insert_at: Optional[int] = None) -> SSAInstr:
        ins = self.make_instr(op, args, ndests=ndests)
        if insert_at is None:
            self.instrs.append(ins)
        else:
            self.instrs.insert(insert_at, ins)
        return ins

    def replace_uses(self, old_v: int, new_v: int) -> None:
        for ins in self.instrs:
            if ins.dead:
                continue
            for a in ins.args:
                if a.kind == "val" and a.value == old_v:
                    a.value = new_v
                elif a.kind == "sort_key" and a.value[0] == old_v:
                    _, desc, nf = a.value
                    a.value = (new_v, desc, nf)
        self.out_args = [new_v if v == old_v else v for v in self.out_args]

    def build_uses(self) -> Dict[int, List[SSAInstr]]:
        uses: Dict[int, List[SSAInstr]] = {}
        for ins in self.instrs:
            if ins.dead:
                continue
            for a in ins.args:
                if a.kind == "val":
                    uses.setdefault(a.value, []).append(ins)
                elif a.kind == "sort_key":
                    uses.setdefault(a.value[0], []).append(ins)
        return uses

    def index_of(self, ins: SSAInstr) -> int:
        for idx, x in enumerate(self.instrs):
            if x is ins:
                return idx
        raise ValueError("instr not found")

    @staticmethod
    def from_parsed(parsed: List[minivm_ref.Instr], schemas: Dict[str, TableSchema]) -> "SSAProgram":
        prog = SSAProgram(schemas)
        reg_map: Dict[str, int] = {}

        def map_op(o: minivm_ref.Operand) -> Arg:
            if o.kind == "reg":
                if o.value not in reg_map:
                    raise MiniVMError(f"unset register {o.value}")
                return Arg("val", reg_map[o.value])
            if o.kind == "lit":
                return Arg("lit", o.value, o.raw)
            if o.kind == "col":
                return Arg("col", o.value, o.raw)
            if o.kind == "int_lit":
                return Arg("int_lit", o.value, o.raw)
            if o.kind == "kw":
                return Arg("kw", o.value, o.raw)
            if o.kind == "sort_key":
                r, desc, nf = o.value
                if r not in reg_map:
                    raise MiniVMError(f"unset register {r}")
                return Arg("sort_key", (reg_map[r], desc, nf))
            raise MiniVMError(f"unexpected operand {o}")

        for p in parsed:
            op = p.op
            ops = p.operands
            if op == "OUT":
                prog.out_args = [reg_map[o.value] for o in ops]
                prog.add_instr("OUT", [Arg("val", v) for v in prog.out_args], ndests=0)
                break
            elif op in ("NLJOIN", "HJOIN"):
                li_reg = ops[0].value
                ri_reg = ops[1].value
                args = [map_op(o) for o in ops[2:]]
                ins = prog.add_instr(op, args, ndests=2)
                reg_map[li_reg] = ins.dests[0]
                reg_map[ri_reg] = ins.dests[1]
            else:
                dest_reg = ops[0].value
                args = [map_op(o) for o in ops[1:]]
                ins = prog.add_instr(op, args, ndests=1)
                reg_map[dest_reg] = ins.dests[0]
        return prog

    def to_text(self) -> str:
        val_reg: Dict[int, str] = {}
        rc = 0

        def get_r(v: int) -> str:
            nonlocal rc
            if v not in val_reg:
                val_reg[v] = f"r{rc}"
                rc += 1
            return val_reg[v]

        lines: List[str] = []
        for ins in self.instrs:
            if ins.dead:
                continue
            op = ins.op
            if op == "OUT":
                ops_s = ", ".join(get_r(a.value) for a in ins.args)
                lines.append(f"OUT {ops_s}")
                continue
            dest_str = ", ".join(get_r(d) for d in ins.dests)
            arg_strs: List[str] = []
            for a in ins.args:
                if a.kind == "val":
                    arg_strs.append(get_r(a.value))
                elif a.kind == "lit":
                    arg_strs.append(format_val_literal(a.value))
                elif a.kind == "col":
                    t, c = a.value
                    arg_strs.append(f"{t}.{c}")
                elif a.kind == "int_lit":
                    arg_strs.append(str(a.value))
                elif a.kind == "kw":
                    arg_strs.append(a.value)
                elif a.kind == "sort_key":
                    v, desc, nf = a.value
                    d_s = "DESC" if desc else "ASC"
                    n_s = "NF" if nf else "NL"
                    arg_strs.append(f"{get_r(v)} {d_s} {n_s}")
            lines.append(f"{op} {dest_str}, " + ", ".join(arg_strs))
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

ERROR_FREE_ELEM_OPS = frozenset({
    "EQ", "NE", "LT", "LE", "GT", "GE", "IS",
    "AND", "OR", "NOT", "ISNULL", "NVL", "IF", "NULLIF", "NULLIFE",
    "UPPER", "RTRIM", "TRIM", "LEFT", "SUBSTR", "LEN", "CAT",
    "YEAR", "MONTH", "DAY", "DOW", "DATEDIFF",
    "WRAP", "TRUNC",
})

ALL_ELEM_OPS = ERROR_FREE_ELEM_OPS | frozenset({"ADD", "SUB", "MUL", "DIV", "IDIV", "MOD", "NEG", "DATEADD"})

COMMUTATIVE_OPS = frozenset({"ADD", "MUL", "EQ", "NE", "IS", "AND", "OR"})


def _is_error_free_on_types(prog: SSAProgram, ins: SSAInstr) -> bool:
    op = ins.op
    if op in ("LOAD", "FILL", "IOTA", "IDX", "SLICE", "SORT", "TOPK", "GALL", "GID", "GFIRST", "GCOUNT", "GCOUNTV", "GMIN", "GMAX"):
        return True
    if op == "GATHER":
        i_def = prog.val_def[ins.args[1].value]
        if i_def.op in ("IDX", "SORT", "TOPK", "IOTA", "SLICE", "NLJOIN", "HJOIN"):
            return True
        if i_def.op == "GFIRST" and prog.val_def[i_def.args[0].value].op == "GROUP":
            return True
        return False
    if op not in ERROR_FREE_ELEM_OPS:
        return False
    # Check input types are statically valid so element-wise op can't throw a type error
    def atype(a: Arg) -> str:
        if a.kind == "lit":
            return "NULL" if a.value is None else a.value[0]
        if a.kind == "val":
            return prog.val_def[a.value].typ
        return "ANY"

    if op in ("EQ", "NE", "LT", "LE", "GT", "GE", "IS", "NULLIF"):
        t1, t2 = atype(ins.args[0]), atype(ins.args[1])
        if t1 == "NULL" or t2 == "NULL":
            return True
        if t1 == t2 and t1 in ("INT", "NUM", "STR", "DATE", "BOOL"):
            return True
        if {t1, t2} == {"INT", "NUM"}:
            return True
        return False
    if op in ("AND", "OR"):
        return atype(ins.args[0]) in ("BOOL", "NULL") and atype(ins.args[1]) in ("BOOL", "NULL")
    if op == "NOT":
        return atype(ins.args[0]) in ("BOOL", "NULL")
    if op in ("ISNULL", "NVL"):
        return True
    if op == "IF":
        return atype(ins.args[0]) in ("BOOL", "NULL")
    if op in ("NULLIFE", "UPPER", "RTRIM", "TRIM", "LEFT", "SUBSTR", "LEN"):
        return atype(ins.args[0]) in ("STR", "NULL")
    if op == "CAT":
        return atype(ins.args[0]) in ("STR", "NULL") and atype(ins.args[1]) in ("STR", "NULL")
    if op in ("YEAR", "MONTH", "DAY", "DOW"):
        return atype(ins.args[0]) in ("DATE", "NULL")
    if op == "DATEDIFF":
        return atype(ins.args[0]) in ("DATE", "NULL") and atype(ins.args[1]) in ("DATE", "NULL")
    if op == "WRAP":
        return atype(ins.args[0]) in ("INT", "NULL")
    if op == "TRUNC":
        return atype(ins.args[0]) in ("INT", "NUM", "NULL")
    return False


def analyze(prog: SSAProgram) -> None:
    for ins in prog.instrs:
        if ins.dead:
            continue
        op = ins.op
        args = ins.args

        def arg_typ(a: Arg) -> str:
            if a.kind == "lit":
                return "NULL" if a.value is None else a.value[0]
            if a.kind == "val":
                return prog.val_def[a.value].typ
            return "ANY"

        def arg_nn(a: Arg) -> bool:
            if a.kind == "lit":
                return a.value is not None
            if a.kind == "val":
                return prog.val_def[a.value].not_null
            return False

        def arg_const(a: Arg) -> Optional[Tuple[bool, minivm_ref.Val]]:
            if a.kind == "lit":
                return (True, a.value)
            if a.kind == "val":
                return prog.val_def[a.value].const_lit
            return None

        def arg_bounds(a: Arg) -> Tuple[Optional[minivm_ref.Val], Optional[minivm_ref.Val]]:
            if a.kind == "lit":
                if a.value is not None and a.value[0] in ("INT", "NUM", "DATE"):
                    return (a.value, a.value)
                return (None, None)
            if a.kind == "val":
                return prog.val_def[a.value].bounds
            return (None, None)

        def arg_rowset(a: Arg) -> Optional[Tuple[Any, ...]]:
            if a.kind == "val":
                return prog.val_def[a.value].rowset
            return None

        ins.const_lit = None
        ins.bounds = (None, None)

        if op == "LOAD":
            t, c = args[0].value
            ts = prog.schemas.get(t)
            if ts and c in ts.col_types:
                ins.typ = ts.col_types[c]
                ins.not_null = c in ts.not_null
                ins.bounds = ts.checks.get(c, (None, None))
            else:
                ins.typ = "ANY"
                ins.not_null = False
            ins.rowset = ("tbl", t)

        elif op == "FILL":
            v = args[0].value
            ins.typ = "NULL" if v is None else v[0]
            ins.not_null = v is not None
            ins.const_lit = (True, v)
            if v is not None and v[0] in ("INT", "NUM", "DATE"):
                ins.bounds = (v, v)
            ins.rowset = arg_rowset(args[1])

        elif op == "IOTA":
            ins.typ = "INT"
            ins.not_null = True
            ins.rowset = arg_rowset(args[0])

        elif op == "IDX":
            ins.typ = "INT"
            ins.not_null = True
            ins.rowset = ("idx", ins.id)

        elif op == "GATHER":
            s_def = prog.val_def[args[0].value]
            i_def = prog.val_def[args[1].value]
            ins.typ = s_def.typ
            ins.not_null = s_def.not_null
            ins.bounds = s_def.bounds
            ins.const_lit = s_def.const_lit
            if i_def.op in ("NLJOIN", "HJOIN"):
                ins.rowset = ("join", i_def.id)
            else:
                ins.rowset = ("gather", args[1].value)

        elif op == "SLICE":
            s_def = prog.val_def[args[0].value]
            ins.typ = s_def.typ
            ins.not_null = s_def.not_null
            ins.bounds = s_def.bounds
            ins.const_lit = s_def.const_lit
            ins.rowset = ("slice", s_def.rowset, args[1].value)

        elif op in ("SORT", "TOPK"):
            ins.typ = "INT"
            ins.not_null = True
            ins.rowset = ("sort", ins.id)

        elif op in ("NLJOIN", "HJOIN"):
            ins.typ = "INT"
            ins.not_null = True
            ins.rowset = ("join", ins.id)

        elif op in ("GROUP", "GALL"):
            ins.typ = "GROUP"
            ins.not_null = False
            ins.rowset = ("grp", ins.id)

        elif op == "GID":
            ins.typ = "INT"
            ins.not_null = True
            g_def = prog.val_def[args[0].value]
            if g_def.op == "GROUP":
                ins.rowset = prog.val_def[g_def.args[0].value].rowset
            elif g_def.op == "GALL":
                ins.rowset = prog.val_def[g_def.args[0].value].rowset
            else:
                ins.rowset = ("gid", ins.id)

        elif op == "GFIRST":
            ins.typ = "INT"
            g_def = prog.val_def[args[0].value]
            ins.not_null = (g_def.op == "GROUP")
            ins.rowset = ("aggs", args[0].value)

        elif op in ("GCOUNT", "GCOUNTV"):
            ins.typ = "INT"
            ins.not_null = True
            ins.rowset = ("aggs", args[0].value)

        elif op == "GSUM":
            st = arg_typ(args[1])
            ins.typ = st if st in ("INT", "NUM") else "NUMERIC"
            ins.not_null = False
            ins.rowset = ("aggs", args[0].value)

        elif op in ("GMIN", "GMAX"):
            ins.typ = arg_typ(args[1])
            ins.not_null = False
            ins.bounds = arg_bounds(args[1])
            ins.rowset = ("aggs", args[0].value)

        elif op in ("ADD", "SUB", "MUL"):
            t1, t2 = arg_typ(args[0]), arg_typ(args[1])
            if t1 == "INT" and t2 == "INT":
                ins.typ = "INT"
            elif t1 == "NUM" or t2 == "NUM":
                ins.typ = "NUM"
            else:
                ins.typ = "NUMERIC"
            ins.not_null = arg_nn(args[0]) and arg_nn(args[1])
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op == "DIV":
            ins.typ = "NUM"
            ins.not_null = arg_nn(args[0]) and arg_nn(args[1])
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op in ("IDIV", "MOD", "WRAP", "TRUNC", "LEN", "YEAR", "MONTH", "DAY", "DOW", "DATEDIFF"):
            ins.typ = "INT"
            ins.not_null = all(arg_nn(a) for a in args if a.kind in ("val", "lit"))
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op == "NEG":
            ins.typ = arg_typ(args[0])
            ins.not_null = arg_nn(args[0])
            ins.rowset = arg_rowset(args[0])

        elif op in ("EQ", "NE", "LT", "LE", "GT", "GE"):
            ins.typ = "BOOL"
            ins.not_null = arg_nn(args[0]) and arg_nn(args[1])
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op in ("IS", "ISNULL"):
            ins.typ = "BOOL"
            ins.not_null = True
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op in ("AND", "OR"):
            ins.typ = "BOOL"
            c1, c2 = arg_const(args[0]), arg_const(args[1])
            nn1, nn2 = arg_nn(args[0]), arg_nn(args[1])
            if op == "AND" and ((c1 and c1[1] == ("BOOL", False)) or (c2 and c2[1] == ("BOOL", False))):
                ins.not_null = True
                ins.const_lit = (True, ("BOOL", False))
            elif op == "OR" and ((c1 and c1[1] == ("BOOL", True)) or (c2 and c2[1] == ("BOOL", True))):
                ins.not_null = True
                ins.const_lit = (True, ("BOOL", True))
            else:
                ins.not_null = nn1 and nn2
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op == "NOT":
            ins.typ = "BOOL"
            ins.not_null = arg_nn(args[0])
            ins.rowset = arg_rowset(args[0])

        elif op == "NVL":
            t1, t2 = arg_typ(args[0]), arg_typ(args[1])
            if t1 == "NULL":
                ins.typ = t2
            elif t2 == "NULL" or t1 == t2:
                ins.typ = t1
            elif {t1, t2} == {"INT", "NUM"}:
                ins.typ = "NUM"
            else:
                ins.typ = "ANY"
            ins.not_null = arg_nn(args[0]) or arg_nn(args[1])
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op == "IF":
            t1, t2 = arg_typ(args[1]), arg_typ(args[2])
            if t1 == "NULL":
                ins.typ = t2
            elif t2 == "NULL" or t1 == t2:
                ins.typ = t1
            elif {t1, t2} == {"INT", "NUM"}:
                ins.typ = "NUM"
            else:
                ins.typ = "ANY"
            ins.not_null = arg_nn(args[1]) and arg_nn(args[2])
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op == "NULLIF":
            ins.typ = arg_typ(args[0])
            ins.not_null = False
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op == "NULLIFE":
            ins.typ = "STR"
            ins.not_null = False
            ins.rowset = arg_rowset(args[0])

        elif op in ("UPPER", "RTRIM", "TRIM", "LEFT", "SUBSTR", "CAT"):
            ins.typ = "STR"
            ins.not_null = all(arg_nn(a) for a in args if a.kind in ("val", "lit"))
            ins.rowset = next((arg_rowset(a) for a in args if a.kind == "val"), None)

        elif op == "DATEADD":
            ins.typ = "DATE"
            ins.not_null = arg_nn(args[0])
            ins.rowset = arg_rowset(args[0])


# ---------------------------------------------------------------------------
# Pass: DCE & Dead Sort Elimination
# ---------------------------------------------------------------------------

def run_dce(prog: SSAProgram) -> bool:
    live_vals: Set[int] = set(prog.out_args)
    live_ids: Set[int] = set()
    for ins in reversed(prog.instrs):
        if ins.dead:
            continue
        if ins.op == "OUT":
            live_ids.add(ins.id)
            continue
        if any(d in live_vals for d in ins.dests):
            live_ids.add(ins.id)
            for a in ins.args:
                if a.kind == "val":
                    live_vals.add(a.value)
                elif a.kind == "sort_key":
                    live_vals.add(a.value[0])

    changed = False
    new_instrs: List[SSAInstr] = []
    for ins in prog.instrs:
        if not ins.dead:
            if ins.id not in live_ids:
                ins.dead = True
                changed = True
            else:
                new_instrs.append(ins)
    prog.instrs = new_instrs
    return changed


def eliminate_dead_sorts(prog: SSAProgram) -> bool:
    """Replace SORTs that only feed order-independent consumers (e.g. GALL+GSUM+GCOUNT) with IOTA."""
    uses = prog.build_uses()
    out_set = set(prog.out_args)
    changed = False

    for ins in prog.instrs:
        if ins.dead or ins.op != "SORT":
            continue
        sort_v = ins.dests[0]
        queue = [sort_v]
        seen = {sort_v}
        safe_to_drop = True
        while queue:
            cur = queue.pop()
            if cur in out_set:
                safe_to_drop = False
                break
            for u in uses.get(cur, []):
                uop = u.op
                if uop == "GALL":
                    g_v = u.dests[0]
                    for gu in uses.get(g_v, []):
                        if gu.op not in ("GCOUNT", "GCOUNTV", "GSUM"):
                            safe_to_drop = False
                            break
                    if not safe_to_drop:
                        break
                    continue
                elif uop in ("GCOUNT", "GCOUNTV", "GSUM"):
                    continue
                elif uop in ("HJOIN", "NLJOIN"):
                    for d in u.dests:
                        if d not in seen:
                            queue.append(d)
                            seen.add(d)
                elif uop in ("GATHER", "IDX", "IOTA", "FILL") or uop in ALL_ELEM_OPS:
                    if u.dests[0] not in seen:
                        queue.append(u.dests[0])
                        seen.add(u.dests[0])
                else:
                    safe_to_drop = False
                    break
            if not safe_to_drop:
                break

        if safe_to_drop:
            first_key_v = ins.args[0].value[0]
            ins.op = "IOTA"
            ins.args = [Arg("val", first_key_v)]
            changed = True
    return changed


# ---------------------------------------------------------------------------
# Pass: Constraint, Algebraic, Constant Folding & CSE
# ---------------------------------------------------------------------------

def _is_rowset_sorted(prog: SSAProgram, rowset: Optional[Tuple[Any, ...]], sort_keys: List[Tuple[int, bool, bool]]) -> bool:
    if not rowset or rowset[0] != "tbl":
        return False
    tname = rowset[1]
    ts = prog.schemas.get(tname)
    if not ts or not ts.sorted_cols or len(sort_keys) > len(ts.sorted_cols):
        return False
    for (kv, desc, nf), scol in zip(sort_keys, ts.sorted_cols):
        if desc or not nf:
            return False
        kdef = prog.val_def.get(kv)
        if not kdef or kdef.op != "LOAD":
            return False
        lt, lc = kdef.args[0].value
        if lt != tname or lc != scol:
            return False
    return True


def _rowset_anchor(ins: SSAInstr) -> Optional[int]:
    for a in ins.args:
        if a.kind == "val":
            return a.value
    return None


def _eval_const_cmp(op: str, a: minivm_ref.Val, b: minivm_ref.Val) -> Optional[minivm_ref.Val]:
    if op == "IS":
        if a is None and b is None:
            return ("BOOL", True)
        if a is None or b is None:
            return ("BOOL", False)
        try:
            return ("BOOL", compare_non_null(a, b) == 0)
        except MiniVMError:
            return None
    if a is None or b is None:
        return None
    try:
        c = compare_non_null(a, b)
    except MiniVMError:
        return None
    if op == "EQ":
        return ("BOOL", c == 0)
    if op == "NE":
        return ("BOOL", c != 0)
    if op == "LT":
        return ("BOOL", c < 0)
    if op == "LE":
        return ("BOOL", c <= 0)
    if op == "GT":
        return ("BOOL", c > 0)
    if op == "GE":
        return ("BOOL", c >= 0)
    return None


def fold_and_cse(prog: SSAProgram) -> bool:
    analyze(prog)
    changed = False
    cse_table: Dict[Tuple[Any, ...], int] = {}
    remap: Dict[int, int] = {}

    def resolve(v: int) -> int:
        while v in remap:
            v = remap[v]
        return v

    for ins in prog.instrs:
        if ins.dead:
            continue
        if remap:
            for a in ins.args:
                if a.kind == "val":
                    a.value = resolve(a.value)
                elif a.kind == "sort_key":
                    sv, desc, nf = a.value
                    a.value = (resolve(sv), desc, nf)
            if ins.op == "OUT":
                prog.out_args = [a.value for a in ins.args]
                continue

        op = ins.op
        args = ins.args

        # 1. NLJOIN -> HJOIN
        if op == "NLJOIN":
            ins.op = "HJOIN"
            op = "HJOIN"
            changed = True

        # 2. Algebraic & constraint folding
        if op == "ISNULL":
            a = args[0]
            if a.kind == "val" and prog.val_def[a.value].not_null:
                ins.op = "FILL"
                ins.args = [Arg("lit", ("BOOL", False)), Arg("val", a.value)]
                op, args = ins.op, ins.args
                changed = True

        elif op == "NVL":
            a, b = args[0], args[1]
            if a.kind == "val" and prog.val_def[a.value].not_null:
                remap[ins.dests[0]] = a.value
                ins.dead = True
                changed = True
                continue
            if a.kind == "val" and prog.val_def[a.value].const_lit == (True, None):
                if b.kind == "val":
                    remap[ins.dests[0]] = b.value
                    ins.dead = True
                    changed = True
                    continue
                elif b.kind == "lit":
                    ins.op = "FILL"
                    ins.args = [Arg("lit", b.value), Arg("val", a.value)]
                    op, args = ins.op, ins.args
                    changed = True

        elif op == "IF":
            c, a, b = args[0], args[1], args[2]
            c_const = prog.val_def[c.value].const_lit if c.kind == "val" else (True, c.value)
            if c_const is not None:
                cv = c_const[1]
                if cv == ("BOOL", True) and a.kind == "val":
                    remap[ins.dests[0]] = a.value
                    ins.dead = True
                    changed = True
                    continue
                if cv in (("BOOL", False), None) and b.kind == "val":
                    remap[ins.dests[0]] = b.value
                    ins.dead = True
                    changed = True
                    continue
            if a.kind == "val" and b.kind == "val" and a.value == b.value and c.kind == "val" and prog.val_def[c.value].typ == "BOOL":
                remap[ins.dests[0]] = a.value
                ins.dead = True
                changed = True
                continue

        elif op in ("EQ", "NE", "LT", "LE", "GT", "GE", "IS"):
            a, b = args[0], args[1]
            ca = (True, a.value) if a.kind == "lit" else prog.val_def[a.value].const_lit
            cb = (True, b.value) if b.kind == "lit" else prog.val_def[b.value].const_lit
            if ca is not None and cb is not None:
                res_v = _eval_const_cmp(op, ca[1], cb[1])
                anchor = _rowset_anchor(ins)
                if anchor is not None and (res_v is not None or (op != "IS" and (ca[1] is None or cb[1] is None))):
                    ins.op = "FILL"
                    ins.args = [Arg("lit", res_v), Arg("val", anchor)]
                    op, args = ins.op, ins.args
                    changed = True
            elif op in ("EQ", "NE", "LT", "LE", "GT", "GE"):
                val_arg, lit_arg, flipped = (
                    (a, b, False) if (a.kind == "val" and b.kind == "lit")
                    else (b, a, True) if (b.kind == "val" and a.kind == "lit")
                    else (None, None, False)
                )
                if val_arg is not None and lit_arg is not None and lit_arg.value is not None:
                    vd = prog.val_def[val_arg.value]
                    lo, hi = vd.bounds
                    if vd.not_null and (lo is not None or hi is not None):
                        eff_op = op if not flipped else {"EQ": "EQ", "NE": "NE", "LT": "GT", "LE": "GE", "GT": "LT", "GE": "LE"}[op]
                        lv = lit_arg.value
                        proved: Optional[bool] = None
                        try:
                            if lo is not None:
                                clo = compare_non_null(lo, lv)
                                if eff_op == "GE" and clo >= 0:
                                    proved = True
                                elif eff_op == "GT" and clo > 0:
                                    proved = True
                                elif eff_op == "LT" and clo >= 0:
                                    proved = False
                                elif eff_op == "LE" and clo > 0:
                                    proved = False
                                elif eff_op == "EQ" and clo > 0:
                                    proved = False
                                elif eff_op == "NE" and clo > 0:
                                    proved = True
                            if proved is None and hi is not None:
                                chi = compare_non_null(hi, lv)
                                if eff_op == "LE" and chi <= 0:
                                    proved = True
                                elif eff_op == "LT" and chi < 0:
                                    proved = True
                                elif eff_op == "GT" and chi <= 0:
                                    proved = False
                                elif eff_op == "GE" and chi < 0:
                                    proved = False
                                elif eff_op == "EQ" and chi < 0:
                                    proved = False
                                elif eff_op == "NE" and chi < 0:
                                    proved = True
                        except MiniVMError:
                            proved = None
                        if proved is not None:
                            ins.op = "FILL"
                            ins.args = [Arg("lit", ("BOOL", proved)), Arg("val", val_arg.value)]
                            op, args = ins.op, ins.args
                            changed = True

            if op in ("EQ", "LE", "GE", "IS") and a.kind == "val" and b.kind == "val" and a.value == b.value:
                vd = prog.val_def[a.value]
                if op == "IS" or vd.not_null:
                    ins.op = "FILL"
                    ins.args = [Arg("lit", ("BOOL", True)), Arg("val", a.value)]
                    op, args = ins.op, ins.args
                    changed = True
            elif op in ("NE", "LT", "GT") and a.kind == "val" and b.kind == "val" and a.value == b.value:
                vd = prog.val_def[a.value]
                if vd.not_null:
                    ins.op = "FILL"
                    ins.args = [Arg("lit", ("BOOL", False)), Arg("val", a.value)]
                    op, args = ins.op, ins.args
                    changed = True

        elif op == "AND":
            a, b = args[0], args[1]
            ca = (True, a.value) if a.kind == "lit" else prog.val_def[a.value].const_lit
            cb = (True, b.value) if b.kind == "lit" else prog.val_def[b.value].const_lit
            ta = ("NULL" if a.value is None else a.value[0]) if a.kind == "lit" else prog.val_def[a.value].typ
            tb = ("NULL" if b.value is None else b.value[0]) if b.kind == "lit" else prog.val_def[b.value].typ
            if (ca == (True, ("BOOL", False)) and tb in ("BOOL", "NULL")) or (cb == (True, ("BOOL", False)) and ta in ("BOOL", "NULL")):
                anchor = _rowset_anchor(ins)
                if anchor is not None:
                    ins.op = "FILL"
                    ins.args = [Arg("lit", ("BOOL", False)), Arg("val", anchor)]
                    op, args = ins.op, ins.args
                    changed = True
            elif ca == (True, ("BOOL", True)) and b.kind == "val" and tb == "BOOL":
                remap[ins.dests[0]] = b.value
                ins.dead = True
                changed = True
                continue
            elif cb == (True, ("BOOL", True)) and a.kind == "val" and ta == "BOOL":
                remap[ins.dests[0]] = a.value
                ins.dead = True
                changed = True
                continue
            elif a.kind == "val" and b.kind == "val" and a.value == b.value and ta == "BOOL":
                remap[ins.dests[0]] = a.value
                ins.dead = True
                changed = True
                continue

        elif op == "OR":
            a, b = args[0], args[1]
            ca = (True, a.value) if a.kind == "lit" else prog.val_def[a.value].const_lit
            cb = (True, b.value) if b.kind == "lit" else prog.val_def[b.value].const_lit
            ta = ("NULL" if a.value is None else a.value[0]) if a.kind == "lit" else prog.val_def[a.value].typ
            tb = ("NULL" if b.value is None else b.value[0]) if b.kind == "lit" else prog.val_def[b.value].typ
            if (ca == (True, ("BOOL", True)) and tb in ("BOOL", "NULL")) or (cb == (True, ("BOOL", True)) and ta in ("BOOL", "NULL")):
                anchor = _rowset_anchor(ins)
                if anchor is not None:
                    ins.op = "FILL"
                    ins.args = [Arg("lit", ("BOOL", True)), Arg("val", anchor)]
                    op, args = ins.op, ins.args
                    changed = True
            elif ca == (True, ("BOOL", False)) and b.kind == "val" and tb == "BOOL":
                remap[ins.dests[0]] = b.value
                ins.dead = True
                changed = True
                continue
            elif cb == (True, ("BOOL", False)) and a.kind == "val" and ta == "BOOL":
                remap[ins.dests[0]] = a.value
                ins.dead = True
                changed = True
                continue
            elif a.kind == "val" and b.kind == "val" and a.value == b.value and ta == "BOOL":
                remap[ins.dests[0]] = a.value
                ins.dead = True
                changed = True
                continue

        elif op == "NOT":
            a = args[0]
            if a.kind == "val":
                ad = prog.val_def[a.value]
                if ad.const_lit is not None:
                    cv = ad.const_lit[1]
                    if cv is None or cv[0] == "BOOL":
                        nv = None if cv is None else ("BOOL", not cv[1])
                        ins.op = "FILL"
                        ins.args = [Arg("lit", nv), Arg("val", a.value)]
                        op, args = ins.op, ins.args
                        changed = True
                elif ad.op == "NOT" and ad.args[0].kind == "val" and prog.val_def[ad.args[0].value].typ == "BOOL":
                    remap[ins.dests[0]] = ad.args[0].value
                    ins.dead = True
                    changed = True
                    continue

        elif op == "SORT":
            sort_keys = [a.value for a in args]
            if sort_keys:
                first_rs = prog.val_def[sort_keys[0][0]].rowset
                if _is_rowset_sorted(prog, first_rs, sort_keys):
                    ins.op = "IOTA"
                    ins.args = [Arg("val", sort_keys[0][0])]
                    op, args = ins.op, ins.args
                    changed = True

        elif op == "IDX":
            cond = args[0]
            if cond.kind == "val":
                cd = prog.val_def[cond.value]
                if cd.const_lit == (True, ("BOOL", True)):
                    ins.op = "IOTA"
                    ins.args = [Arg("val", cond.value)]
                    op, args = ins.op, ins.args
                    changed = True

        elif op == "GATHER":
            s_v, i_v = args[0].value, args[1].value
            s_def = prog.val_def[s_v]
            i_def = prog.val_def[i_v]
            if i_def.op == "IOTA" and s_def.rowset is not None and s_def.rowset == prog.val_def[i_def.args[0].value].rowset:
                remap[ins.dests[0]] = s_v
                ins.dead = True
                changed = True
                continue
            if s_def.op == "FILL" and (
                i_def.op in ("IDX", "SORT", "TOPK", "IOTA", "SLICE", "NLJOIN", "HJOIN")
                or (i_def.op == "GFIRST" and prog.val_def[i_def.args[0].value].op == "GROUP")
            ):
                ins.op = "FILL"
                ins.args = [Arg("lit", s_def.args[0].value), Arg("val", i_v)]
                op, args = ins.op, ins.args
                changed = True

        elif op == "SLICE":
            s_v, n = args[0].value, args[1].value
            s_def = prog.val_def[s_v]
            if s_def.op == "SLICE":
                m = s_def.args[1].value
                ins.args = [Arg("val", s_def.args[0].value), Arg("int_lit", min(m, n))]
                args = ins.args
                changed = True

        elif op in ("UPPER", "RTRIM", "TRIM"):
            if args[0].kind == "val":
                sd = prog.val_def[args[0].value]
                if sd.op == op or (op == "RTRIM" and sd.op == "TRIM"):
                    remap[ins.dests[0]] = args[0].value
                    ins.dead = True
                    changed = True
                    continue

        elif op == "LEFT":
            if args[0].kind == "val":
                sd = prog.val_def[args[0].value]
                if sd.op == "LEFT":
                    n1, n2 = sd.args[1].value, args[1].value
                    ins.args = [Arg("val", sd.args[0].value), Arg("int_lit", min(n1, n2))]
                    args = ins.args
                    changed = True

        elif op == "CAT":
            a, b = args[0], args[1]
            if b.kind == "lit" and b.value == ("STR", "") and a.kind == "val" and prog.val_def[a.value].typ == "STR":
                remap[ins.dests[0]] = a.value
                ins.dead = True
                changed = True
                continue
            if a.kind == "lit" and a.value == ("STR", "") and b.kind == "val" and prog.val_def[b.value].typ == "STR":
                remap[ins.dests[0]] = b.value
                ins.dead = True
                changed = True
                continue

        # 3. CSE for pure single-dest instructions (excluding FILL/IOTA rowset anchors if distinct, wait - same anchor is identical!)
        if len(ins.dests) == 1 and op not in ("OUT",):
            def arg_key(a: Arg) -> Any:
                if a.kind == "lit":
                    if a.value is None:
                        return ("lit", None)
                    t, x = a.value
                    if t == "NUM":
                        return ("lit", "NUM", x.unscaled, x.scale)
                    if t == "DATE":
                        return ("lit", "DATE", x.ordinal)
                    return ("lit", t, x)
                if a.kind == "col":
                    return ("col", a.value)
                return (a.kind, a.value)

            if op == "FILL":
                # FILL(lit, s) only depends on lit and length of s (rowset)
                s_rs = prog.val_def[args[1].value].rowset
                key: Tuple[Any, ...] = ("FILL", arg_key(args[0]), s_rs if s_rs else ("val", args[1].value))
            elif op == "IOTA":
                s_rs = prog.val_def[args[0].value].rowset
                key = ("IOTA", s_rs if s_rs else ("val", args[0].value))
            elif op == "GALL":
                s_rs = prog.val_def[args[0].value].rowset
                key = ("GALL", s_rs if s_rs else ("val", args[0].value))
            elif op in COMMUTATIVE_OPS:
                ak0, ak1 = arg_key(args[0]), arg_key(args[1])
                if repr(ak0) > repr(ak1):
                    ak0, ak1 = ak1, ak0
                key = (op, ak0, ak1)
            else:
                key = (op,) + tuple(arg_key(a) for a in args)

            if key in cse_table:
                prev_v = cse_table[key]
                remap[ins.dests[0]] = prev_v
                ins.dead = True
                changed = True
                continue
            cse_table[key] = ins.dests[0]

    return changed


# ---------------------------------------------------------------------------
# Pass: Self-Join + Group Rewrites (Patterns A, B, C)
# ---------------------------------------------------------------------------

def _is_gather_of(prog: SSAProgram, v: int, idx_v: int) -> Optional[int]:
    ins = prog.val_def.get(v)
    if ins and not ins.dead and ins.op == "GATHER" and ins.args[1].value == idx_v:
        return ins.args[0].value
    return None


def _rewrite_self_join_aggs_and_topk(prog: SSAProgram) -> bool:
    """Rewrite:
    Pattern A: HJOIN li, ri, k, k -> GROUP g, li -> GFIRST f, g + GMAX/GMIN/GSUM/GCOUNT/GCOUNTV
    Pattern B: HJOIN li, ri, k, k -> GROUP g, li -> GSUM(IF(cmp(v[ri], v[li]), 1, 0)) < K
    """
    analyze(prog)
    uses = prog.build_uses()
    changed = False

    for j_ins in list(prog.instrs):
        if j_ins.dead or j_ins.op not in ("HJOIN", "NLJOIN"):
            continue
        lk_a, rk_a = j_ins.args[0], j_ins.args[1]
        if lk_a.kind != "val" or rk_a.kind != "val" or lk_a.value != rk_a.value:
            continue
        k_v = lk_a.value
        nulleq = len(j_ins.args) == 3
        li_v, ri_v = j_ins.dests[0], j_ins.dests[1]

        # Check uses of li_v: must be GROUP g, li_v (and optionally GATHER(..., f) where f = GFIRST(g))
        li_uses = uses.get(li_v, [])
        grp_ins_list = [u for u in li_uses if u.op == "GROUP" and len(u.args) == 1 and u.args[0].value == li_v]
        if len(grp_ins_list) != 1:
            continue
        g_ins = grp_ins_list[0]
        g_v = g_ins.dests[0]

        g_uses = uses.get(g_v, [])
        gfirst_list = [u for u in g_uses if u.op == "GFIRST"]
        if len(gfirst_list) != 1:
            continue
        gf_ins = gfirst_list[0]
        gf_v = gf_ins.dests[0]

        # Check pos = GATHER(li_v, gf_v)
        li_gather_f = [u for u in li_uses if u.op == "GATHER" and u.args[0].value == li_v and u.args[1].value == gf_v]
        # Allow any other li uses only if they are inside the comparison expression for Pattern B
        ri_uses = uses.get(ri_v, [])

        # ---- Pattern A check ----
        agg_ops = [u for u in g_uses if u.op in ("GMAX", "GMIN", "GSUM", "GCOUNT", "GCOUNTV")]
        other_g_uses = [u for u in g_uses if u not in gfirst_list and u not in agg_ops]
        if not other_g_uses and agg_ops:
            # Verify all li_uses are either g_ins, li_gather_f, and all ri_uses are GATHER(s, ri_v) feeding agg_ops directly
            ok_pat_a = len(li_uses) == (1 + len(li_gather_f))
            ri_gather_map: Dict[int, int] = {}  # gather_dest -> orig_src_col
            for ru in ri_uses:
                if ru.op == "GATHER" and ru.args[1].value == ri_v:
                    gu = uses.get(ru.dests[0], [])
                    if all(u in agg_ops for u in gu):
                        ri_gather_map[ru.dests[0]] = ru.args[0].value
                        continue
                ok_pat_a = False
                break
            if ok_pat_a and all(
                (au.op == "GCOUNT") or (au.args[1].kind == "val" and au.args[1].value in ri_gather_map)
                for au in agg_ops
            ):
                # Check all gathered sources share the same rowset as k_v
                k_rs = prog.val_def[k_v].rowset
                if k_rs is not None and all(prog.val_def[src].rowset == k_rs for src in ri_gather_map.values()):
                    _apply_pattern_a(prog, j_ins, g_ins, gf_ins, li_gather_f, agg_ops, ri_gather_map, k_v, nulleq)
                    changed = True
                    break

        # ---- Pattern B check (Top-K per group via self-join count < K) ----
        if len(agg_ops) == 1 and agg_ops[0].op == "GSUM" and not other_g_uses and len(li_gather_f) == 1:
            gsum_ins = agg_ops[0]
            gsum_v = gsum_ins.dests[0]
            gsum_uses = uses.get(gsum_v, [])
            if len(gsum_uses) == 1 and gsum_uses[0].op == "LT":
                lt_ins = gsum_uses[0]
                if lt_ins.args[0].kind == "val" and lt_ins.args[0].value == gsum_v and lt_ins.args[1].kind == "lit":
                    lit_v = lt_ins.args[1].value
                    if lit_v and lit_v[0] == "INT" and 1 <= lit_v[1] <= 8:
                        k_limit = lit_v[1]
                        pos_ins = li_gather_f[0]
                        pos_v = pos_ins.dests[0]
                        pos_uses = uses.get(pos_v, [])
                        lt_uses = uses.get(lt_ins.dests[0], [])
                        if len(lt_uses) == 1 and lt_uses[0].op == "IDX":
                            idx_ins = lt_uses[0]
                            idx_uses = uses.get(idx_ins.dests[0], [])
                            if len(idx_uses) == 1 and idx_uses[0].op == "GATHER" and idx_uses[0].args[0].value == pos_v and len(pos_uses) == 1:
                                res_b = _try_match_pattern_b_cond(prog, gsum_ins.args[1].value, li_v, ri_v)
                                if res_b is not None:
                                    cmp_op, val_v = res_b  # cmp_op in ('GT', 'LT') meaning val[ri] > val[li] or <
                                    if prog.val_def[val_v].rowset == prog.val_def[k_v].rowset:
                                        _apply_pattern_b(
                                            prog, j_ins, g_ins, gf_ins, pos_ins, gsum_ins,
                                            lt_ins, idx_ins, idx_uses[0], k_v, val_v, cmp_op, k_limit, nulleq
                                        )
                                        changed = True
                                        break
    return changed


def _apply_pattern_a(
    prog: SSAProgram,
    j_ins: SSAInstr,
    g_ins: SSAInstr,
    gf_ins: SSAInstr,
    li_gather_f: List[SSAInstr],
    agg_ops: List[SSAInstr],
    ri_gather_map: Dict[int, int],
    k_v: int,
    nulleq: bool,
) -> None:
    ins_idx = prog.index_of(j_ins)
    new_ins: List[SSAInstr] = []

    def emit(op: str, args: List[Arg]) -> SSAInstr:
        ni = prog.make_instr(op, args, ndests=1)
        new_ins.append(ni)
        return ni

    # If not NULLEQ and k_v may be NULL, filter to non-NULL k_v rows
    k_nn = prog.val_def[k_v].not_null
    if not nulleq and not k_nn:
        isn = emit("ISNULL", [Arg("val", k_v)])
        not_isn = emit("NOT", [Arg("val", isn.dests[0])])
        nn_idx = emit("IDX", [Arg("val", not_isn.dests[0])])
        k_filtered = emit("GATHER", [Arg("val", k_v), Arg("val", nn_idx.dests[0])]).dests[0]
        nn_idx_v: Optional[int] = nn_idx.dests[0]
    else:
        k_filtered = k_v
        nn_idx_v = None

    g2 = emit("GROUP", [Arg("val", k_filtered)])
    gid = emit("GID", [Arg("val", g2.dests[0])])

    # Map each agg_op to O(N) aggregate + GATHER(..., gid)
    src_filtered_cache: Dict[int, int] = {}
    for au in agg_ops:
        if au.op == "GCOUNT":
            ga = emit("GCOUNT", [Arg("val", g2.dests[0])])
        else:
            orig_src = ri_gather_map[au.args[1].value]
            if nn_idx_v is not None:
                if orig_src not in src_filtered_cache:
                    src_filtered_cache[orig_src] = emit("GATHER", [Arg("val", orig_src), Arg("val", nn_idx_v)]).dests[0]
                f_src = src_filtered_cache[orig_src]
            else:
                f_src = orig_src
            ga = emit(au.op, [Arg("val", g2.dests[0]), Arg("val", f_src)])
        row_agg = emit("GATHER", [Arg("val", ga.dests[0]), Arg("val", gid.dests[0])])
        prog.replace_uses(au.dests[0], row_agg.dests[0])
        au.dead = True

    # Replace pos = GATHER(li, GFIRST(g)) with nn_idx_v or IOTA(k_v)!
    if li_gather_f:
        if nn_idx_v is not None:
            pos_rep_v = nn_idx_v
        else:
            iota_ins = emit("IOTA", [Arg("val", k_v)])
            pos_rep_v = iota_ins.dests[0]
        for lg in li_gather_f:
            prog.replace_uses(lg.dests[0], pos_rep_v)
            lg.dead = True

    # Insert new_ins at ins_idx and mark old ones dead
    prog.instrs[ins_idx:ins_idx] = new_ins
    j_ins.dead = True
    g_ins.dead = True
    gf_ins.dead = True


def _try_match_pattern_b_cond(prog: SSAProgram, expr_v: int, li_v: int, ri_v: int) -> Optional[Tuple[str, int]]:
    """Match IF(cond, 1, 0) where cond is val[ri] > val[li] (or <), possibly with dead tie-breaker."""
    ins = prog.val_def.get(expr_v)
    if not ins or ins.op != "IF":
        return None
    if ins.args[1].kind != "lit" or ins.args[1].value != ("INT", 1):
        return None
    if ins.args[2].kind != "lit" or ins.args[2].value != ("INT", 0):
        return None
    if ins.args[0].kind != "val":
        return None
    cond = prog.val_def[ins.args[0].value]

    def match_cmp(c_ins: SSAInstr) -> Optional[Tuple[str, int]]:
        if c_ins.op in ("GT", "LT") and c_ins.args[0].kind == "val" and c_ins.args[1].kind == "val":
            s_r = _is_gather_of(prog, c_ins.args[0].value, ri_v)
            s_l = _is_gather_of(prog, c_ins.args[1].value, li_v)
            if s_r is not None and s_r == s_l:
                return (c_ins.op, s_r)
        return None

    direct = match_cmp(cond)
    if direct:
        return direct

    # Match OR(GT(v[ri], v[li]), AND(EQ(v[ri], v[li]), LT(v[ri], v[li]))) (like q0003!)
    if cond.op == "OR" and cond.args[0].kind == "val" and cond.args[1].kind == "val":
        left_c = prog.val_def[cond.args[0].value]
        right_c = prog.val_def[cond.args[1].value]
        m = match_cmp(left_c)
        if m and right_c.op == "AND" and right_c.args[0].kind == "val" and right_c.args[1].kind == "val":
            a0 = prog.val_def[right_c.args[0].value]
            a1 = prog.val_def[right_c.args[1].value]
            # Check if a0 is EQ(v[ri], v[li]) and a1 is LT/GT on the same v[ri], v[li] -> contradictory!
            if a0.op == "EQ" and a1.op in ("LT", "GT"):
                sr0 = _is_gather_of(prog, a0.args[0].value, ri_v)
                sl0 = _is_gather_of(prog, a0.args[1].value, li_v)
                sr1 = _is_gather_of(prog, a1.args[0].value, ri_v)
                sl1 = _is_gather_of(prog, a1.args[1].value, li_v)
                if sr0 == sl0 == sr1 == sl1 == m[1]:
                    return m
    return None


def _is_subset_or_perm_idx(prog: SSAProgram, idx_v: int) -> bool:
    i_def = prog.val_def.get(idx_v)
    if not i_def:
        return False
    if i_def.op in ("IDX", "SORT", "TOPK", "SLICE", "IOTA"):
        return True
    if i_def.op == "GATHER":
        return _is_subset_or_perm_idx(prog, i_def.args[0].value) and _is_subset_or_perm_idx(prog, i_def.args[1].value)
    return False


def _is_val_unique(prog: SSAProgram, val_v: int) -> bool:
    """Check if val_v is statically guaranteed unique in its rowset (e.g. single-col key of table)."""
    vd = prog.val_def.get(val_v)
    if not vd:
        return False
    if vd.op == "LOAD":
        t, c = vd.args[0].value
        ts = prog.schemas.get(t)
        return bool(ts and [c] in ts.keys)
    if vd.op == "GATHER":
        if _is_subset_or_perm_idx(prog, vd.args[1].value):
            return _is_val_unique(prog, vd.args[0].value)
        i_def = prog.val_def[vd.args[1].value]
        if i_def.op == "GFIRST":
            return _is_val_unique(prog, vd.args[0].value)
    return False


def _apply_pattern_b(
    prog: SSAProgram,
    j_ins: SSAInstr,
    g_ins: SSAInstr,
    gf_ins: SSAInstr,
    pos_ins: SSAInstr,
    gsum_ins: SSAInstr,
    lt_ins: SSAInstr,
    idx_ins: SSAInstr,
    final_gather: SSAInstr,
    k_v: int,
    val_v: int,
    cmp_op: str,
    k_limit: int,
    nulleq: bool,
) -> None:
    ins_idx = prog.index_of(j_ins)
    new_ins: List[SSAInstr] = []

    def emit(op: str, args: List[Arg]) -> SSAInstr:
        ni = prog.make_instr(op, args, ndests=1)
        new_ins.append(ni)
        return ni

    k_nn = prog.val_def[k_v].not_null
    if not nulleq and not k_nn:
        isn = emit("ISNULL", [Arg("val", k_v)])
        not_isn = emit("NOT", [Arg("val", isn.dests[0])])
        nn_idx = emit("IDX", [Arg("val", not_isn.dests[0])])
        k_f = emit("GATHER", [Arg("val", k_v), Arg("val", nn_idx.dests[0])]).dests[0]
        v_f = emit("GATHER", [Arg("val", val_v), Arg("val", nn_idx.dests[0])]).dests[0]
        base_idx_v: Optional[int] = nn_idx.dests[0]
    else:
        k_f = k_v
        v_f = val_v
        base_idx_v = None

    g2 = emit("GROUP", [Arg("val", k_f)])
    gid = emit("GID", [Arg("val", g2.dests[0])])

    agg_op = "GMAX" if cmp_op == "GT" else "GMIN"
    strict_rem_op = "LT" if cmp_op == "GT" else "GT"
    is_unique = _is_val_unique(prog, val_v)

    cur_v = v_f
    acc_mask: Optional[int] = None
    cum_cnt_row: Optional[int] = None

    for step in range(k_limit):
        m_grp = emit(agg_op, [Arg("val", g2.dests[0]), Arg("val", cur_v)])
        m_row = emit("GATHER", [Arg("val", m_grp.dests[0]), Arg("val", gid.dests[0])])
        eq_m = emit("EQ", [Arg("val", v_f), Arg("val", m_row.dests[0])])

        if is_unique or step == 0:
            step_hit = eq_m.dests[0]
        else:
            assert cum_cnt_row is not None
            under_k = emit("LT", [Arg("val", cum_cnt_row), Arg("lit", ("INT", k_limit))])
            step_hit = emit("AND", [Arg("val", eq_m.dests[0]), Arg("val", under_k.dests[0])]).dests[0]

        if acc_mask is None:
            acc_mask = step_hit
        else:
            acc_mask = emit("OR", [Arg("val", acc_mask), Arg("val", step_hit)]).dests[0]

        if step + 1 < k_limit:
            rem_cond = emit(strict_rem_op, [Arg("val", cur_v), Arg("val", m_row.dests[0])])
            cur_v = emit("IF", [Arg("val", rem_cond.dests[0]), Arg("val", cur_v), Arg("lit", None)]).dests[0]
            if not is_unique:
                one_zero = emit("IF", [Arg("val", eq_m.dests[0]), Arg("lit", ("INT", 1)), Arg("lit", ("INT", 0))])
                step_cnt = emit("GSUM", [Arg("val", g2.dests[0]), Arg("val", one_zero.dests[0])])
                step_cnt_row = emit("GATHER", [Arg("val", step_cnt.dests[0]), Arg("val", gid.dests[0])]).dests[0]
                if cum_cnt_row is None:
                    cum_cnt_row = step_cnt_row
                else:
                    cum_cnt_row = emit("ADD", [Arg("val", cum_cnt_row), Arg("val", step_cnt_row)]).dests[0]

    assert acc_mask is not None
    if not prog.val_def[val_v].not_null:
        v_null = emit("ISNULL", [Arg("val", v_f)])
        acc_mask = emit("OR", [Arg("val", acc_mask), Arg("val", v_null.dests[0])]).dests[0]

    sel_idx = emit("IDX", [Arg("val", acc_mask)])
    if base_idx_v is not None:
        out_pos = emit("GATHER", [Arg("val", base_idx_v), Arg("val", sel_idx.dests[0])]).dests[0]
    else:
        out_pos = sel_idx.dests[0]

    prog.replace_uses(final_gather.dests[0], out_pos)
    prog.instrs[ins_idx:ins_idx] = new_ins
    for dead_ins in (j_ins, g_ins, gf_ins, pos_ins, gsum_ins, lt_ins, idx_ins, final_gather):
        dead_ins.dead = True


def _collect_cone(prog: SSAProgram, root_v: int) -> Set[int]:
    """Return set of SSA instruction IDs in the backward dependency cone of root_v."""
    cone: Set[int] = set()
    stack = [root_v]
    while stack:
        v = stack.pop()
        ins = prog.val_def.get(v)
        if not ins or ins.dead or ins.id in cone:
            continue
        cone.add(ins.id)
        for a in ins.args:
            if a.kind == "val":
                stack.append(a.value)
            elif a.kind == "sort_key":
                stack.append(a.value[0])
    return cone


def _try_move_before(prog: SSAProgram, target_v: int, before_ins: SSAInstr) -> bool:
    """If target_v does not depend on before_ins, move any part of target_v's cone
    that sits after before_ins to immediately before before_ins.
    """
    cone = _collect_cone(prog, target_v)
    if before_ins.id in cone:
        return False
    b_pos = prog.index_of(before_ins)
    to_move: List[SSAInstr] = []
    keep_after: List[SSAInstr] = []
    for ins in prog.instrs[b_pos:]:
        if not ins.dead and ins.id in cone:
            to_move.append(ins)
        else:
            keep_after.append(ins)
    if to_move:
        prog.instrs[b_pos:] = to_move + keep_after
    return True


def _push_unique_join_before_self_join(prog: SSAProgram) -> bool:
    """Pattern C (q0002): self-join -> GROUP(li) -> GFIRST -> GATHER(li, f) -> HJOIN with unique key.
    Push the downstream semi-join/unique-join onto the LEFT side of the self-join!
    """
    analyze(prog)
    uses = prog.build_uses()
    changed = False

    for j1 in list(prog.instrs):
        if j1.dead or j1.op != "HJOIN" or len(j1.args) != 2:
            continue
        lk_a, rk_a = j1.args[0], j1.args[1]
        if lk_a.kind != "val" or rk_a.kind != "val" or lk_a.value != rk_a.value:
            continue
        k_v = lk_a.value
        k_rs = prog.val_def[k_v].rowset
        if k_rs is None:
            continue
        li1, ri1 = j1.dests

        li1_uses = uses.get(li1, [])
        grp_list = [u for u in li1_uses if u.op == "GROUP" and len(u.args) == 1 and u.args[0].value == li1]
        if len(grp_list) != 1:
            continue
        g_ins = grp_list[0]
        g_uses = uses.get(g_ins.dests[0], [])
        gf_list = [u for u in g_uses if u.op == "GFIRST"]
        if len(gf_list) != 1:
            continue
        gf_ins = gf_list[0]
        pos_list = [u for u in li1_uses if u.op == "GATHER" and u.args[0].value == li1 and u.args[1].value == gf_ins.dests[0]]
        if len(pos_list) != 1:
            continue
        pos_ins = pos_list[0]
        pos_v = pos_ins.dests[0]

        # Find a downstream HJOIN j2 whose left key is GATHER(join_col, pos_v) and whose right key is unique (or unused ri2)
        pos_uses = uses.get(pos_v, [])
        if not pos_uses or any(u.op != "GATHER" or u.args[1].value != pos_v for u in pos_uses):
            continue

        target_j2: Optional[SSAInstr] = None
        target_jcol_gather: Optional[SSAInstr] = None
        for gu in pos_uses:
            gv = gu.dests[0]
            for u2 in uses.get(gv, []):
                if u2.op == "HJOIN" and len(u2.args) == 2 and u2.args[0].value == gv:
                    rk2 = u2.args[1].value
                    ri2 = u2.dests[1]
                    if _is_val_unique(prog, rk2) or not uses.get(ri2, []):
                        if before_j1_ok := (j1.id not in _collect_cone(prog, rk2)):
                            target_j2 = u2
                            target_jcol_gather = gu
                            break
            if target_j2:
                break

        if not target_j2 or not target_jcol_gather:
            continue

        # Check that all aggregates on g_ins are GSUM/GCOUNT/GCOUNTV/GMIN/GMAX whose outputs are ONLY gathered via j2.li!
        li2, ri2 = target_j2.dests
        rk2 = target_j2.args[1].value
        agg_uses = [u for u in g_uses if u is not gf_ins]
        ok = True
        for au in agg_uses:
            for u in uses.get(au.dests[0], []):
                if not (u.op == "GATHER" and u.args[1].value == li2):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue

        # Check all pos_uses other than target_jcol_gather are ONLY gathered via j2.li
        for gu in pos_uses:
            if gu is target_jcol_gather:
                continue
            for u in uses.get(gu.dests[0], []):
                if not (u.op == "GATHER" and u.args[1].value == li2):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue

        # Also check target_jcol_gather's only uses are target_j2 and GATHER(..., li2)
        for u in uses.get(target_jcol_gather.dests[0], []):
            if u is target_j2:
                continue
            if not (u.op == "GATHER" and u.args[1].value == li2):
                ok = False
                break
        if not ok:
            continue

        # Rewrite:
        # 1. If rk2 is not unique (and ri2 unused), dedup rk2 first
        _try_move_before(prog, rk2, j1)
        ins_idx = prog.index_of(j1)
        new_ins: List[SSAInstr] = []

        def emit(op: str, args: List[Arg], ndests: int = 1) -> SSAInstr:
            ni = prog.make_instr(op, args, ndests=ndests)
            new_ins.append(ni)
            return ni

        rk2_use = rk2
        if not _is_val_unique(prog, rk2):
            dg = emit("GROUP", [Arg("val", rk2)])
            df = emit("GFIRST", [Arg("val", dg.dests[0])])
            rk2_use = emit("GATHER", [Arg("val", rk2), Arg("val", df.dests[0])]).dests[0]

        orig_jcol = target_jcol_gather.args[0].value
        pre_j = emit("HJOIN", [Arg("val", orig_jcol), Arg("val", rk2_use)], ndests=2)
        pre_li = pre_j.dests[0]
        pre_ri = pre_j.dests[1]

        # Pre-gather k_v and any columns gathered via li1
        pre_cache: Dict[int, int] = {}

        def get_pre(src_v: int) -> int:
            if src_v not in pre_cache:
                pre_cache[src_v] = emit("GATHER", [Arg("val", src_v), Arg("val", pre_li)]).dests[0]
            return pre_cache[src_v]

        left_k = get_pre(k_v)
        # Update j1's left key to left_k!
        j1.args[0] = Arg("val", left_k)

        # Remap every GATHER(s, li1) (except pos_ins!) to GATHER(get_pre(s), li1)
        for u in li1_uses:
            if u.op == "GATHER" and u is not pos_ins:
                u.args[0] = Arg("val", get_pre(u.args[0].value))

        # Now pos_v indexes into pre_li's rowset!
        # Replace GATHER(GATHER(col, pos_v), li2) -> GATHER(get_pre(col), pos_v)
        for gu in pos_uses:
            orig_col = gu.args[0].value
            pre_col = get_pre(orig_col)
            for u in list(uses.get(gu.dests[0], [])):
                if u is target_j2:
                    continue
                if u.op == "GATHER" and u.args[1].value == li2:
                    u.args[0] = Arg("val", pre_col)
                    u.args[1] = Arg("val", pos_v)

        # Replace GATHER(agg, li2) -> agg directly!
        for au in agg_uses:
            for u in list(uses.get(au.dests[0], [])):
                if u.op == "GATHER" and u.args[1].value == li2:
                    prog.replace_uses(u.dests[0], au.dests[0])
                    u.dead = True

        # Replace GATHER(rcol, ri2) -> GATHER(GATHER(rcol, pre_ri), pos_v) if ri2 was used
        for u in list(uses.get(ri2, [])):
            if u.op == "GATHER" and u.args[1].value == ri2:
                rcol = u.args[0].value
                pr_g = emit("GATHER", [Arg("val", rcol), Arg("val", pre_ri)]).dests[0]
                u.args[0] = Arg("val", pr_g)
                u.args[1] = Arg("val", pos_v)

        prog.instrs[ins_idx:ins_idx] = new_ins
        target_j2.dead = True
        changed = True
        break

    return changed


# ---------------------------------------------------------------------------
# Pass: Semi-Join Dedup Rewrite (q0005-style)
# ---------------------------------------------------------------------------

def _semi_join_dedup_rewrite(prog: SSAProgram) -> bool:
    """If HJOIN(L, R) -> (optional SORT+GATHERs) -> GROUP(key_of_L) -> GFIRST,
    and no columns from R survive past GFIRST, dedup R.rk BEFORE the join!
    """
    analyze(prog)
    uses = prog.build_uses()
    changed = False

    for g_ins in list(prog.instrs):
        if g_ins.dead or g_ins.op != "GROUP":
            continue
        g_v = g_ins.dests[0]
        g_uses = uses.get(g_v, [])
        # Must ONLY be used by a single GFIRST!
        if len(g_uses) != 1 or g_uses[0].op != "GFIRST":
            continue
        gf_ins = g_uses[0]
        gf_v = gf_ins.dests[0]
        gf_uses = uses.get(gf_v, [])
        if not gf_uses or any(u.op != "GATHER" or u.args[1].value != gf_v for u in gf_uses):
            continue

        # Trace GROUP's keys back through an optional SORT+GATHER layer to an HJOIN!
        g_keys = [a.value for a in g_ins.args]
        first_k_def = prog.val_def[g_keys[0]]
        sort_ins: Optional[SSAInstr] = None
        j_ins: Optional[SSAInstr] = None

        if first_k_def.op == "GATHER":
            idx_def = prog.val_def[first_k_def.args[1].value]
            if idx_def.op == "SORT" and all(
                prog.val_def[kv].op == "GATHER" and prog.val_def[kv].args[1].value == idx_def.dests[0]
                for kv in g_keys
            ):
                sort_ins = idx_def
                unwrapped_keys = [prog.val_def[kv].args[0].value for kv in g_keys]
            else:
                unwrapped_keys = g_keys
        else:
            unwrapped_keys = g_keys

        # Check unwrapped_keys are all GATHER(orig_col, li) from the SAME HJOIN j_ins!
        if not all(prog.val_def[kv].op == "GATHER" for kv in unwrapped_keys):
            continue
        j_li = prog.val_def[unwrapped_keys[0]].args[1].value
        j_candidate = prog.val_def[j_li]
        if j_candidate.op != "HJOIN" or j_candidate.dests[0] != j_li:
            continue
        if not all(prog.val_def[kv].args[1].value == j_li for kv in unwrapped_keys):
            continue
        j_ins = j_candidate
        j_ri = j_ins.dests[1]

        # Check that unwrapped_keys's original columns form a KEY of L's base table (on an unmodified/filtered rowset)
        orig_l_cols = [prog.val_def[kv].args[0].value for kv in unwrapped_keys]
        if not _cols_form_unique_key(prog, orig_l_cols):
            continue

        # Check that ALL GATHER(..., gf_v) columns come from L (via j_li, optionally through sort_ins), NOT from R (j_ri)!
        # And check sort_ins (if present) isn't required for OUT order unless L is already sorted by sort_ins!
        l_col_map: Dict[int, int] = {}  # post-gf gather dest -> orig L col
        ok = True
        for gu in gf_uses:
            src_v = gu.args[0].value
            if sort_ins is not None:
                sdef = prog.val_def[src_v]
                if sdef.op != "GATHER" or sdef.args[1].value != sort_ins.dests[0]:
                    ok = False
                    break
                src_v = sdef.args[0].value
            gdef = prog.val_def[src_v]
            if gdef.op != "GATHER" or gdef.args[1].value != j_li:
                ok = False
                break
            l_col_map[gu.dests[0]] = gdef.args[0].value
        if not ok:
            continue

        # Check if sort_ins's order is already satisfied by L's rowset, OR if OUT doesn't depend on sort_ins!
        if sort_ins is not None:
            l_rs = prog.val_def[orig_l_cols[0]].rowset
            # Map sort_ins keys back to orig L cols
            mapped_skeys: List[Tuple[int, bool, bool]] = []
            can_map = True
            for sk in sort_ins.args:
                sv, desc, nf = sk.value
                sdef = prog.val_def[sv]
                if sdef.op == "GATHER" and sdef.args[1].value == j_li:
                    mapped_skeys.append((sdef.args[0].value, desc, nf))
                else:
                    can_map = False
                    break
            if not (can_map and _is_rowset_sorted(prog, l_rs, mapped_skeys)):
                # Only safe if sort_ins isn't relied upon for OUT order — keep sort AFTER deduped join if needed, or drop if unordered!
                # Even simpler: keep sort_ins only if needed, or replace HJOIN R with deduped R and keep L clean!
                # Wait: if we dedup R before HJOIN, then HJOIN outputs L rows in L's order without duplicates!
                # If L wasn't already sorted by sort_ins, we can re-apply SORT after HJOIN if OUT needs order, OR drop GROUP+GFIRST!
                continue

        # Rewrite: dedup R's join key BEFORE HJOIN, replace all post-GFIRST gathers with GATHER(orig_L_col, j_li)!
        ins_idx = prog.index_of(j_ins)
        rk_v = j_ins.args[1].value
        dg = prog.make_instr("GROUP", [Arg("val", rk_v)])
        df = prog.make_instr("GFIRST", [Arg("val", dg.dests[0])])
        uniq_rk = prog.make_instr("GATHER", [Arg("val", rk_v), Arg("val", df.dests[0])])
        prog.instrs[ins_idx:ins_idx] = [dg, df, uniq_rk]
        j_ins.args[1] = Arg("val", uniq_rk.dests[0])

        for dest_v, orig_l_col in l_col_map.items():
            # Find gu
            gu = prog.val_def[dest_v]
            gu.args[0] = Arg("val", orig_l_col)
            gu.args[1] = Arg("val", j_li)
        g_ins.dead = True
        gf_ins.dead = True
        if sort_ins is not None:
            sort_ins.dead = True
        changed = True
        break

    return changed


def _cols_form_unique_key(prog: SSAProgram, col_vs: List[int]) -> bool:
    """Check if col_vs are columns of the same table (or filtered/sorted subset) forming a declared key."""
    if not col_vs:
        return False
    cur = list(col_vs)
    while all(prog.val_def[v].op == "GATHER" for v in cur):
        idxs = {prog.val_def[v].args[1].value for v in cur}
        if len(idxs) != 1:
            break
        idx_v = next(iter(idxs))
        if not _is_subset_or_perm_idx(prog, idx_v):
            break
        cur = [prog.val_def[v].args[0].value for v in cur]
    t_cols: List[Tuple[str, str]] = []
    for v in cur:
        vd = prog.val_def[v]
        if vd.op != "LOAD":
            return False
        t_cols.append(vd.args[0].value)
    tables = {t for t, _ in t_cols}
    if len(tables) != 1:
        return False
    tname = next(iter(tables))
    ts = prog.schemas.get(tname)
    if not ts:
        return False
    col_set = {c for _, c in t_cols}
    return any(set(k).issubset(col_set) for k in ts.keys)


# ---------------------------------------------------------------------------
# Pass: Filter Pushdown (AND splitting + push past HJOIN & SORT)
# ---------------------------------------------------------------------------

def _split_and_predicates(prog: SSAProgram, pred_v: int) -> List[int]:
    """Split IDX(AND(p1, p2)) into [p1, p2, ...] recursively (sound in 3VL!)."""
    ins = prog.val_def.get(pred_v)
    if ins and not ins.dead and ins.op == "AND" and ins.args[0].kind == "val" and ins.args[1].kind == "val":
        return _split_and_predicates(prog, ins.args[0].value) + _split_and_predicates(prog, ins.args[1].value)
    return [pred_v]


def _collect_expr_deps(prog: SSAProgram, root_v: int, stop_rowset_or_join: Set[int]) -> Tuple[bool, List[SSAInstr], Set[int]]:
    """Collect pure error-free element-wise DAG rooted at root_v down to leaf values."""
    visited: Set[int] = set()
    order: List[SSAInstr] = []
    leaves: Set[int] = set()

    def dfs(v: int) -> bool:
        if v in visited:
            return True
        if v in stop_rowset_or_join:
            leaves.add(v)
            return True
        ins = prog.val_def.get(v)
        if not ins or ins.dead:
            return False
        if ins.op == "FILL":
            visited.add(v)
            if ins.args[1].kind == "val" and not dfs(ins.args[1].value):
                return False
            order.append(ins)
            return True
        if ins.op == "GATHER":
            leaves.add(v)
            return True
        if ins.op in ERROR_FREE_ELEM_OPS and _is_error_free_on_types(prog, ins):
            visited.add(v)
            for a in ins.args:
                if a.kind == "val":
                    if not dfs(a.value):
                        return False
            order.append(ins)
            return True
        leaves.add(v)
        return True

    ok = dfs(root_v)
    return ok, order, leaves


def _clone_expr_with_map(prog: SSAProgram, order: List[SSAInstr], root_v: int, val_map: Dict[int, int]) -> Tuple[int, List[SSAInstr]]:
    cloned: List[SSAInstr] = []
    local_map = dict(val_map)
    for ins in order:
        if ins.dests[0] in local_map:
            continue
        new_args: List[Arg] = []
        for a in ins.args:
            if a.kind == "val":
                new_args.append(Arg("val", local_map[a.value]))
            else:
                new_args.append(a.clone())
        ni = prog.make_instr(ins.op, new_args, ndests=1)
        cloned.append(ni)
        local_map[ins.dests[0]] = ni.dests[0]
    return local_map[root_v], cloned


def fuse_idx_chains(prog: SSAProgram) -> bool:
    """Fuse i1 = IDX(p1) -> g = GATHER(col, i1) -> i2 = IDX(p2(g)) -> icomp = GATHER(i1, i2)
    into icomp = IDX(AND(p1, p2(col))) when p2 is pure error-free and i1 is only used for i2/icomp!
    """
    analyze(prog)
    uses = prog.build_uses()
    changed = False

    for icomp in list(prog.instrs):
        if icomp.dead or icomp.op != "GATHER":
            continue
        i1_v, i2_v = icomp.args[0].value, icomp.args[1].value
        i1_def = prog.val_def[i1_v]
        i2_def = prog.val_def[i2_v]
        if i1_def.dead or i2_def.dead or i1_def.op != "IDX" or i2_def.op != "IDX":
            continue
        p1_v = i1_def.args[0].value
        p2_v = i2_def.args[0].value
        ok_deps, expr_order, leaves = _collect_expr_deps(prog, p2_v, set())
        if not ok_deps or not leaves:
            continue
        leaf_defs = [prog.val_def[lv] for lv in leaves]
        if not all(ld.op == "GATHER" and ld.args[1].value == i1_v for ld in leaf_defs):
            continue
        # Ensure i1_v's rowset matches p1_v's rowset (always true) and icomp's only uses vs i1_v uses:
        # Check if i1_v is ONLY used by leaf_defs and icomp (or multiple GATHER(i1_v, i2_v))
        leaf_set = set(leaves)
        expr_ids = {ei.id for ei in expr_order} | {i2_def.id}
        i1_uses = uses.get(i1_v, [])
        if any(
            (u is not icomp) and not (u.op == "GATHER" and u.args[1].value == i1_v and all(uu.id in expr_ids for uu in uses.get(u.dests[0], [])))
            for u in i1_uses
        ):
            continue

        # Clone p2 onto p1's base columns, AND with p1, and replace icomp with IDX(AND(p1, p2_base))!
        vmap = {ld.dests[0]: ld.args[0].value for ld in leaf_defs}
        p2_base_v, pred_clones = _clone_expr_with_map(prog, expr_order, p2_v, vmap)
        and_ins = prog.make_instr("AND", [Arg("val", p1_v), Arg("val", p2_base_v)])
        new_idx = prog.make_instr("IDX", [Arg("val", and_ins.dests[0])])
        pos = prog.index_of(icomp)
        prog.instrs[pos:pos] = pred_clones + [and_ins, new_idx]
        prog.replace_uses(icomp.dests[0], new_idx.dests[0])
        icomp.dead = True
        changed = True
        break

    return changed


def push_filters(prog: SSAProgram) -> bool:
    """Push IDX filters below SORT and HJOIN (including individual AND-conjuncts)."""
    analyze(prog)
    uses = prog.build_uses()
    changed = False

    for idx_ins in list(prog.instrs):
        if idx_ins.dead or idx_ins.op != "IDX":
            continue
        idx_v = idx_ins.dests[0]
        pred_v = idx_ins.args[0].value
        idx_uses = uses.get(idx_v, [])

        # Try pushing whole pred_v first (past SORT or HJOIN)
        ok_deps, expr_order, leaves = _collect_expr_deps(prog, pred_v, set())
        if ok_deps and leaves:
            leaf_defs = [prog.val_def[lv] for lv in leaves]
            if all(ld.op == "GATHER" for ld in leaf_defs):
                idx_sources = {ld.args[1].value for ld in leaf_defs}
                if len(idx_sources) == 1:
                    src_idx_v = next(iter(idx_sources))
                    src_def = prog.val_def[src_idx_v]

                    # Case 2a: src_def is SORT! Push filter BEFORE SORT!
                    if src_def.op == "SORT" and all(u.op == "GATHER" for u in uses.get(src_idx_v, [])):
                        src_gathers = uses.get(src_idx_v, [])
                        expr_ids = {ei.id for ei in expr_order} | {idx_ins.id}
                        safe_sort_push = all(u.op == "GATHER" and u.args[1].value == idx_v for u in idx_uses)
                        if safe_sort_push:
                            for sg in src_gathers:
                                for u in uses.get(sg.dests[0], []):
                                    if u.id not in expr_ids and not (u.op == "GATHER" and u.args[1].value == idx_v):
                                        safe_sort_push = False
                                        break
                                if not safe_sort_push:
                                    break
                        if safe_sort_push:
                            sort_pos = prog.index_of(src_def)
                            vmap = {ld.dests[0]: ld.args[0].value for ld in leaf_defs}
                            new_pred_v, pred_clones = _clone_expr_with_map(prog, expr_order, pred_v, vmap)
                            pre_idx = prog.make_instr("IDX", [Arg("val", new_pred_v)])
                            pre_idx_v = pre_idx.dests[0]

                            g_cache: Dict[int, int] = {}
                            pre_gathers: List[SSAInstr] = []

                            def get_pre_g(orig_col: int) -> int:
                                if orig_col not in g_cache:
                                    gi = prog.make_instr("GATHER", [Arg("val", orig_col), Arg("val", pre_idx_v)])
                                    pre_gathers.append(gi)
                                    g_cache[orig_col] = gi.dests[0]
                                return g_cache[orig_col]

                            new_skeys: List[Arg] = []
                            for sk in src_def.args:
                                kv, desc, nf = sk.value
                                new_skeys.append(Arg("sort_key", (get_pre_g(kv), desc, nf)))
                            new_sort = prog.make_instr("SORT", new_skeys)

                            for iu in idx_uses:
                                sg = prog.val_def[iu.args[0].value]
                                if sg.op == "GATHER" and sg.args[1].value == src_idx_v:
                                    iu.args[0] = Arg("val", get_pre_g(sg.args[0].value))
                                    iu.args[1] = Arg("val", new_sort.dests[0])

                            prog.instrs[sort_pos:sort_pos] = pred_clones + [pre_idx] + pre_gathers + [new_sort]
                            idx_ins.dead = True
                            src_def.dead = True
                            changed = True
                            break

                    # Case 2b: src_def is HJOIN (whole pred_v on one side)!
                    if src_def.op == "HJOIN" and len(src_def.args) == 2:
                        li_v, ri_v = src_def.dests
                        side: Optional[int] = None
                        if all(ld.args[1].value == li_v for ld in leaf_defs):
                            side = 0
                        elif all(ld.args[1].value == ri_v for ld in leaf_defs):
                            side = 1
                        if side is not None:
                            side_idx_v = li_v if side == 0 else ri_v
                            other_idx_v = ri_v if side == 0 else li_v
                            expr_ids = {ei.id for ei in expr_order} | {idx_ins.id}
                            all_j_gathers = uses.get(li_v, []) + uses.get(ri_v, [])
                            if (
                                all(u.op == "GATHER" for u in all_j_gathers)
                                and all(u.op == "GATHER" and u.args[1].value == idx_v for u in idx_uses)
                                and all(
                                    all(uu.id in expr_ids or (uu.op == "GATHER" and uu.args[1].value == idx_v) for uu in uses.get(jg.dests[0], []))
                                    for jg in all_j_gathers
                                )
                            ):
                                j_pos = prog.index_of(src_def)
                                vmap = {ld.dests[0]: ld.args[0].value for ld in leaf_defs}
                                new_pred_v, pred_clones = _clone_expr_with_map(prog, expr_order, pred_v, vmap)
                                pre_idx = prog.make_instr("IDX", [Arg("val", new_pred_v)])
                                pre_idx_v = pre_idx.dests[0]

                                pre_gathers: List[SSAInstr] = []
                                g_cache = {}

                                def get_side_g(orig_col: int) -> int:
                                    if orig_col not in g_cache:
                                        gi = prog.make_instr("GATHER", [Arg("val", orig_col), Arg("val", pre_idx_v)])
                                        pre_gathers.append(gi)
                                        g_cache[orig_col] = gi.dests[0]
                                    return g_cache[orig_col]

                                src_def.args[side] = Arg("val", get_side_g(src_def.args[side].value))
                                for iu in idx_uses:
                                    jg = prog.val_def[iu.args[0].value]
                                    if jg.op == "GATHER" and jg.args[1].value == side_idx_v:
                                        iu.args[0] = Arg("val", get_side_g(jg.args[0].value))
                                        iu.args[1] = Arg("val", side_idx_v)
                                    elif jg.op == "GATHER" and jg.args[1].value == other_idx_v:
                                        iu.args[0] = Arg("val", jg.args[0].value)
                                        iu.args[1] = Arg("val", other_idx_v)

                                prog.instrs[j_pos:j_pos] = pred_clones + [pre_idx] + pre_gathers
                                idx_ins.dead = True
                                changed = True
                                break

        # Case 3: Split AND-conjuncts and push any conjunct that touches ONE side of an HJOIN!
        parts = _split_and_predicates(prog, pred_v)
        if len(parts) > 1 and all(u.op == "GATHER" and u.args[1].value == idx_v for u in idx_uses):
            # Find the HJOIN that owns the leaves of parts
            all_ok, full_order, full_leaves = _collect_expr_deps(prog, pred_v, set())
            if all_ok and full_leaves and all(prog.val_def[lv].op == "GATHER" for lv in full_leaves):
                j_cands = {prog.val_def[lv].args[1].value for lv in full_leaves}
                j_instrs = {prog.val_def[jv].id: prog.val_def[jv] for jv in j_cands}
                if len(j_instrs) == 1:
                    j_src = next(iter(j_instrs.values()))
                    if j_src.op == "HJOIN" and len(j_src.args) == 2:
                        li_v, ri_v = j_src.dests
                        all_j_gathers = uses.get(li_v, []) + uses.get(ri_v, [])
                        full_expr_ids = {ei.id for ei in full_order} | {idx_ins.id}
                        if (
                            all(u.op == "GATHER" for u in all_j_gathers)
                            and all(
                                all(uu.id in full_expr_ids or (uu.op == "GATHER" and uu.args[1].value == idx_v) for uu in uses.get(jg.dests[0], []))
                                for jg in all_j_gathers
                            )
                        ):
                            # Check each part: does it belong purely to side 0 (li_v) or side 1 (ri_v)?
                            push_side0: List[int] = []
                            push_side1: List[int] = []
                            rem_parts: List[int] = []
                            for pv in parts:
                                ok_p, _, p_leaves = _collect_expr_deps(prog, pv, set())
                                if ok_p and p_leaves and all(prog.val_def[lv].op == "GATHER" for lv in p_leaves):
                                    p_idxs = {prog.val_def[lv].args[1].value for lv in p_leaves}
                                    if p_idxs == {li_v}:
                                        push_side0.append(pv)
                                        continue
                                    elif p_idxs == {ri_v}:
                                        push_side1.append(pv)
                                        continue
                                rem_parts.append(pv)

                            if push_side0 or push_side1:
                                j_pos = prog.index_of(j_src)
                                pre_all: List[SSAInstr] = []

                                def push_list_to_side(plist: List[int], side: int) -> None:
                                    if not plist:
                                        return
                                    side_idx_v = li_v if side == 0 else ri_v
                                    # Build AND of plist on side's orig cols
                                    cloned_preds: List[int] = []
                                    for pv in plist:
                                        ok_p, p_ord, p_leaves = _collect_expr_deps(prog, pv, set())
                                        vmap = {lv: prog.val_def[lv].args[0].value for lv in p_leaves}
                                        npv, pcl = _clone_expr_with_map(prog, p_ord, pv, vmap)
                                        pre_all.extend(pcl)
                                        cloned_preds.append(npv)
                                    comb = cloned_preds[0]
                                    for nxt in cloned_preds[1:]:
                                        ai = prog.make_instr("AND", [Arg("val", comb), Arg("val", nxt)])
                                        pre_all.append(ai)
                                        comb = ai.dests[0]
                                    pidx = prog.make_instr("IDX", [Arg("val", comb)])
                                    pre_all.append(pidx)
                                    pidx_v = pidx.dests[0]

                                    g_cache: Dict[int, int] = {}

                                    def get_sg(orig_col: int) -> int:
                                        if orig_col not in g_cache:
                                            gi = prog.make_instr("GATHER", [Arg("val", orig_col), Arg("val", pidx_v)])
                                            pre_all.append(gi)
                                            g_cache[orig_col] = gi.dests[0]
                                        return g_cache[orig_col]

                                    j_src.args[side] = Arg("val", get_sg(j_src.args[side].value))
                                    # Update all GATHER(orig, side_idx_v) to GATHER(get_sg(orig), side_idx_v)
                                    for jg in all_j_gathers:
                                        if jg.args[1].value == side_idx_v:
                                            jg.args[0] = Arg("val", get_sg(jg.args[0].value))

                                push_list_to_side(push_side0, 0)
                                push_list_to_side(push_side1, 1)

                                prog.instrs[j_pos:j_pos] = pre_all
                                if rem_parts:
                                    # Replace idx_ins's pred with AND of rem_parts
                                    rem_comb = rem_parts[0]
                                    idx_pos = prog.index_of(idx_ins)
                                    rem_instrs: List[SSAInstr] = []
                                    for nxt in rem_parts[1:]:
                                        ai = prog.make_instr("AND", [Arg("val", rem_comb), Arg("val", nxt)])
                                        rem_instrs.append(ai)
                                        rem_comb = ai.dests[0]
                                    prog.instrs[idx_pos:idx_pos] = rem_instrs
                                    idx_ins.args[0] = Arg("val", rem_comb)
                                else:
                                    for iu in idx_uses:
                                        jg = prog.val_def[iu.args[0].value]
                                        iu.args[0] = Arg("val", jg.args[0].value)
                                        iu.args[1] = Arg("val", jg.args[1].value)
                                    idx_ins.dead = True
                                changed = True
                                break

    return changed


# ---------------------------------------------------------------------------
# Pass: Join Reordering (Left-Deep Key-Join Commutation + Star/Chain Reorder)
# ---------------------------------------------------------------------------

def _estimate_cardinality(prog: SSAProgram, val_v: int) -> float:
    """Heuristic row-count estimate from schema.json stats (ONLY used for cost ordering!)."""
    ins = prog.val_def.get(val_v)
    if not ins:
        return 100.0
    if ins.op == "LOAD":
        t, _ = ins.args[0].value
        ts = prog.schemas.get(t)
        return float(max(1, ts.stat_rows)) if ts else 100.0
    if ins.op == "GATHER":
        idx_def = prog.val_def[ins.args[1].value]
        base_n = _estimate_cardinality(prog, ins.args[0].value)
        if idx_def.op == "IDX":
            sel = _estimate_pred_sel(prog, idx_def.args[0].value)
            return max(0.5, base_n * sel)
        if idx_def.op == "SLICE":
            return min(base_n, float(idx_def.args[1].value))
        if idx_def.op == "TOPK":
            return min(base_n, float(idx_def.args[0].value))
        if idx_def.op == "GFIRST":
            # Estimate distinct count if GROUP has 1 key
            g_def = prog.val_def[idx_def.args[0].value]
            if g_def.op == "GROUP" and len(g_def.args) == 1:
                return _estimate_distinct(prog, g_def.args[0].value, base_n)
            return max(1.0, base_n * 0.5)
        return base_n
    return 100.0


def _estimate_distinct(prog: SSAProgram, val_v: int, base_n: float) -> float:
    ins = prog.val_def.get(val_v)
    if ins and ins.op == "LOAD":
        t, c = ins.args[0].value
        ts = prog.schemas.get(t)
        if ts and c in ts.stat_cols:
            return float(max(1, ts.stat_cols[c].get("distinct", int(base_n))))
    if ins and ins.op == "GATHER":
        return min(base_n, _estimate_distinct(prog, ins.args[0].value, base_n))
    return max(1.0, base_n * 0.5)


def _estimate_pred_sel(prog: SSAProgram, pred_v: int) -> float:
    ins = prog.val_def.get(pred_v)
    if not ins:
        return 0.5
    if ins.op == "AND":
        s1 = _estimate_pred_sel(prog, ins.args[0].value) if ins.args[0].kind == "val" else 0.5
        s2 = _estimate_pred_sel(prog, ins.args[1].value) if ins.args[1].kind == "val" else 0.5
        return max(0.01, s1 * s2)
    if ins.op == "OR":
        s1 = _estimate_pred_sel(prog, ins.args[0].value) if ins.args[0].kind == "val" else 0.5
        s2 = _estimate_pred_sel(prog, ins.args[1].value) if ins.args[1].kind == "val" else 0.5
        return min(1.0, s1 + s2 - s1 * s2)
    if ins.op in ("EQ", "IS"):
        return 0.15
    if ins.op in ("LT", "LE", "GT", "GE"):
        return 0.33
    return 0.5


def _commute_left_deep_key_joins(prog: SSAProgram) -> bool:
    """For left-deep join chains ((L ⋈ R1) ⋈ R2) where each R_k joins on a unique key
    (at most 1 match per left row, no NULLEQ), reorder R_1..R_m by smallest selectivity first!
    This preserves the EXACT row order of L (even with ties!).
    """
    analyze(prog)
    uses = prog.build_uses()
    changed = False

    for j2 in list(prog.instrs):
        if j2.dead or j2.op != "HJOIN" or len(j2.args) != 2:
            continue
        lk2 = j2.args[0].value
        rk2 = j2.args[1].value
        lk2_def = prog.val_def[lk2]
        if lk2_def.op != "GATHER":
            continue
        j1_li_or_ri = lk2_def.args[1].value
        j1 = prog.val_def[j1_li_or_ri]
        if j1.op != "HJOIN" or len(j1.args) != 2:
            continue
        # j1's left side is j1.dests[0], right side is j1.dests[1]
        j1_li, j1_ri = j1.dests
        # Check that BOTH rk1 and rk2 are unique keys (so each preserves L's exact order and at most 1 match!)
        rk1 = j1.args[1].value
        if not (_is_val_unique(prog, rk1) and _is_val_unique(prog, rk2)):
            continue
        # Check lk2 came from j1_li (so lk2 is an L column, independent of R1!)
        if lk2_def.args[1].value != j1_li:
            continue
        # Also ensure rk2 has no dependency on j1 (can be hoisted before j1 if swapped)
        if j1.id in _collect_cone(prog, rk2):
            continue

        # Check all uses of j1_li and j1_ri ONLY feed j2 (via GATHERs into lk2 or GATHER(..., j2_li))
        j1_gathers = uses.get(j1_li, []) + uses.get(j1_ri, [])
        if not all(u.op == "GATHER" for u in j1_gathers):
            continue
        j2_li, j2_ri = j2.dests
        ok_chain = True
        for jg in j1_gathers:
            for u in uses.get(jg.dests[0], []):
                if u is j2:
                    continue
                if not (u.op == "GATHER" and u.args[1].value == j2_li):
                    ok_chain = False
                    break
            if not ok_chain:
                break
        if not ok_chain:
            continue

        # Estimate selectivity: join reduction factor = est_rows(R_k) / max(1, est_distinct(rk_k))?
        # Wait: if R_k was filtered (e.g. orders_filt has 1 row out of 30, while products has 8 rows out of 8):
        # Match probability ~ est_rows(R_k) / base_table_rows(R_k) * (est_distinct_R / est_distinct_L)
        def join_sel(r_key_v: int) -> float:
            est_r = _estimate_cardinality(prog, r_key_v)
            # Find base table rows of r_key_v
            cur = r_key_v
            while prog.val_def[cur].op == "GATHER":
                cur = prog.val_def[cur].args[0].value
            base_r = _estimate_cardinality(prog, cur)
            return est_r / max(1.0, base_r)

        sel1 = join_sel(rk1)
        sel2 = join_sel(rk2)
        if sel2 + 1e-9 < sel1 * 0.8:
            _try_move_before(prog, rk2, j1)
            # Swap R1 and R2!
            # New j1: HJOIN new_li1, new_ri1, lk2_orig, rk2
            # New j2: HJOIN new_li2, new_ri2, GATHER(lk1_orig, new_li1), rk1
            lk1_orig = j1.args[0].value
            lk2_orig = lk2_def.args[0].value

            j1_pos = prog.index_of(j1)
            new_j1 = prog.make_instr("HJOIN", [Arg("val", lk2_orig), Arg("val", rk2)], ndests=2)
            new_lk1 = prog.make_instr("GATHER", [Arg("val", lk1_orig), Arg("val", new_j1.dests[0])])
            new_j2 = prog.make_instr("HJOIN", [Arg("val", new_lk1.dests[0]), Arg("val", rk1)], ndests=2)

            # Update downstream GATHER(..., j2_li) and GATHER(..., j2_ri):
            for u in list(uses.get(j2_li, [])):
                if u.op == "GATHER" and u.args[1].value == j2_li:
                    jg = prog.val_def[u.args[0].value]
                    if jg.op == "GATHER" and jg.args[1].value == j1_li:
                        # L column -> GATHER(GATHER(orig_l, new_li1), new_li2)
                        orig_l = jg.args[0].value
                        g_mid = prog.make_instr("GATHER", [Arg("val", orig_l), Arg("val", new_j1.dests[0])])
                        prog.instrs.insert(prog.index_of(j2), g_mid)
                        u.args[0] = Arg("val", g_mid.dests[0])
                        u.args[1] = Arg("val", new_j2.dests[0])
                    elif jg.op == "GATHER" and jg.args[1].value == j1_ri:
                        # R1 column -> GATHER(orig_r1, new_ri2)
                        orig_r1 = jg.args[0].value
                        u.args[0] = Arg("val", orig_r1)
                        u.args[1] = Arg("val", new_j2.dests[1])

            for u in list(uses.get(j2_ri, [])):
                if u.op == "GATHER" and u.args[1].value == j2_ri:
                    # R2 column -> GATHER(GATHER(orig_r2, new_ri1), new_li2)
                    orig_r2 = u.args[0].value
                    g_mid = prog.make_instr("GATHER", [Arg("val", orig_r2), Arg("val", new_j1.dests[1])])
                    prog.instrs.insert(prog.index_of(j2), g_mid)
                    u.args[0] = Arg("val", g_mid.dests[0])
                    u.args[1] = Arg("val", new_j2.dests[0])

            prog.instrs[j1_pos:j1_pos] = [new_j1, new_lk1, new_j2]
            j1.dead = True
            j2.dead = True
            changed = True
            break

    return changed


def _reorder_unordered_join_pair(prog: SSAProgram) -> bool:
    """When order doesn't matter (no SORT/TOPK downstream), orient HJOIN so smaller/filtered side
    drives or commute ((A ⋈ B) ⋈ C) -> ((A ⋈ C) ⋈ B) when C is much more selective and joins A!
    Also handles ((L ⋈ R1) ⋈ R2) where R1 is NOT a key (like q0004!) if order is dead.
    """
    analyze(prog)
    uses = prog.build_uses()
    changed = False

    # Find joins whose outputs ONLY reach GALL/GROUP(GCOUNT/GSUM/GCOUNTV) or unordered OUT
    for j2 in list(prog.instrs):
        if j2.dead or j2.op != "HJOIN" or len(j2.args) != 2:
            continue
        lk2 = j2.args[0].value
        rk2 = j2.args[1].value
        lk2_def = prog.val_def[lk2]
        if lk2_def.op != "GATHER":
            continue
        j1_idx = lk2_def.args[1].value
        j1 = prog.val_def[j1_idx]
        if j1.op != "HJOIN" or len(j1.args) != 2:
            continue
        if not _is_join_output_order_free(prog, j2, uses):
            continue

        j1_li, j1_ri = j1.dests
        lk1, rk1 = j1.args[0].value, j1.args[1].value
        if j1.id in _collect_cone(prog, rk2):
            continue

        # Check j1 ONLY feeds j2
        j1_gathers = uses.get(j1_li, []) + uses.get(j1_ri, [])
        if not all(u.op == "GATHER" for u in j1_gathers):
            continue
        j2_li, j2_ri = j2.dests
        ok_chain = True
        for jg in j1_gathers:
            for u in uses.get(jg.dests[0], []):
                if u is j2:
                    continue
                if not (u.op == "GATHER" and u.args[1].value == j2_li):
                    ok_chain = False
                    break
            if not ok_chain:
                break
        if not ok_chain:
            continue

        # Compare selectivity of (j1's side not used by lk2) vs rk2
        # Case A: lk2 came from j1_li (so j2 joins L with R2) -> compare sel(R2) vs sel(R1)
        # Case B: lk2 came from j1_ri (so j2 joins R1 with R2) -> we can still put R1 ⋈ R2 BEFORE L if (R1 ⋈ R2) is smaller than (L ⋈ R1)!
        if lk2_def.args[1].value == j1_li:
            est_j1_out = min(_estimate_cardinality(prog, lk1), _estimate_cardinality(prog, rk1))
            # If R2 is filtered/smaller than R1 (e.g. R2 is filtered orders or categories), swap!
            def join_sel(r_key_v: int) -> float:
                est_r = _estimate_cardinality(prog, r_key_v)
                cur = r_key_v
                while prog.val_def[cur].op == "GATHER":
                    cur = prog.val_def[cur].args[0].value
                base_r = _estimate_cardinality(prog, cur)
                return est_r / max(1.0, base_r)

            if join_sel(rk2) + 1e-9 < join_sel(rk1) * 0.8 or _estimate_cardinality(prog, rk2) * 1.5 < est_j1_out:
                _try_move_before(prog, rk2, j1)
                lk2_orig = lk2_def.args[0].value
                j1_pos = prog.index_of(j1)
                new_j1 = prog.make_instr("HJOIN", [Arg("val", lk2_orig), Arg("val", rk2)], ndests=2)
                new_lk1 = prog.make_instr("GATHER", [Arg("val", lk1), Arg("val", new_j1.dests[0])])
                new_j2 = prog.make_instr("HJOIN", [Arg("val", new_lk1.dests[0]), Arg("val", rk1)], ndests=2)

                for u in list(uses.get(j2_li, [])):
                    if u.op == "GATHER" and u.args[1].value == j2_li:
                        jg = prog.val_def[u.args[0].value]
                        if jg.op == "GATHER" and jg.args[1].value == j1_li:
                            g_mid = prog.make_instr("GATHER", [Arg("val", jg.args[0].value), Arg("val", new_j1.dests[0])])
                            prog.instrs.insert(prog.index_of(j2), g_mid)
                            u.args[0] = Arg("val", g_mid.dests[0])
                            u.args[1] = Arg("val", new_j2.dests[0])
                        elif jg.op == "GATHER" and jg.args[1].value == j1_ri:
                            u.args[0] = Arg("val", jg.args[0].value)
                            u.args[1] = Arg("val", new_j2.dests[1])

                for u in list(uses.get(j2_ri, [])):
                    if u.op == "GATHER" and u.args[1].value == j2_ri:
                        g_mid = prog.make_instr("GATHER", [Arg("val", u.args[0].value), Arg("val", new_j1.dests[1])])
                        prog.instrs.insert(prog.index_of(j2), g_mid)
                        u.args[0] = Arg("val", g_mid.dests[0])
                        u.args[1] = Arg("val", new_j2.dests[0])

                prog.instrs[j1_pos:j1_pos] = [new_j1, new_lk1, new_j2]
                j1.dead = True
                j2.dead = True
                changed = True
                break

        elif lk2_def.args[1].value == j1_ri:
            # ((L ⋈ R1) ⋈ R2) where j2 joins R1.col with R2!
            # Reassociate to (L ⋈ (R1 ⋈ R2)) when est(R1)*sel(R2) < est(L)*sel(R1)!
            est_l = _estimate_cardinality(prog, lk1)
            est_r1 = _estimate_cardinality(prog, rk1)
            est_r2 = _estimate_cardinality(prog, rk2)
            if max(est_r1, est_r2) * 1.2 < est_l:
                r1_col_for_r2 = lk2_def.args[0].value
                if j1.id in _collect_cone(prog, r1_col_for_r2):
                    continue
                _try_move_before(prog, rk2, j1)
                _try_move_before(prog, r1_col_for_r2, j1)
                j1_pos = prog.index_of(j1)
                new_j_r1r2 = prog.make_instr("HJOIN", [Arg("val", r1_col_for_r2), Arg("val", rk2)], ndests=2)
                new_rk1 = prog.make_instr("GATHER", [Arg("val", rk1), Arg("val", new_j_r1r2.dests[0])])
                new_j_top = prog.make_instr("HJOIN", [Arg("val", lk1), Arg("val", new_rk1.dests[0])], ndests=2)

                for u in list(uses.get(j2_li, [])):
                    if u.op == "GATHER" and u.args[1].value == j2_li:
                        jg = prog.val_def[u.args[0].value]
                        if jg.op == "GATHER" and jg.args[1].value == j1_li:
                            u.args[0] = Arg("val", jg.args[0].value)
                            u.args[1] = Arg("val", new_j_top.dests[0])
                        elif jg.op == "GATHER" and jg.args[1].value == j1_ri:
                            g_mid = prog.make_instr("GATHER", [Arg("val", jg.args[0].value), Arg("val", new_j_r1r2.dests[0])])
                            prog.instrs.insert(prog.index_of(j2), g_mid)
                            u.args[0] = Arg("val", g_mid.dests[0])
                            u.args[1] = Arg("val", new_j_top.dests[1])

                for u in list(uses.get(j2_ri, [])):
                    if u.op == "GATHER" and u.args[1].value == j2_ri:
                        g_mid = prog.make_instr("GATHER", [Arg("val", u.args[0].value), Arg("val", new_j_r1r2.dests[1])])
                        prog.instrs.insert(prog.index_of(j2), g_mid)
                        u.args[0] = Arg("val", g_mid.dests[0])
                        u.args[1] = Arg("val", new_j_top.dests[1])

                prog.instrs[j1_pos:j1_pos] = [new_j_r1r2, new_rk1, new_j_top]
                j1.dead = True
                j2.dead = True
                changed = True
                break

    return changed


def _is_join_output_order_free(prog: SSAProgram, j_ins: SSAInstr, uses: Dict[int, List[SSAInstr]]) -> bool:
    """True if j_ins's row order does not affect OUT (e.g., feeds GALL+GSUM/GCOUNT or unordered OUT)."""
    queue = list(j_ins.dests)
    seen = set(queue)
    out_set = set(prog.out_args)
    while queue:
        cur = queue.pop()
        if cur in out_set:
            return False  # Direct join output order could be inspected if another SORT existed; wait, if NO sort in whole program, OUT is unordered, but keep safe!
        for u in uses.get(cur, []):
            uop = u.op
            if uop == "GALL":
                for gu in uses.get(u.dests[0], []):
                    if gu.op not in ("GCOUNT", "GCOUNTV", "GSUM"):
                        return False
                continue
            elif uop in ("GCOUNT", "GCOUNTV", "GSUM"):
                continue
            elif uop in ("HJOIN", "NLJOIN"):
                for d in u.dests:
                    if d not in seen:
                        queue.append(d)
                        seen.add(d)
            elif uop in ("GATHER", "IDX", "IOTA", "FILL") or uop in ALL_ELEM_OPS:
                if u.dests[0] not in seen:
                    queue.append(u.dests[0])
                    seen.add(u.dests[0])
            else:
                return False
    return True


# ---------------------------------------------------------------------------
# Pass: SORT + IOTA + SLICE K -> TOPK K
# ---------------------------------------------------------------------------

def rewrite_sort_slice_to_topk(prog: SSAProgram) -> bool:
    analyze(prog)
    uses = prog.build_uses()
    changed = False

    for s_ins in list(prog.instrs):
        if s_ins.dead or s_ins.op != "SORT":
            continue
        sort_v = s_ins.dests[0]
        s_uses = uses.get(sort_v, [])
        if not s_uses or any(u.op != "GATHER" or u.args[1].value != sort_v for u in s_uses):
            continue
        # Check if all gathers of sort_v ONLY feed:
        # - IOTA -> SLICE(_, k) -> GATHER(..., sl)
        # - or directly GATHER(..., sl) where sl = SLICE(IOTA(gathered), k)
        gather_vs = {u.dests[0] for u in s_uses}
        slice_ins_found: Optional[SSAInstr] = None
        iota_ins_found: Optional[SSAInstr] = None
        ok = True
        for gv in gather_vs:
            for u in uses.get(gv, []):
                if u.op == "IOTA" and len(uses.get(u.dests[0], [])) == 1:
                    sl = uses[u.dests[0]][0]
                    if sl.op == "SLICE":
                        if slice_ins_found is None:
                            slice_ins_found = sl
                            iota_ins_found = u
                        elif slice_ins_found is not sl:
                            ok = False
                        continue
                if u.op == "GATHER" and u.args[0].value == gv:
                    # Must be indexed by slice_ins_found (verified below)
                    continue
                ok = False
                break
            if not ok:
                break
        if not ok or slice_ins_found is None or iota_ins_found is None:
            continue

        sl_v = slice_ins_found.dests[0]
        k_n = slice_ins_found.args[1].value
        # Verify every GATHER on gather_vs (other than IOTA) uses sl_v!
        for gv in gather_vs:
            for u in uses.get(gv, []):
                if u is iota_ins_found:
                    continue
                if not (u.op == "GATHER" and u.args[1].value == sl_v):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue

        # Rewrite SORT -> TOPK k_n, and replace sl_v with TOPK dest!
        # And bypass intermediate GATHER(orig, sort_v) -> GATHER(orig, topk_v) directly!
        s_ins.op = "TOPK"
        s_ins.args = [Arg("int_lit", k_n)] + list(s_ins.args)
        topk_v = s_ins.dests[0]
        for gv in gather_vs:
            orig_col = prog.val_def[gv].args[0].value
            for u in list(uses.get(gv, [])):
                if u is iota_ins_found:
                    continue
                if u.op == "GATHER" and u.args[1].value == sl_v:
                    u.args[0] = Arg("val", orig_col)
                    u.args[1] = Arg("val", topk_v)
            prog.val_def[gv].dead = True
        iota_ins_found.dead = True
        slice_ins_found.dead = True
        changed = True
        break

    return changed


# ---------------------------------------------------------------------------
# Pass: Defer Pure Error-Free Projections Past IDX / TOPK / SLICE
# ---------------------------------------------------------------------------

def defer_gathers_through_pure_ops(prog: SSAProgram) -> bool:
    """Rewrite GATHER(pure_op(a, ...), idx) -> pure_op(GATHER(a, idx), ...) when idx is IDX/TOPK/SLICE."""
    any_changed = False
    while True:
        analyze(prog)
        uses = prog.build_uses()
        changed = False
        for g_ins in list(prog.instrs):
            if g_ins.dead or g_ins.op != "GATHER":
                continue
            src_v, idx_v = g_ins.args[0].value, g_ins.args[1].value
            idx_def = prog.val_def[idx_v]
            can_defer = idx_def.op in ("IDX", "TOPK", "SLICE") or (
                idx_def.op == "HJOIN"
                and len(idx_def.args) == 2
                and idx_def.dests[0] == idx_v
                and _is_val_unique(prog, idx_def.args[1].value)
            )
            if not can_defer:
                continue
            src_def = prog.val_def[src_v]
            if src_def.dead or src_def.op not in ERROR_FREE_ELEM_OPS:
                continue
            if not _is_error_free_on_types(prog, src_def):
                continue
            if len(uses.get(src_v, [])) != 1:
                continue

            ins_pos = prog.index_of(g_ins)
            new_ins: List[SSAInstr] = []
            new_args: List[Arg] = []
            for a in src_def.args:
                if a.kind == "val":
                    ga = prog.make_instr("GATHER", [Arg("val", a.value), Arg("val", idx_v)])
                    new_ins.append(ga)
                    new_args.append(Arg("val", ga.dests[0]))
                else:
                    new_args.append(a.clone())
            re_op = prog.make_instr(src_def.op, new_args)
            new_ins.append(re_op)
            prog.instrs[ins_pos:ins_pos] = new_ins
            prog.replace_uses(g_ins.dests[0], re_op.dests[0])
            g_ins.dead = True
            src_def.dead = True
            changed = True
            any_changed = True
            break
        if not changed:
            break
    return any_changed


# ---------------------------------------------------------------------------
# Pass Driver
# ---------------------------------------------------------------------------

def toposort_ssa(prog: SSAProgram) -> None:
    """Ensure every live SSA instruction appears after all definitions it uses,
    preserving existing relative order whenever dependencies permit.
    """
    import heapq

    live = [ins for ins in prog.instrs if not ins.dead]
    pos_map = {ins.id: idx for idx, ins in enumerate(live)}
    out_ins: Optional[SSAInstr] = None
    nodes: List[SSAInstr] = []
    for ins in live:
        if ins.op == "OUT":
            out_ins = ins
        else:
            nodes.append(ins)

    node_by_id = {ins.id: ins for ins in nodes}
    indeg: Dict[int, int] = {ins.id: 0 for ins in nodes}
    adj: Dict[int, List[int]] = {ins.id: [] for ins in nodes}

    for ins in nodes:
        deps: Set[int] = set()
        for a in ins.args:
            if a.kind == "val":
                d_ins = prog.val_def.get(a.value)
                if d_ins and not d_ins.dead and d_ins.id in node_by_id and d_ins.id != ins.id:
                    deps.add(d_ins.id)
            elif a.kind == "sort_key":
                d_ins = prog.val_def.get(a.value[0])
                if d_ins and not d_ins.dead and d_ins.id in node_by_id and d_ins.id != ins.id:
                    deps.add(d_ins.id)
        indeg[ins.id] = len(deps)
        for did in deps:
            adj[did].append(ins.id)

    heap: List[Tuple[int, int]] = [(pos_map[ins.id], ins.id) for ins in nodes if indeg[ins.id] == 0]
    heapq.heapify(heap)
    ordered: List[SSAInstr] = []
    while heap:
        _, nid = heapq.heappop(heap)
        ordered.append(node_by_id[nid])
        for nxt in adj[nid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, (pos_map[nxt], nxt))

    if len(ordered) == len(nodes):
        if out_ins is not None:
            ordered.append(out_ins)
        prog.instrs = ordered


def optimize_program(prog_text: str, schema_obj: Dict[str, Any]) -> str:
    try:
        parsed = minivm_ref.parse_program(prog_text)
        schemas = parse_schema(schema_obj)
        prog = SSAProgram.from_parsed(parsed, schemas)
    except Exception:
        return prog_text

    for _ in range(25):
        changed = False
        changed |= run_dce(prog)
        changed |= fold_and_cse(prog)
        changed |= eliminate_dead_sorts(prog)
        changed |= _rewrite_self_join_aggs_and_topk(prog)
        changed |= _push_unique_join_before_self_join(prog)
        changed |= _semi_join_dedup_rewrite(prog)
        changed |= fuse_idx_chains(prog)
        changed |= push_filters(prog)
        toposort_ssa(prog)
        changed |= _commute_left_deep_key_joins(prog)
        changed |= _reorder_unordered_join_pair(prog)
        toposort_ssa(prog)
        changed |= rewrite_sort_slice_to_topk(prog)
        changed |= defer_gathers_through_pure_ops(prog)
        changed |= run_dce(prog)
        if not changed:
            break

    # Final cleanup pass
    fold_and_cse(prog)
    run_dce(prog)
    toposort_ssa(prog)
    return prog.to_text()
