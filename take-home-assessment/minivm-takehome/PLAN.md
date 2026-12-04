# MiniVM Optimizer & Evaluator: Multi-Day / Unlimited-Compute Plan

This document outlines how we would evolve `./optimize` and `./evaluate` given several days of engineering time and unlimited compute/tokens.

---

## 1. Relational Lifting & Equality Saturation (E-Graphs)

Right now, `./optimize` applies a fixed-point loop of SSA peephole, algebraic, constraint, self-join, filter-pushdown, join-commutation, and `TOPK` passes. While fast (~3–27 ms per query) and effective (61.3% cycle reduction across our evaluation suite and 73.1% across `q0001`–`q0008`), pass ordering can still miss interactions between join associativity, projection deferral, and grouping rewrites.

With more time and compute, we would:
1. **Decompile MiniVM SSA to a Relational + Expression IR**:
   - Reconstruct logical operators (`Scan`, `Select`, `Project`, `EquiJoin`, `SemiJoin`, `GroupAgg`, `Sort`, `TopK`) from `LOAD`/`IDX`/`GATHER`/`HJOIN`/`GROUP` idioms.
   - Track exact **rowset equivalence**, **uniqueness / functional dependencies** (from `key`, `refs`, and `GROUP` keys), **sort order guarantees** (`sorted` constraints, `SORT`/`TOPK`, and order-preserving key joins), and **error safety domains** (`not_null`, `check` bounds, divisor-non-zero proofs).
2. **Equality Saturation (E-Graph Optimization)**:
   - Encode algebraic, relational, and MiniVM-specific rewrites in an e-graph (e.g. `egg`-style saturation) so rules like filter splitting/pushdown, join commutativity/associativity, `GATHER` deferral, and self-join elimination compose without phase-ordering conflicts.
   - Extract the minimum-cost plan using an analytical **MiniVM Cycle Cost Model** directly mirroring `docs/cycles.md` (base `4`, element-wise per-row + UTF-8 string byte costs, merge-sort comparison counts, `TOPK` insertion/shift costs, `HJOIN` vs `NLJOIN`, and `GROUP` costs).

---

## 2. Full Cost-Based Join Enumeration & Cardinality Estimation

1. **DP / DPhyp Join Ordering**:
   - Enumerate all connected join trees (left-deep and bushy) for arbitrary join graphs, respecting ordering constraints when `SORT`/`TOPK` ties could be affected and reordering freely when order is irrelevant or keys eliminate ties.
2. **Histogram & Common-Value Selectivity Estimation**:
   - Use `schema.json` `stats` (`rows`, `nulls`, `distinct`, `min`, `max`, `common`, 10-bucket `histogram`, `avg_bytes`) for range predicates (`LT`/`GT`/`BETWEEN`), equality predicates (skewed `common` frequencies), and join fanout estimation.
   - Maintain strict separation between **constraints** (hard invariants used for soundness) and **stats** (soft estimates used purely for cost ranking).
3. **Semi-Join Reductions Across Multi-Table Stars**:
   - When a large fact table (`lines`) joins multiple filtered dimension tables (`orders`, `products`, `categories`), automatically insert semi-join/key-dedup reductions or bloom-style key pre-filters when a dimension filter is selective, generalizing `q0005` and `q0002`.

---

## 3. Advanced Algebraic, Window & Late-Materialization Rewrites

1. **Generalizing Self-Join & Window Idioms**:
   - Beyond `q0006` (self-join + group agg -> `O(N)` `GROUP`) and `q0003` (bounded top-K per group -> `O(K*N)` peeled `GMAX`/`GMIN`), recognize and optimize:
     - **Group-by key pruning**: drop redundant keys from `GROUP` when a subset already forms a functional key (e.g., `GROUP g, o_id, o_status` -> `GROUP g, o_id`).
     - **Pre-aggregation before joins**: push `GROUP`+`GSUM`/`GCOUNT` below a many-to-one key join whenever the join only attaches lookup attributes (`q0005`-style).
     - **Interval & Value-Range Arithmetic**: propagate `check` bounds through `ADD`/`SUB`/`MUL`/`IDIV`/`MOD`/`YEAR`/`MONTH` to fold more comparisons, prove non-zero divisors, and safely hoist/reorder arithmetic.
2. **Aggressive Late Materialization**:
   - Defer loading and gathering non-key payload columns (`p_name`, `o_note`, `l_price`) and computing expensive string expressions (`CAT`, `UPPER`, `RTRIM`, `LEFT`, `SUBSTR`) until after all filters, joins, and `TOPK`/`SLICE` reductions, whenever error-freedom is proven.
3. **Work-Limit & Memory-Limit Awareness**:
   - MiniVM enforces hard runtime limits (4,000,000 values per register, 64,000,000 total across registers, ~300,000,000 cycles). An e-graph cost model with peak-cardinality penalties would avoid intermediate join blowups even on 10,000-row tables.

---

## 4. Formal Verification & Massive Fuzzing in `./evaluate`

With unlimited compute and tokens, we would elevate `./evaluate` from unit/edge/fuzz testing to formal and large-scale verification:
1. **SMT Equivalence Checking (Z3)**:
   - Encode every MiniVM operator (including 3-valued logic, exact `INT`/`NUM` semantics, `IS` vs `EQ`, `NULL` handling in `GROUP`/`JOIN`/`SORT`, and string exactness) in an SMT solver.
   - For any `(orig, opt)` program pair and `schema.json` constraints, prove equivalence across **all possible tables** up to bounded size `N <= 6` (symbolic table rows satisfying `key`, `not_null`, `refs`, `check`, `sorted`), catching corner-case bugs that random data generation might miss.
2. **Grammar- & Mutation-Based Differential Fuzzing**:
   - Run thousands of parallel workers generating valid MiniVM programs (including deep expression trees, multi-way joins with `NULLEQ`, `INT`/`NUM` cross-type joins, `GROUP`+`GFIRST` tie spellings, `TOPK` edge cases, and error-guarded `DIV`/`DATEADD`) paired with adversarial `stats`-violating / constraint-valid datasets and 10,000-row stress datasets, validating against `bin/minivm`.
3. **Mutation Testing of `./evaluate` Itself**:
   - Systematically inject 50+ realistic optimizer bugs (trusting `stats.nulls == 0`, dropping `SORT` stability, ignoring `NULLEQ`, hoisting `DIV` past `IDX`, confusing `ASC NL` with `sorted` `ASC NF`, breaking `1e-6` relative tolerance, exceeding 1s runtime) and require 100% kill rate from `./evaluate`.
