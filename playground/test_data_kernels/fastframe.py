"""FastFrame — drop-in cuDF/pandas wrapper with automatic kernel dispatch.

    # 1. Wrap your DataFrame
    ff = FastFrame(df)

    # 2. Load kernels for your workload
    load_kernels("my_kernels/")

    # 3. Write code exactly as you would with cuDF — speedup is automatic
    ff['c'] = ff['a'] * w1 + ff['b'] * w2          # element-wise kernel
    result = (ff
        .query("shipdate <= @cutoff")               # cuDF-compatible API
        .assign(derived=lambda df: df['a'] * df['b'])
        .groupby(['key'])
        .agg(total=('value', 'sum'))
        .sort_values(['key'])                        # cuDF-compatible API
        .collect()                                   # trigger dispatch
    )

Same function works on both cuDF and FastFrame — just add .collect():

    def my_query(df):
        result = df.query(...).assign(...).groupby(...).agg(...).sort_values(...)
        return result.collect() if hasattr(result, 'collect') else result

    my_query(cdf)   # raw cuDF — runs natively
    my_query(ff)    # FastFrame — kernel dispatch or cuDF fallback

Kernel authors register against plan signatures::

    @register_kernel("assign(((col mul scalar) add (col mul scalar)))")
    def my_elementwise_kernel(df, plan): ...

    @register_kernel("filter(shipdate) -> assign -> groupby(key) -> agg(count,mean,sum) -> sort")
    def my_query_kernel(df, plan): ...
"""

from __future__ import annotations

import importlib
import importlib.util
import re as _re
import sys
from pathlib import Path
from typing import Any, Callable, Optional


import cudf


# ===================================================================
# EXPRESSION TREE
# ===================================================================
#
# Captures element-wise column operations lazily for signature
# generation.  When assigned back via ff['c'] = expr, the tree is
# wrapped in a one-step QueryPlan and dispatched through the unified
# path.
#
# To add a NEW OPERATOR:
#   1. Add __dunder__ / __rdunder__ to LazyExpr
#   2. Add the op to _OPS (binary) or _UNARY_OPS (unary)
#   3. If commutative, add to _COMMUTATIVE
#
# Example — adding modulo (%):
#   def __mod__(self, o):
#       return LazyExpr(_BinOp("mod", self._node, _wrap(o)))
#   # then: _OPS["mod"] = lambda a, b: a % b
# ===================================================================


class _ExprNode:
    __slots__ = ()


class _ColRef(_ExprNode):
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name

    def __repr__(self):
        return f"Col({self.name!r})"


class _Scalar(_ExprNode):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"Scalar({self.value!r})"


class _BinOp(_ExprNode):
    __slots__ = ("op", "left", "right")

    def __init__(self, op: str, left: _ExprNode, right: _ExprNode):
        self.op = op
        self.left = left
        self.right = right

    def __repr__(self):
        return f"({self.left!r} {self.op} {self.right!r})"


class _UnaryOp(_ExprNode):
    __slots__ = ("op", "operand")

    def __init__(self, op: str, operand: _ExprNode):
        self.op = op
        self.operand = operand

    def __repr__(self):
        return f"({self.op} {self.operand!r})"


def _wrap(other):
    if isinstance(other, LazyExpr):
        return other._node
    return _Scalar(other)


class LazyExpr:
    """Proxy that builds an expression tree instead of computing eagerly.

    Returned by ``ff['col']``; arithmetic and comparisons produce new
    LazyExpr nodes.  Assigning back (``ff['c'] = expr``) triggers
    kernel dispatch.
    """

    __slots__ = ("_node",)

    def __init__(self, node: _ExprNode):
        self._node = node

    def __add__(self, o):      return LazyExpr(_BinOp("add", self._node, _wrap(o)))
    def __radd__(self, o):     return LazyExpr(_BinOp("add", self._node, _wrap(o)))
    def __sub__(self, o):      return LazyExpr(_BinOp("sub", self._node, _wrap(o)))
    def __rsub__(self, o):     return LazyExpr(_BinOp("sub", _wrap(o), self._node))
    def __mul__(self, o):      return LazyExpr(_BinOp("mul", self._node, _wrap(o)))
    def __rmul__(self, o):     return LazyExpr(_BinOp("mul", self._node, _wrap(o)))
    def __truediv__(self, o):  return LazyExpr(_BinOp("div", self._node, _wrap(o)))
    def __rtruediv__(self, o): return LazyExpr(_BinOp("div", _wrap(o), self._node))
    def __pow__(self, o):      return LazyExpr(_BinOp("pow", self._node, _wrap(o)))
    def __rpow__(self, o):     return LazyExpr(_BinOp("pow", _wrap(o), self._node))
    def __lt__(self, o):       return LazyExpr(_BinOp("lt",  self._node, _wrap(o)))
    def __le__(self, o):       return LazyExpr(_BinOp("le",  self._node, _wrap(o)))
    def __gt__(self, o):       return LazyExpr(_BinOp("gt",  self._node, _wrap(o)))
    def __ge__(self, o):       return LazyExpr(_BinOp("ge",  self._node, _wrap(o)))
    def __eq__(self, o):       return LazyExpr(_BinOp("eq",  self._node, _wrap(o)))
    def __ne__(self, o):       return LazyExpr(_BinOp("ne",  self._node, _wrap(o)))
    def __and__(self, o):      return LazyExpr(_BinOp("and", self._node, _wrap(o)))
    def __or__(self, o):       return LazyExpr(_BinOp("or",  self._node, _wrap(o)))
    def __invert__(self):      return LazyExpr(_UnaryOp("not", self._node))
    def __neg__(self):         return LazyExpr(_UnaryOp("neg", self._node))
    def __abs__(self):         return LazyExpr(_UnaryOp("abs", self._node))

    def __repr__(self):
        return f"LazyExpr({self._node!r})"


class _ColumnProxy(LazyExpr):
    """Column reference usable in expressions *and* as a cuDF Series.

    Returned by ``ff['col_name']``.  Arithmetic builds a lazy tree;
    attribute access (``.head()``, ``.dtype``, etc.) proxies to the
    underlying cuDF Series.
    """

    __slots__ = ("_series",)

    def __init__(self, name: str, series):
        super().__init__(_ColRef(name))
        object.__setattr__(self, "_series", series)

    def __getattr__(self, name):
        return getattr(self._series, name)

    def __len__(self):
        return len(self._series)

    def __repr__(self):
        return repr(self._series)

    def __iter__(self):
        return iter(self._series)

    def __array__(self, *a, **kw):
        return self._series.__array__(*a, **kw)


# -------------------------------------------------------------------
# Signature & argument helpers (exported for kernel authors)
# -------------------------------------------------------------------

_COMMUTATIVE = frozenset({"add", "mul"})


def _signature(node: _ExprNode) -> str:
    """Canonical string signature for an expression tree.

    Commutative ops (add, mul) sort their children so that
    ``a + b`` and ``b + a`` produce the same signature.
    """
    if isinstance(node, _ColRef):
        return "col"
    if isinstance(node, _Scalar):
        return "scalar"
    if isinstance(node, _UnaryOp):
        return f"({node.op} {_signature(node.operand)})"
    if isinstance(node, _BinOp):
        l, r = _signature(node.left), _signature(node.right)
        if node.op in _COMMUTATIVE:
            l, r = sorted((l, r))
        return f"({l} {node.op} {r})"
    return "?"


def extract_args(node: _ExprNode):
    """Extract column names and scalar values from an expression tree.

    Walks the tree DFS left-first.  Kernel authors use this to get
    the columns and constants out of an ``_AssignStep.expr_nodes``
    entry::

        step = plan._steps[0]          # _AssignStep
        out_col, node = next(iter(step.expr_nodes.items()))
        cols, scalars = extract_args(node)
    """
    cols: list[str] = []
    scalars: list[Any] = []

    def _walk(n: _ExprNode):
        if isinstance(n, _ColRef):
            cols.append(n.name)
        elif isinstance(n, _Scalar):
            scalars.append(n.value)
        elif isinstance(n, _BinOp):
            _walk(n.left)
            _walk(n.right)
        elif isinstance(n, _UnaryOp):
            _walk(n.operand)

    _walk(node)
    return cols, scalars


# -------------------------------------------------------------------
# Eager fallback — standard cuDF evaluation for expression trees
# -------------------------------------------------------------------

_OPS = {
    "add": lambda a, b: a + b,   "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,   "div": lambda a, b: a / b,
    "pow": lambda a, b: a ** b,
    "lt":  lambda a, b: a < b,   "le":  lambda a, b: a <= b,
    "gt":  lambda a, b: a > b,   "ge":  lambda a, b: a >= b,
    "eq":  lambda a, b: a == b,  "ne":  lambda a, b: a != b,
    "and": lambda a, b: a & b,   "or":  lambda a, b: a | b,
}

_UNARY_OPS = {
    "neg": lambda a: -a,
    "abs": lambda a: abs(a),
    "not": lambda a: ~a,
}


def _eval_eager(node: _ExprNode, df: cudf.DataFrame):
    """Evaluate an expression tree using standard cuDF operations."""
    if isinstance(node, _ColRef):
        return df[node.name]
    if isinstance(node, _Scalar):
        return node.value
    if isinstance(node, _BinOp):
        left = _eval_eager(node.left, df)
        right = _eval_eager(node.right, df)
        return _OPS[node.op](left, right)
    if isinstance(node, _UnaryOp):
        return _UNARY_OPS[node.op](_eval_eager(node.operand, df))
    raise TypeError(f"Unknown node: {type(node)}")


# ===================================================================
# KERNEL REGISTRY
# ===================================================================

class KernelRegistry:
    """Stores pattern → kernel mappings.  Lookup is exact string match.

    Typically you use the module-level ``register_kernel`` decorator
    rather than interacting with this class directly.  Pass a custom
    ``KernelRegistry()`` to ``FastFrame(df, registry=...)`` to create
    an isolated scope (e.g. an empty registry for baseline comparison).
    """

    def __init__(self):
        self._kernels: dict[str, Callable] = {}

    def register(self, pattern: str):
        def decorator(func: Callable) -> Callable:
            self._kernels[pattern] = func
            return func
        return decorator

    def lookup(self, sig: str) -> Optional[Callable]:
        return self._kernels.get(sig)

    @property
    def patterns(self) -> list[str]:
        return list(self._kernels.keys())

    def __repr__(self):
        lines = [f"KernelRegistry({len(self._kernels)} kernels):"]
        for pat, fn in self._kernels.items():
            lines.append(f"  {pat!r} -> {fn.__qualname__}")
        return "\n".join(lines)


_default_registry = KernelRegistry()


def register_kernel(pattern: str, registry: KernelRegistry | None = None):
    """Register a kernel for a plan signature.

    All kernels receive ``(df, plan)`` and return a DataFrame.

    Element-wise example::

        @register_kernel("assign((col mul scalar) add (col mul scalar))")
        def fused_weighted_sum(df, plan):
            step = plan._steps[0]
            out_col, node = next(iter(step.expr_nodes.items()))
            cols, scalars = extract_args(node)
            ...
            df[out_col] = result
            return df

    Query-plan example::

        @register_kernel("filter(l_shipdate) -> assign -> groupby(l_returnflag,l_linestatus) -> agg(count,mean,sum) -> sort")
        def tpch_q1_fastframe(df, plan):
            filter_step = plan._steps[0]
            ...
    """
    return (registry or _default_registry).register(pattern)


# ===================================================================
# KERNEL LOADING
# ===================================================================
#
# A kernel collection is a directory of kernel_*.py files:
#
#   kernels/
#   ├── kernel_weighted_sum.py     # element-wise kernel
#   ├── kernel_tpch_q1.py          # query plan kernel
#   └── helpers.py                 # shared utils (NOT auto-loaded)

KERNEL_PREFIX = "kernel_"


def load_kernels(
    path: str,
    registry: KernelRegistry | None = None,
) -> None:
    """Load all ``kernel_*.py`` files from a directory.

    Each file should use ``@register_kernel(...)`` to register its
    kernels.  Other ``.py`` files in the directory are ignored.

    Example::

        load_kernels("./kernels/")
    """
    reg = registry or _default_registry

    d = Path(path)
    if not d.is_dir():
        raise FileNotFoundError(f"Kernel directory not found: {d}")

    file_patterns: list[tuple[str, list[str]]] = []

    for py in sorted(d.glob(f"{KERNEL_PREFIX}*.py")):
        before = set(reg.patterns)
        mod_name = f"_ff_kernel_.{py.stem}"
        sys.modules.pop(mod_name, None)
        spec = importlib.util.spec_from_file_location(mod_name, py.resolve())
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        added = sorted(set(reg.patterns) - before)
        if added:
            file_patterns.append((py.name, added))

    total = sum(len(pats) for _, pats in file_patterns)
    n_files = len(file_patterns)
    print(f"[load_kernels] {d.name}/ — {total} kernel{'s' if total != 1 else ''}"
          f" from {n_files} file{'s' if n_files != 1 else ''}")
    idx = 1
    for fname, pats in file_patterns:
        for p in pats:
            print(f"  {idx}. [{fname}]  {p}")
            idx += 1


# ===================================================================
# PLAN STEPS
# ===================================================================
#
# To add a NEW STEP (e.g. limit, window, distinct):
#
#   1. Subclass _PlanStep with signature_part() and execute():
#
#       class _LimitStep(_PlanStep):
#           __slots__ = ("n",)
#           def __init__(self, n):  self.n = n
#           def signature_part(self):  return "limit"
#           def execute(self, df):  return df.head(self.n)
#
#   2. Add a method to QueryPlan:
#       def limit(self, n):
#           self._steps.append(_LimitStep(n)); return self
#
#   3. Handle in QueryPlan._execute_eager()
#   4. Optionally add entry point on FastFrame


class _PlanStep:
    __slots__ = ()


_FILTER_RE = _re.compile(
    r"^\s*(\w+)\s*(<=|>=|<|>|==|!=)\s*['\"]([^'\"]+)['\"]\s*$"
)


def _eval_filter_str(query_str: str, df):
    """Boolean-index fallback for ``col op 'value'`` filters.

    cuDF's .query() can choke on datetime columns; this handles the
    common single-comparison pattern with proper type casting.
    """
    m = _FILTER_RE.match(query_str)
    if m is None:
        raise ValueError(f"Cannot parse filter: {query_str!r}")
    col, op, val = m.groups()
    series = df[col]
    if hasattr(series.dtype, "tz") or "datetime" in str(series.dtype):
        import pandas as _pd
        val = _pd.Timestamp(val)
    ops = {"<=": "__le__", ">=": "__ge__", "<": "__lt__",
           ">": "__gt__", "==": "__eq__", "!=": "__ne__"}
    return getattr(series, ops[op])(val)


class _FilterStep(_PlanStep):
    __slots__ = ("expr", "query_str", "kwargs")

    def __init__(self, expr=None, query_str=None, **kwargs):
        self.expr = expr
        self.query_str = query_str
        self.kwargs = kwargs

    def signature_part(self) -> str:
        if self.query_str:
            m = _re.match(r"^\s*(\w+)", self.query_str)
            if m:
                return f"filter({m.group(1)})"
        return "filter"

    def execute(self, df):
        if self.query_str is not None:
            try:
                return df.query(self.query_str, **self.kwargs)
            except Exception:
                mask = _eval_filter_str(self.query_str, df)
                return df[mask]
        if isinstance(self.expr, LazyExpr):
            return df[_eval_eager(self.expr._node, df)]
        return df[self.expr]


class _AssignStep(_PlanStep):
    """Column assignment — supports lambdas (.assign()) and expression
    trees (ff['c'] = expr).

    Lambdas produce signature ``"assign"``; expression trees produce
    ``"assign(expr_sig)"`` for fine-grained kernel matching.
    """
    __slots__ = ("exprs", "expr_nodes")

    def __init__(self, exprs=None, expr_nodes=None):
        self.exprs = exprs or {}
        self.expr_nodes = expr_nodes or {}

    def signature_part(self) -> str:
        if self.expr_nodes:
            sigs = [_signature(n) for n in self.expr_nodes.values()]
            return f"assign({','.join(sigs)})"
        return "assign"

    def execute(self, df):
        for name, fn in self.exprs.items():
            df = df.assign(**{name: fn(df) if callable(fn) else fn})
        for name, node in self.expr_nodes.items():
            df[name] = _eval_eager(node, df)
        return df


class _GroupByStep(_PlanStep):
    __slots__ = ("by", "kwargs")

    def __init__(self, by, **kwargs):
        self.by = by if isinstance(by, list) else [by]
        self.kwargs = kwargs

    def signature_part(self) -> str:
        return f"groupby({','.join(self.by)})"


class _AggStep(_PlanStep):
    __slots__ = ("agg_spec",)

    def __init__(self, agg_spec: dict):
        self.agg_spec = agg_spec

    def signature_part(self) -> str:
        funcs = sorted({v[1] if isinstance(v, tuple) else v
                        for v in self.agg_spec.values()})
        return f"agg({','.join(funcs)})"

    def execute_on_group(self, grouped):
        rename_map = {}
        cudf_agg = {}
        for out_name, spec in self.agg_spec.items():
            col, func = spec if isinstance(spec, tuple) else (out_name, spec)
            cudf_agg.setdefault(col, []).append(func)
            rename_map[(col, func)] = out_name
        result = grouped.agg(cudf_agg)
        result.columns = [rename_map.get((c, f), f"{c}_{f}")
                          for c, f in result.columns]
        result = result.reset_index()
        group_cols = [c for c in result.columns if c not in self.agg_spec]
        ordered = group_cols + [c for c in self.agg_spec if c in result.columns]
        return result[ordered]


class _SortStep(_PlanStep):
    __slots__ = ("by", "kwargs")

    def __init__(self, by, **kwargs):
        self.by = by if isinstance(by, list) else [by]
        self.kwargs = kwargs

    def signature_part(self) -> str:
        return "sort"

    def execute(self, df):
        return df.sort_values(self.by, **self.kwargs)


class _MergeStep(_PlanStep):
    __slots__ = ("right_df", "kwargs")

    def __init__(self, right_df, **kwargs):
        self.right_df = right_df
        self.kwargs = kwargs

    def signature_part(self) -> str:
        return f"merge({self.kwargs.get('how', 'inner')})"

    def execute(self, df):
        return df.merge(self.right_df, **self.kwargs)


class _SelectStep(_PlanStep):
    __slots__ = ("columns",)

    def __init__(self, columns: list[str]):
        self.columns = columns

    def signature_part(self) -> str:
        return "select"

    def execute(self, df):
        return df[self.columns]


# ===================================================================
# QUERY PLAN
# ===================================================================

class QueryPlan:
    """Lazy query plan — records steps, dispatches at ``.collect()``.

    If a registered kernel matches the plan signature, it runs.
    Otherwise every step is replayed eagerly on cuDF (fallback).

    Example::

        plan = (ff
            .filter("col <= '2024-01-01'")
            .groupby(['key'])
            .agg(total=('value', 'sum'))
            .sort(['key'])
        )
        print(plan.signature)   # "filter -> groupby -> agg(sum) -> sort"
        result = plan.collect() # dispatch
    """

    def __init__(self, df, registry: KernelRegistry, verbose: bool = False):
        self._df = df
        self._registry = registry
        self._verbose = verbose
        self._steps: list[_PlanStep] = []

    def filter(self, expr, **kw):
        if isinstance(expr, str):
            self._steps.append(_FilterStep(query_str=expr, **kw))
        else:
            self._steps.append(_FilterStep(expr=expr, **kw))
        return self

    def query(self, expr, **kw):
        """cuDF-compatible alias for ``.filter()``.

        Supports ``@variable`` references by capturing the caller's scope.
        """
        if '@' in str(expr) and 'local_dict' not in kw:
            import inspect
            frame = inspect.currentframe().f_back
            kw['local_dict'] = {**frame.f_globals, **frame.f_locals}
        return self.filter(expr, **kw)

    def assign(self, **exprs):
        self._steps.append(_AssignStep(exprs=exprs))
        return self

    def groupby(self, by, **kw):
        self._steps.append(_GroupByStep(by, **kw))
        return self

    def agg(self, **named_aggs):
        self._steps.append(_AggStep(named_aggs))
        return self

    def sort(self, by, **kw):
        self._steps.append(_SortStep(by, **kw))
        return self

    def sort_values(self, by, **kw):
        """cuDF-compatible alias for ``.sort()``."""
        return self.sort(by, **kw)

    def reset_index(self, *args, **kw):
        """No-op for cuDF API compatibility.

        Index management is handled internally by ``_execute_eager``
        (agg resets index, final result gets ``reset_index(drop=True)``).
        """
        return self

    def merge(self, right, **kw):
        r = right._df if isinstance(right, FastFrame) else right
        self._steps.append(_MergeStep(r, **kw))
        return self

    def select(self, columns: list[str]):
        self._steps.append(_SelectStep(columns))
        return self

    @property
    def signature(self) -> str:
        return " -> ".join(s.signature_part() for s in self._steps)

    def collect(self):
        """Execute the plan: kernel if signature matches, cuDF otherwise.

        If a registered kernel returns ``None``, it signals that it cannot
        handle this specific data (e.g. wrong column names or values).
        FastFrame then transparently falls back to cuDF.
        """
        sig = self.signature
        kernel_fn = self._registry.lookup(sig)
        if kernel_fn is not None:
            result = kernel_fn(self._df, self)
            if result is not None:
                if self._verbose:
                    print(f"[FastFrame] kernel: {sig}")
                return result
        if self._verbose:
            print(f"[FastFrame] fallback: {sig}")
        return self._execute_eager()

    def _execute_eager(self):
        df = self._df
        pending_gb: _GroupByStep | None = None

        for step in self._steps:
            if isinstance(step, _FilterStep):
                df = step.execute(df)
            elif isinstance(step, _AssignStep):
                df = step.execute(df)
            elif isinstance(step, _GroupByStep):
                pending_gb = step
            elif isinstance(step, _AggStep):
                if pending_gb is None:
                    raise ValueError("agg() requires a preceding groupby()")
                df = step.execute_on_group(
                    df.groupby(pending_gb.by, **pending_gb.kwargs))
                pending_gb = None
            elif isinstance(step, _SortStep):
                df = step.execute(df)
            elif isinstance(step, _MergeStep):
                df = step.execute(df)
            elif isinstance(step, _SelectStep):
                df = step.execute(df)
        return df.reset_index(drop=True)

    def __repr__(self):
        return f"QueryPlan({self.signature})"


# ===================================================================
# FASTFRAME
# ===================================================================

class FastFrame:
    """Drop-in cuDF DataFrame wrapper with automatic kernel dispatch.

    Column access returns LazyExpr for building expression trees.
    Method chains (``.filter().groupby().agg()``) build a QueryPlan.
    Both paths dispatch through the same unified kernel registry.

    Any method not explicitly defined (``fillna``, ``rolling``,
    ``astype``, etc.) passes through to the underlying cuDF DataFrame
    via ``__getattr__`` — no errors, just normal cuDF speed.
    """

    def __init__(self, df: cudf.DataFrame,
                 registry: KernelRegistry | None = None,
                 verbose: bool = False):
        self._df = df
        self._registry = registry or _default_registry
        self._verbose = verbose

    # -- element-wise: creates a one-step plan, same dispatch path ------

    def __getitem__(self, key):
        if isinstance(key, str):
            return _ColumnProxy(key, self._df[key])
        return self._df[key]

    def __setitem__(self, key: str, value):
        if isinstance(value, LazyExpr):
            plan = QueryPlan(self._df, self._registry, self._verbose)
            plan._steps.append(_AssignStep(expr_nodes={key: value._node}))
            plan.collect()
        else:
            self._df[key] = value

    # -- query plans: return a QueryPlan for method chaining ------------

    def filter(self, expr, **kw):
        return QueryPlan(self._df, self._registry, self._verbose).filter(expr, **kw)

    def query(self, expr, **kw):
        """cuDF-compatible: starts a QueryPlan via ``.filter()``.

        Supports ``@variable`` references by capturing the caller's scope,
        so existing cuDF code like ``df.query('x <= @threshold')`` works
        unchanged after wrapping with FastFrame.
        """
        if '@' in str(expr) and 'local_dict' not in kw:
            import inspect
            frame = inspect.currentframe().f_back
            kw['local_dict'] = {**frame.f_globals, **frame.f_locals}
        return QueryPlan(self._df, self._registry, self._verbose).filter(expr, **kw)

    def assign(self, **exprs):
        return QueryPlan(self._df, self._registry, self._verbose).assign(**exprs)

    def groupby(self, by, **kw):
        return QueryPlan(self._df, self._registry, self._verbose).groupby(by, **kw)

    def merge(self, right, **kw):
        r = right._df if isinstance(right, FastFrame) else right
        return QueryPlan(self._df, self._registry, self._verbose).merge(r, **kw)

    def sort(self, by, **kw):
        return QueryPlan(self._df, self._registry, self._verbose).sort(by, **kw)

    def sort_values(self, by, **kw):
        """cuDF-compatible alias for ``.sort()``."""
        return self.sort(by, **kw)

    # -- passthrough to cuDF -------------------------------------------

    @property
    def df(self) -> cudf.DataFrame:
        """Access the underlying cuDF DataFrame."""
        return self._df

    def head(self, n: int = 5):
        return self._df.head(n)

    def copy(self):
        return FastFrame(self._df.copy(), self._registry, self._verbose)

    def __len__(self):
        return len(self._df)

    def __repr__(self):
        return repr(self._df)

    def __getattr__(self, name):
        return getattr(self._df, name)


# ===================================================================
# PUBLIC HELPERS
# ===================================================================

def show_plan(plan_or_expr) -> str:
    """Return the signature string for a QueryPlan or LazyExpr.

    Works for both query plans and element-wise expressions::

        print(show_plan(ff.filter(...).groupby(...).agg(...)))
        # "filter -> groupby -> agg(sum) -> sort"

        print(show_plan((ff['a'] * 0.5) + (ff['b'] * 0.8)))
        # "((col mul scalar) add (col mul scalar))"
    """
    if isinstance(plan_or_expr, QueryPlan):
        return plan_or_expr.signature
    if isinstance(plan_or_expr, LazyExpr):
        return _signature(plan_or_expr._node)
    raise TypeError(f"Expected QueryPlan or LazyExpr, got {type(plan_or_expr)}")
