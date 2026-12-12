"""RoboCasa's success check at the end of an episode, part by part."""

from __future__ import annotations

import ast
import inspect
import re
import sys
import textwrap

OWNERS = {}
FLIP = {
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}


def arg(x, ns=None):
    """An argument as a name."""
    if isinstance(x, ast.Constant):
        return str(x.value)
    if isinstance(x, ast.Name):
        return ns[x.id] if ns and isinstance(ns.get(x.id), str) else "{" + x.id + "}"
    if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id == "self":
        return x.attr
    if isinstance(x, ast.JoinedStr):
        return "".join(arg(v.value) if isinstance(v, ast.FormattedValue) else str(v.value) for v in x.values).replace(
            ".name", ""
        )
    return re.sub(r"^self\.|\.name$", "", ast.unparse(x)).split(".")[-1]


def short(node, ns=None):
    """RoboCasa's helper calls in the style of its own variable names (gripper_bowl2_far, bowl2_in_bowl1, cab_closed)."""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        v, key = node.value, node.slice.value
        owner = (
            arg(v.func.value)
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and "state" in v.func.attr
            else OWNERS.get(v.id) if isinstance(v, ast.Name) else None
        )
        return None if owner is None else key if owner in key else f"{owner}_{key}"
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    f = node.func.attr
    owner = arg(node.func.value) if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "OU") else None
    a = [arg(x, ns) for x in node.args if not (isinstance(x, ast.Name) and x.id == "self")]
    k = {kw.arg: arg(kw.value, ns) for kw in node.keywords if kw.arg != "env"}
    names = {
        "gripper_obj_far": lambda: f"gripper_{(a or [k.get('obj_name', 'obj')])[0]}_far",
        "check_obj_in_receptacle": lambda: f"{a[0]}_in_{a[1]}",
        "obj_inside_of": lambda: f"{a[0]}_in_{a[1]}",
        "check_obj_fixture_contact": lambda: f"{a[0]}_on_{a[1]}",
        "check_obj_any_counter_contact": lambda: f"{a[0]}_on_counter",
        "check_obj_upright": lambda: f"{a[0]}_upright",
        "gripper_fxtr_far": lambda: f"gripper_{a[0]}_far",
        "gripper_button_far": lambda: f"gripper_{k.get('button', 'button')}_far",
        "is_closed": lambda: f"{owner}_closed",
        "is_open": lambda: f"{owner}_open",
        "check_rack_contact": lambda: f"{a[0]}_on_{owner}_rack"
        + "".join(str(k[x]) for x in ("rack_level", "rack_index") if x in k),
        "is_burner_on": lambda: f"{k.get('burner_loc', 'burner')}_burner_on",
        "check_obj_under_water": lambda: f"{a[0]}_under_water",
        "check_receptacle_placement_for_pouring": lambda: f"{a[0]}_under_{owner}_spout",
        "check_slot_contact": lambda: f"{a[0]}_in_{owner}_slot" + (f"_{k['slot_pair']}" if "slot_pair" in k else ""),
    }
    try:
        return names[f]() if f in names else None
    except (IndexError, KeyError):
        return None


def label(node, ns=None):
    """Display text of a condition."""
    if short(node, ns):
        return short(node, ns)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.Not)
        and (short(node.operand, ns) or isinstance(node.operand, ast.Name))
    ):
        n = short(node.operand, ns) or node.operand.id
        for a, b in (("_closed", "_open"), ("_open", "_closed"), ("_on", "_off"), ("_off", "_on")):
            if n.endswith(a):
                return n[: -len(a)] + b
        return "not " + n
    s = ast.unparse(node)
    s = re.sub(r"\b(OU|self)\.", "", s)
    s = re.sub(r"\(self(, |\))", lambda m: "(" if m[1] == ", " else "()", s)
    s = re.sub(r", self\)", ")", s)
    s = re.sub(r"(, )?env=self", "", s).replace("(, ", "(")
    s = re.sub(r"\bf(?=['\"])", "", s)
    s = re.sub(r"['\"]", "", s)
    s = re.sub(r"\.(values|items|keys)\(\)", "", s)
    s = re.sub(r"\b(\w+)\._(\w+)", r"\1_\2", s)
    s = re.sub(r"(?<![\w.])_(?=\w)", "", s)
    s = re.sub(
        r"(\w+)\[(\w+)\]",
        lambda m: (
            m[2]
            if m[1].endswith("_state") and OWNERS.get(m[1], "") in m[2]
            else f"{OWNERS[m[1]]}_{m[2]}" if m[1] in OWNERS else m[0]
        ),
        s,
    )
    return s.replace(">=", "≥").replace("<=", "≤").replace("!=", "≠")


def negate(node):
    """The condition that must hold for a test that has to be false."""
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in FLIP:
        return ast.Compare(left=node.left, ops=[FLIP[type(node.ops[0])]()], comparators=node.comparators)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return node.operand
    return ast.UnaryOp(op=ast.Not(), operand=node)


def split_and(node):
    return list(node.values) if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And) else [node]


def evaluate(node, ns):
    try:
        return True, eval(compile(ast.fix_missing_locations(ast.Expression(body=node)), "<end check>", "eval"), ns)
    except Exception as e:
        return False, e


def fmt(x):
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, float) or type(x).__name__.startswith("float"):
        return f"{float(x):.3g}"
    if isinstance(x, (list, tuple)) and len(x) <= 8:
        return "[" + ", ".join(fmt(v) for v in x) + "]"
    return str(x)[:40]


class Check:
    """One parse of a task's _check_success."""

    def __init__(self, fn, cls=None):
        self.cls = cls
        self.src = textwrap.dedent(inspect.getsource(fn))
        self.off = fn.__code__.co_firstlineno - 1
        self.tree = ast.parse(self.src).body[0]
        self.parent = {c: p for p in ast.walk(self.tree) for c in ast.iter_child_nodes(p)}
        self.returns = [n for n in ast.walk(self.tree) if isinstance(n, ast.Return) and n.value is not None]
        self.assigns = {}
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                self.assigns.setdefault(n.targets[0].id, []).append(n)
        self.constant = any(isinstance(r.value, ast.Constant) for r in self.returns)
        self.tests = []
        if self.constant:
            for r in self.returns:
                if isinstance(r.value, ast.Constant) and r.value.value is False:
                    continue
                self.tests += [(t, need, "path") for t, need in self.path(r)]
        for flag in self.names():
            for a in self.assigns.get(flag, []):
                p = self.parent.get(a)
                if isinstance(a.value, ast.Constant) and isinstance(p, ast.If) and a in p.body and self.loop(p):
                    self.tests.append((p, bool(a.value.value), "flag"))
        self.tests = list(dict.fromkeys(self.tests))
        self.watch = {}
        for t in self.tests:
            self.watch.setdefault(t[0].lineno, []).append(t)
        self.alias = {k: a.value.id for k, v in self.assigns.items() for a in v if isinstance(a.value, ast.Name)}
        self.owners = {
            k: arg(v[0].value.func.value)
            for k, v in self.assigns.items()
            if all(
                isinstance(a.value, ast.Call)
                and isinstance(a.value.func, ast.Attribute)
                and "state" in a.value.func.attr
                and ast.unparse(a.value.func.value) == ast.unparse(v[0].value.func.value)
                for a in v
            )
        }
        self.items = {}
        for n in ast.walk(self.tree):
            if (
                isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Subscript)
                and isinstance(n.targets[0].slice, ast.Constant)
                and isinstance(self.parent.get(n), ast.If)
            ):
                t = self.parent[n].test
                if (
                    isinstance(t, ast.Compare)
                    and isinstance(t.ops[0], ast.Eq)
                    and isinstance(t.comparators[0], ast.Constant)
                    and isinstance(t.comparators[0].value, str)
                ):
                    self.items.setdefault(ast.unparse(n.targets[0].value), {})[n.targets[0].slice.value] = (
                        t.comparators[0].value
                    )
        self.static = {k: v[0].value for k, v in self.assigns.items() if len(v) == 1}

    def names(self):
        """Names the success depends on."""
        out = {n.id for r in self.returns for n in ast.walk(r.value) if isinstance(n, ast.Name)}
        out |= {n.id for t, *_ in self.tests for n in ast.walk(t.test) if isinstance(n, ast.Name)}
        for k in list(out):
            for a in self.assigns.get(k, []):
                if isinstance(a.value, ast.Name):
                    out.add(a.value.id)
        return out

    def path(self, node):
        """The tests that lead to `node`."""
        out, c = [], node
        while c in self.parent and c is not self.tree:
            p = self.parent[c]
            if isinstance(p, ast.If) and c is not p.test:
                out.append((p, c in p.body))
            for block in ("body", "orelse"):
                stmts = getattr(p, block, None)
                if isinstance(stmts, list) and c in stmts:
                    for s in stmts[: stmts.index(c)]:
                        if isinstance(s, ast.If) and any(
                            isinstance(b, ast.Return) and isinstance(b.value, ast.Constant) and b.value.value is False
                            for b in s.body
                        ):
                            out.append((s, False))
            c = p
        return sorted(out, key=lambda t: t[0].lineno)

    def flag_tests(self, name):
        """The loop tests that set `name` (or the name it copies) to a constant."""
        names = {name, self.alias.get(name)}
        return [
            t
            for t in self.tests
            if t[2] == "flag" and any(isinstance(a, ast.Assign) and a.targets[0].id in names for a in t[0].body)
        ]

    def loop(self, node):
        c = node
        while c in self.parent:
            c = self.parent[c]
            if isinstance(c, ast.For):
                return c
        return None

    def over(self, f):
        """`for each <target> in <iterable>`, the iterable's local name replaced by what was assigned to it (door_state -> drawer.get_door_state())."""
        it = f.iter
        base = (
            it.func.value
            if isinstance(it, ast.Call)
            and isinstance(it.func, ast.Attribute)
            and it.func.attr in ("values", "items", "keys")
            else it
        )
        if isinstance(base, ast.Name) and len(self.assigns.get(base.id, [])) == 1:
            base = self.assigns[base.id][0].value
        tgt = f.target.elts[0] if isinstance(f.target, ast.Tuple) else f.target
        return f"for each {label(tgt)} in {label(base)}"


ORIGINS = {}


def origin(cls, attr):
    """Where the task's own code changes self.<attr> (a counter or a latched flag)."""
    if (cls, attr) in ORIGINS:
        return ORIGINS[(cls, attr)]
    out = None
    for klass in cls.__mro__:
        if not klass.__module__.startswith("robocasa.environments") and klass is not cls:
            continue
        for fn in vars(klass).values():
            if out or not inspect.isfunction(fn):
                continue
            try:
                src = textwrap.dedent(inspect.getsource(fn))
            except (OSError, TypeError):
                continue
            if f"self.{attr}" not in src:
                continue
            tree = ast.parse(src).body[0]
            parent = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
            for n in ast.walk(tree):
                t = (
                    n.target
                    if isinstance(n, ast.AugAssign)
                    else n.targets[0] if isinstance(n, ast.Assign) and len(n.targets) == 1 else None
                )
                if not (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                    and t.attr == attr
                ):
                    continue
                how = (
                    "+1 per step where"
                    if isinstance(n, ast.AugAssign)
                    else "set when" if isinstance(n.value, ast.Constant) and n.value.value is True else None
                )
                if not how:
                    continue
                conds, c = [], n
                while c in parent:
                    q = parent[c]
                    if isinstance(q, ast.If) and c is not q.test:
                        conds = split_and(q.test if c in q.body else negate(q.test)) + conds
                    c = q
                out = {"how": how, "when": [label(x) for x in conds]}
                break
        if out:
            break
    ORIGINS[(cls, attr)] = out
    return out


def guard(node):
    """`x is not None`."""
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.IsNot)
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value is None
    )


def part(node, ns, assigned=None, chk=None):
    """One condition."""
    ok, v = evaluate(node, ns)
    p = {"label": label(node, ns), "code": " ".join(ast.unparse(node).split()), "ok": bool(v) if ok else None}
    attrs = [
        n.attr
        for n in ast.walk(node)
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "self"
        and not any(
            isinstance(m, (ast.Attribute, ast.Call))
            and (getattr(m, "value", None) is n or getattr(m, "func", None) is n)
            for m in ast.walk(node)
        )
    ]
    if chk and chk.cls and attrs:
        o = origin(chk.cls, attrs[0])
        if o:
            p["origin"] = o
    if chk and isinstance(node, ast.Name) and short(chk.static.get(node.id), ns) and chk.loop(chk.assigns[node.id][0]):
        p["label"] = short(chk.static[node.id], ns)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        p["any"] = [part(x, ns) for x in node.values]
    cmp = node if isinstance(node, ast.Compare) else None
    named = isinstance(node, ast.Name) and assigned and isinstance(assigned.get(node.id), ast.Compare)
    if named:
        cmp = assigned[node.id]
    if cmp is not None and len(cmp.ops) == 1 and not (isinstance(cmp.ops[0], ast.Eq) and p["ok"]):
        vals = [evaluate(x, ns) for x in [cmp.left, *cmp.comparators] if not isinstance(x, ast.Constant)]
        if vals and all(o for o, _ in vals):
            p["is"] = " vs ".join(fmt(x) for _, x in vals)
            c = cmp.comparators[0]
            if isinstance(c, ast.Constant) and c.value is None and isinstance(cmp.ops[0], (ast.Is, ast.IsNot)):
                del p["is"]
            elif named and isinstance(c, ast.Constant):
                p["is"] += f", needs {label(ast.Compare(left=ast.Name('x'), ops=cmp.ops, comparators=[c]))[2:]}"
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("all", "any")
        and len(node.args) == 1
        and not isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp))
    ):
        o, items = evaluate(node.args[0], ns)
        if o:
            try:
                p["items"] = [bool(x) for x in items]
            except TypeError:
                pass
            names = (chk.items if chk else {}).get(ast.unparse(node.args[0]), {})
            if p.get("items") and len(names) == len(p["items"]):
                p["names"] = [names.get(i, str(i)) for i in range(len(p["items"]))]
    return p


def check_terms(env):
    """RoboCasa's _check_success once, traced."""
    fn = type(env)._check_success
    chk = Check(fn, type(env))
    OWNERS.clear()
    OWNERS.update(chk.owners)
    st = {"prev": None, "order": [], "passes": {}, "ret": None, "ns": None}

    def record(frame, t):
        test, need, _ = t
        ns = {**frame.f_globals, **frame.f_locals}
        f = chk.loop(test)
        at = ""
        if f is not None:
            vals = [ns.get(n.id) for n in ast.walk(f.target) if isinstance(n, ast.Name)]
            at = next((str(x) for x in vals if isinstance(x, (str, int)) and not isinstance(x, bool)), "")
        ps = [(x, part(x, ns, chk.static, chk)) for x in split_and(test.test if need else negate(test.test))]
        if any(guard(x) and p["ok"] is False for x, p in ps):
            return
        st["passes"].setdefault(t, []).append({"at": at, "parts": [p for x, p in ps if not guard(x)]})

    def trace(frame, event, arg):
        if frame.f_code is not fn.__code__:
            return None
        if event == "line":
            ln = frame.f_lineno - chk.off
            if ln != st["prev"]:
                st["order"].append(ln)
                for t in chk.watch.get(ln, ()):
                    record(frame, t)
            st["prev"] = ln
        elif event == "return":
            st["ret"] = frame.f_lineno - chk.off
            st["ns"] = {**frame.f_globals, **frame.f_locals}
        return trace

    prev = sys.gettrace()
    sys.settrace(trace)
    try:
        ok = bool(env._check_success())
    finally:
        sys.settrace(prev)
    ns = st["ns"] or {}
    last = {ln: i for i, ln in enumerate(st["order"])}
    assigned = {
        k: max(v, key=lambda a: last.get(a.lineno, -1)).value
        for k, v in chk.assigns.items()
        if any(a.lineno in last for a in v)
    }

    def loop_part(tests, one):
        """Tests of one loop, every pass (merged by the loop value)."""
        f = chk.loop(tests[0][0])
        by = {}
        for t in tests:
            for i, ps in enumerate(st["passes"].get(t, [])):
                by.setdefault(ps["at"] or i, {"at": ps["at"], "parts": []})["parts"] += ps["parts"]
        for ps in by.values():
            ps["parts"] = list({x["label"]: x for x in ps["parts"]}.values())
        passes = list(by.values())
        held = [all(x["ok"] for x in ps["parts"]) for ps in passes]
        lab = " and ".join(
            dict.fromkeys(
                short(chk.static.get(x.id)) if isinstance(x, ast.Name) and short(chk.static.get(x.id)) else label(x)
                for t in tests
                for x in split_and(t[0].test if t[1] else negate(t[0].test))
                if not guard(x)
            )
        )
        return {
            "label": lab,
            "over": chk.over(f),
            "passes": passes,
            "ok": (any(held) if one else all(held)) if passes else None,
        }

    def name_part(x):
        """A condition."""
        ft = chk.flag_tests(x.id) if isinstance(x, ast.Name) else []
        ft = [t for t in ft if st["passes"].get(t)]
        return [loop_part(ft, False)] if ft else [part(x, ns, assigned, chk)]

    parts = []
    if chk.constant:
        groups = {}
        for t in [t for t in chk.tests if t[2] == "path"]:
            f = chk.loop(t[0])
            if f is not None:
                if f not in groups:
                    parts.append(f)
                groups.setdefault(f, []).append(t)
                continue
            seen = st["passes"].get(t)
            for x in split_and(t[0].test if t[1] else negate(t[0].test)):
                code = " ".join(ast.unparse(x).split())
                fl = name_part(x)
                parts += (
                    fl if "passes" in fl[0] or not seen else [next(p for p in seen[-1]["parts"] if p["code"] == code)]
                )
        parts = [loop_part(groups[p], True) if isinstance(p, ast.For) else p for p in parts]
        for r in chk.returns:
            if not isinstance(r.value, ast.Constant):
                parts += [y for x in split_and(r.value) for y in name_part(x)]
    else:
        r = min(
            (x for x in chk.returns if x.lineno <= (st["ret"] or 0) <= x.end_lineno),
            key=lambda x: x.end_lineno - x.lineno,
            default=chk.returns[-1],
        )
        expr = r.value
        if isinstance(expr, ast.Name) and isinstance(
            assigned.get(expr.id), (ast.BoolOp, ast.UnaryOp, ast.Compare, ast.Name, ast.Call)
        ):
            expr = assigned[expr.id]
        parts = [y for x in split_and(expr) for y in name_part(x)]
    return ok, {"ok": ok, "parts": parts, "source": chk.src}
