"""Model-guided construction of a function tape for Reflex v25."""

from ..native_modality_v24.controller import Clarify


_ARITHMETIC = [
    (7, "add left and right"),
    (8, "subtract right from left"),
    (9, "multiply left by right"),
    (10, "integer-divide left by right"),
    (11, "remainder of left divided by right"),
]
_COMPARISONS = [(12, "left is less than right"),
                (13, "left equals right"),
                (14, "left is greater than right")]
_NAMES = {
    1: "column", 2: "literal", 3: "carry", 4: "row count",
    5: "row index", 6: "current YYYYMM", 7: "add", 8: "subtract",
    9: "multiply", 10: "divide", 11: "remainder", 12: "less than",
    13: "equal", 14: "greater than", 15: "boolean AND",
    16: "boolean OR", 17: "boolean NOT", 18: "conditional",
    19: "absolute value", 20: "negation", 23: "function result",
    24: "date YYYYMM",
}
_LEAVES = {1, 2, 3, 4, 5, 6, 23, 24}


def _dependencies(function):
    """Read upstream references from either stored tape representation."""
    result = set()
    for node in function.get("tape") or []:
        op = arg = None
        if isinstance(node, dict):
            op, arg = node.get("op"), node.get("arg")
        elif isinstance(node, (list, tuple)):
            if len(node) == 2:
                op, arg = node
            elif len(node) >= 4 and node[0] == 13:
                op, arg = node[2], node[3]
            elif len(node) == 3 and node[0] == 13:
                op, arg = node[1], node[2]
        if op == 23 and type(arg) is int:
            result.add(arg)
    return result


def _reaches(graph, start, target, seen=None):
    seen = set() if seen is None else seen
    if start == target:
        return True
    if start in seen:
        return False
    seen.add(start)
    return any(_reaches(graph, item, target, seen)
               for item in graph.get(start, ()))


class _Program:
    """Postfix tape builder with independent node and stack accounting."""

    def __init__(self, controller, fid, mode):
        self.c = controller
        self.fid = fid
        self.mode = mode
        self.nodes = 0
        self.height = 0

    def start(self, seed):
        self.c.apply([12, self.fid, self.mode, seed],
                     f"started {'fold' if self.mode else 'latest-row'} function {self.fid}")

    def emit(self, op, arg=0):
        if self.nodes >= 39:  # Reserve one tape entry for return.
            raise Clarify("The function is limited to 40 tape nodes.")
        if op in _LEAVES:
            self.height += 1
        elif op in (17, 19, 20):
            if self.height < 1:
                raise Clarify("A unary operation needs one value.")
        elif 7 <= op <= 16:
            if self.height < 2:
                raise Clarify("A binary operation needs two values.")
            self.height -= 1
        elif op == 18:
            if self.height < 3:
                raise Clarify("A conditional needs condition, true, and false values.")
            self.height -= 2
        else:
            raise Clarify("Unsupported tape operation.")
        if self.height > 10:
            raise Clarify("The expression exceeds the ten-value stack limit.")
        self.c.apply([13, self.fid, op, arg],
                     _NAMES[op] + (f" {arg}" if op in _LEAVES else ""))
        self.nodes += 1

    def finish(self):
        if self.height != 1:
            raise Clarify("The program must finish with exactly one value.")
        self.c.apply([13, self.fid, 22, 0], "returned the function result")

    def reference(self, slot):
        """Emit one typed numeric reference, without interpreting request text."""
        state = self.c.view
        selected = set(state.get("selected") or [])
        options = []
        for column in state.get("columns") or []:
            cid = column["id"]
            marker = " SELECTED" if cid in selected else ""
            if column.get("type") == "date":
                options.append(((1,cid), f"date {column['name']!r} as YYYYMMDD{marker}"))
                options.append(((24, cid),
                                f"date {column['name']!r} as YYYYMM{marker}"))
            elif column.get("type") != "text":
                options.append(((1, cid),
                                f"column {column['name']!r} handle {cid}{marker}"))
        options.append(((2, None), "an integer literal or primitive constant"))
        if self.mode:
            options.append(((3, 0), "previous carry"))
        options.extend([
            ((4, 0), "number of rows"),
            ((5, 0), "current row index"),
            ((6, 0), "current year and month YYYYMM"),
        ])

        functions = state.get("functions") or []
        graph = {f["id"]: _dependencies(f) for f in functions}
        for function in functions:
            upstream = function["id"]
            if upstream != self.fid and not _reaches(graph, upstream, self.fid):
                marker = " SELECTED" if upstream in selected else ""
                options.append(((23, upstream),
                                f"previous result of function {upstream}{marker}"))

        op, arg = self.c.choose(f"Choose a value for {slot}.", options)
        if op == 2:
            arg = self.c.number(f"Choose the literal for {slot}.", [0, 1, 100])
        self.emit(op, arg)

    def arithmetic(self, slot):
        op = self.c.choose(f"Arithmetic for {slot}?", _ARITHMETIC)
        self.reference(f"left operand of {slot}")
        self.reference(f"right operand of {slot}")
        self.emit(op)

    def value_or_arithmetic(self, slot):
        shape = self.c.choose(f"How should {slot} be computed?", [
            ("value", "one column, reference, carry, or literal"),
            ("arithmetic", "arithmetic on two values"),
        ])
        if shape == "value":
            self.reference(slot)
        else:
            self.arithmetic(slot)

    def comparison(self, slot):
        op = self.c.choose(f"Comparison for {slot}?", _COMPARISONS)
        self.reference(f"left side of {slot}")
        self.reference(f"right side of {slot}")
        self.emit(op)

    def predicate(self, slot, depth=0):
        """Build a condition; bounded nesting covers Boolean combinations."""
        options = [("value", "a numeric value used as a Boolean"),
                   ("compare", "a comparison of two values")]
        if depth < 1:
            options.extend([("logic", "AND or OR of two conditions"),
                            ("not", "NOT of one condition")])
        shape = self.c.choose(f"Choose the condition for {slot}.", options)
        if shape == "value":
            self.reference(slot)
        elif shape == "compare":
            self.comparison(slot)
        elif shape == "not":
            self.predicate(f"negated condition for {slot}", depth + 1)
            self.emit(17)
        else:
            op = self.c.choose(f"Boolean operation for {slot}?", [
                (15, "both conditions are true (AND)"),
                (16, "either condition is true (OR)"),
            ])
            self.predicate(f"left condition of {slot}", depth + 1)
            self.predicate(f"right condition of {slot}", depth + 1)
            self.emit(op)

    def guided(self, slot):
        """Build common expressions directly, leaving nesting to the stack editor."""
        shape = self.c.choose(f"Choose the computation for {slot}.", [
            ("value", "one column, reference, carry, or literal"),
            ("arithmetic", "add, subtract, multiply, divide, or remainder"),
            ("compare", "compare two values"),
            ("logic", "combine conditions with AND, OR, or NOT"),
            ("if", "select a value using a condition"),
            ("custom", "build a nested calculation step by step"),
        ])
        if shape == "value":
            self.reference(slot)
        elif shape == "arithmetic":
            self.arithmetic(slot)
        elif shape == "compare":
            self.comparison(slot)
        elif shape == "logic":
            op = self.c.choose(f"Boolean operation for {slot}?", [
                (15, "AND of two conditions"),
                (16, "OR of two conditions"),
                (17, "NOT of one condition"),
            ])
            self.predicate(f"condition of {slot}", 1)
            if op != 17:
                self.predicate(f"second condition of {slot}", 1)
            self.emit(op)
        elif shape == "if":
            self.predicate(f"condition of {slot}")
            self.value_or_arithmetic(f"true branch of {slot}")
            self.value_or_arithmetic(f"false branch of {slot}")
            self.emit(18)
        else:
            self.custom(slot)

    def custom(self, slot):
        """Iteratively construct arbitrary postfix expressions without recursion."""
        base = self.height
        while True:
            options = []
            if self.height < 10:
                options.append(("push", "push a column, reference, carry, or literal"))
            if self.height >= base + 2:
                options.extend([
                    ("arithmetic", "apply arithmetic to the top two values"),
                    ("compare", "compare the top two values"),
                    ("logic", "apply AND or OR to the top two values"),
                ])
            if self.height > base:
                options.append(("unary", "apply NOT, absolute value, or negation"))
            if self.height >= base + 3:
                options.append(("if", "use the last three values as condition, true, false"))
            if self.height == base + 1:
                options.append(("done", "finish this expression"))
            action = self.c.choose(
                f"Custom {slot}: stack has {self.height} value(s). Next action?", options)
            if action == "push":
                self.reference(slot)
            elif action == "arithmetic":
                self.emit(self.c.choose("Arithmetic operation?", _ARITHMETIC))
            elif action == "compare":
                self.emit(self.c.choose("Comparison operation?", _COMPARISONS))
            elif action == "logic":
                self.emit(self.c.choose("Boolean operation?", [
                    (15, "AND"), (16, "OR")]))
            elif action == "unary":
                self.emit(self.c.choose("Unary operation?", [
                    (17, "Boolean NOT"),
                    (19, "absolute value"),
                    (20, "negation"),
                ]))
            elif action == "if":
                self.emit(18)
            else:
                break
        if self.height != base + 1:
            raise Clarify("The custom expression must produce one value.")


def compose(c, fid):
    """Interactively stage a complete new or replacement program for ``fid``."""
    mode = c.choose("Which records should feed this function?", [
        (0, "latest row and scalar references only"),
        (1, "fold across rows using a carry"),
    ])
    combine = None
    if mode:
        combine = c.choose("How should each row update the carry?", [
            ("sum", "add a per-row contribution to the carry"),
            ("product", "multiply the carry by a per-row contribution"),
            ("custom", "construct the complete next-carry expression"),
        ])
        seed = c.number("Initial carry before any rows?",
                        [1, 0] if combine == "product" else [0, 1])
    else:
        seed = 0

    program = _Program(c, fid, mode)
    program.start(seed)

    if not mode:
        program.guided("result")
    else:
        guarded = c.choose("Which rows should change the carry?", [
            (False, "every row"),
            (True, "only rows satisfying a condition"),
        ])
        if guarded:
            program.predicate("row guard")

        if combine == "custom":
            program.guided("next carry")
        else:
            program.emit(3, 0)
            program.value_or_arithmetic("per-row contribution")
            program.emit(7 if combine == "sum" else 9)

        if guarded:
            program.emit(3, 0)       # Retain the old carry when the guard fails.
            program.emit(18)

    program.finish()
