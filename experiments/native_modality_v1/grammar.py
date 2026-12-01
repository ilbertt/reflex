"""Incremental, task-independent RABI v0 syntax and operand/handle type masks."""

from functools import lru_cache

BLOCK, COMMIT = 64, 65
REG32 = tuple(range(80, 96))
REG64 = tuple(range(96, 112))
HANDLES = tuple(range(513, 769))
REGIONS = (801, 802, 803)
IMMEDIATE = 114
MEMORY = (112, 113, 116)
STARTS = {
    "r32": REG32, "r64": REG64, "m8": (116,), "m32": (112,), "m64": (113,),
    "region": REGIONS, "handle": HANDLES, "cl": (115,),
    "i32u": (IMMEDIATE,), "s32": (IMMEDIATE,), "i64": (IMMEDIATE,), "shift": (IMMEDIATE,),
}
BOUNDS = {"i32u": (-(1 << 31), (1 << 32)-1), "s32": (-(1 << 31), (1 << 31)-1),
          "i64": (-(1 << 63), (1 << 63)-1), "shift": (0, 255)}


def _forms():
    forms = {op: [] for op in range(1, 45)}
    for r, m, imm in (("r32", "m32", "i32u"), ("r64", "m64", "s32")):
        for op in range(1, 8):
            forms[op].extend([(r, r), (r, m), (m, r), (r, "i64" if op == 1 and r == "r64" else imm),
                              (m, imm)])
        forms[1].append((r, "region"))
        forms[8].extend([(r, r), (m, r), (r, imm), (m, imm)])
        # LEA's address size is independent of its destination width.
        forms[9].extend((r, width) for width in ("m8", "m32", "m64"))
        forms[10].extend([(r, r), (r, m), (r, imm), (r, r, imm), (r, m, imm)])
        for op in range(11, 17):
            forms[op].extend([(r,), (m,)])
        for op in range(17, 20):
            forms[op].extend([(r, "cl"), (m, "cl"), (r, "shift"), (m, "shift")])
    for op in (20, 21):
        forms[op] = [("r64",)]
    for op in (22, *range(37, 43)):
        forms[op] = [()]
    for op in range(23, 37):
        forms[op] = [("handle",)]
    forms[43] = [("r32", "m8")]
    forms[44] = [("r64", "r32"), ("r64", "m32")]
    return {op: tuple(variants) for op, variants in forms.items()}


FORMS = _forms()
OPS = tuple(FORMS)


@lru_cache(maxsize=256)
def _starts(forms):
    return frozenset(word for form in forms if form for word in STARTS[form[0]])


@lru_cache(maxsize=8192)
def _advance(forms, word):
    matching = [f for f in forms if f and word in STARTS[f[0]]]
    return tuple(dict.fromkeys(f[1:] for f in matching)), matching[0][0]


@lru_cache(maxsize=1024)
def _digits(kind, count, positive_room, negative_room, parity):
    # "room" counts representable units remaining at the current power of 128.
    # Non-final digits need room for at least one future nonzero final digit.
    choices = []
    for d in range(128):
        sign = (d & 1) if parity is None else parity
        room = negative_room if sign else positive_room
        if (count == 0 or d != 0) and d <= room:
            choices.append(256+d)
        if d+128 <= room:
            choices.append(384+d)
    return tuple(sorted(choices))


class Grammar:
    """Use one state per generated stream. All public IDs are local numerical symbols."""

    def __init__(self):
        self.phase = "start"
        self.done = False
        self.count = 0
        self.defined = set()
        self.unresolved = set()
        self.has_instruction = False
        self.forms = ()
        self.integer_kind = None
        self.scale_choices = ()
        self._mask = None

    def _commands(self):
        words = list(OPS)
        if len(self.defined) < len(HANDLES):
            words.append(BLOCK)
        if self.has_instruction and not self.unresolved:
            words.append(COMMIT)
        return words

    def _choices(self):
        if self.done or self.count >= 65536:
            return ()
        if self.phase == "start":
            return (BLOCK,)
        if self.phase == "block":
            return tuple(h for h in HANDLES if h not in self.defined) if self.defined else (513,)
        if self.phase == "base":
            return tuple(range(128, 144))
        if self.phase == "index":
            return tuple(i for i in range(144, 161) if i != 148)
        if self.phase == "scale":
            return self.scale_choices
        if self.phase == "digits":
            lo, hi = BOUNDS[self.integer_kind]
            pos = ((hi*2) - self.partial) >> self.shift
            neg = ((-lo*2-1) - self.partial) >> self.shift
            parity = self.partial & 1 if self.shift else None
            # Only the cutoff for the next (seven-bit) digit affects this mask.
            return _digits(self.integer_kind, bool(self.shift), min(256, pos), min(256, neg), parity)
        choices = _starts(self.forms)
        if () in self.forms:
            choices = choices.union(self._commands())
        return tuple(sorted(choices))

    def allowed(self):
        if self._mask is None:
            self._mask = self._choices()
        return list(self._mask)

    @property
    def pointer_kind(self):
        if self.phase == "block":
            return "block_definition"
        if self.phase == "operands" and any(f and f[0] == "handle" for f in self.forms):
            return "block_reference"
        if self.phase == "operands" and any(f and f[0] == "region" for f in self.forms):
            return "region_or_other_operand"
        return None

    def _integer(self, kind):
        self.phase, self.integer_kind = "digits", kind
        self.partial = self.shift = 0

    def push(self, word):
        if self._mask is None:
            self._mask = self._choices()
        if type(word) is not int or word not in self._mask:
            raise ValueError(f"invalid RABI symbol {word!r} in {self.phase}")
        self._mask = None
        self.count += 1
        if self.phase == "block":
            self.defined.add(word)
            self.unresolved.discard(word)
            self.phase, self.forms = "operands", ((),)
        elif self.phase == "base":
            self.phase = "index"
        elif self.phase == "index":
            self.phase = "scale"
            self.scale_choices = (161,) if word == 160 else (161, 162, 163, 164)
        elif self.phase == "scale":
            self._integer("s32")
        elif self.phase == "digits":
            self.partial |= (word & 127) << self.shift
            self.shift += 7
            if word < 384:
                self.phase = "operands"
        elif word == COMMIT:
            self.done, self.phase = True, "done"
        elif word == BLOCK:
            self.phase = "block"
        elif word in FORMS:
            self.has_instruction = True
            self.phase, self.forms = "operands", FORMS[word]
        else:
            self.forms, kind = _advance(self.forms, word)
            if word == IMMEDIATE:
                self._integer(kind)
            elif word in MEMORY:
                self.phase = "base"
            elif kind == "handle" and word not in self.defined:
                self.unresolved.add(word)


def allowed(prefix):
    state = Grammar()
    for word in prefix:
        state.push(word)
    return state.allowed()
