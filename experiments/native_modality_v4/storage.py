"""Reflex v4 bounded numeric storage device. The guest has no path to a host file."""
from __future__ import annotations

import hashlib
import plistlib
import sqlite3
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, field
from threading import RLock

DEPENDENCIES, STATUS, PROBE_STRINGS = 13, 14, 15

VOID, FILE, DIR, STR, INT, BOOL, BYTES = range(7)
OK, SYNTAX, TYPE, HANDLE, REVISION, PERMISSION, QUOTA, CONFLICT, UNAVAILABLE = range(9)
CATALOG, OBJECTS, BEGIN, APPEND, PROBE, SAVE, ACTIVATE, RUN, STRINGS, DISCARD, INSPECT, READ = range(1, 13)
(ARG, META, ROOT, CHILD_DIR, MOVE, RENAME, CALL, CONST_STR, CONCAT, EQ, IF_FALSE_SKIP,
 DUP, DROP, CONTENT, CONST_INT, LT, ANY, PEER, AND, NOT, EACH_FILE, CREATE) = range(1, 23)
NAME, PROJECT, DATE, EXT, GROUP, VERSION, PARENT, ORIGINAL, ID = range(1, 10)
FIELDS = ("name", "project", "date", "type", "group", "version", "parent", "original", "id")
FIELD_TYPES = (STR, STR, STR, STR, STR, INT, DIR, STR, INT)
READ_GRANT, WRITE_GRANT, INSTALL_GRANT = 1, 2, 4
ALL_GRANTS = READ_GRANT | WRITE_GRANT | INSTALL_GRANT
MAX_NODES, MAX_STRINGS, MAX_CODE, MAX_OBJECTS = 192, 1024, 64, 32
MAX_VERSIONS, MAX_STEPS, MAX_DEPTH = 16, 300_000, 12
MAX_FILE_BYTES, MAX_TOTAL_BYTES = 4096, 131072
MAX_SNAPSHOT = 1024 * 1024
MAGIC = b"RFXS4\x00"
ARGUMENT = {META, CALL, CONST_STR, IF_FALSE_SKIP, CONST_INT, ANY, EACH_FILE}
COMMAND_LENGTH = {CATALOG:1, OBJECTS:1, BEGIN:3, PROBE:2, SAVE:3, ACTIVATE:3, RUN:3,
                  STRINGS:1, DISCARD:1, INSPECT:2, READ:2, DEPENDENCIES:3, STATUS:1,
                  PROBE_STRINGS:1}


class Refusal(Exception):
    def __init__(self, status):
        self.status = status
        super().__init__(status)


def require(condition, status):
    if not condition:
        raise Refusal(status)


def integer(value):
    return type(value) is int and -(2**31) <= value < 2**31


def identifier(value, upper):
    return integer(value) and 1 <= value <= upper


def name_ok(name):
    return (type(name) is str and 0 < len(name.encode("utf-8")) <= 120
            and name not in (".", "..") and "/" not in name and "\x00" not in name)


@dataclass
class Memory:
    # Metadata fields store the original values even after a move or rename.
    nodes: dict = field(default_factory=lambda: {1:dict(id=1, kind=DIR, name="", parent=0)})
    strings: list = field(default_factory=list)
    objects: dict = field(default_factory=dict)  # object handle -> list of immutable versions
    active: tuple = ()
    events: int = 0


def intern(m, value):
    require(type(value) is str and len(value.encode("utf-8")) <= 256, QUOTA)
    try:
        return m.strings.index(value) + 1
    except ValueError:
        require(len(m.strings) < MAX_STRINGS, QUOTA)
        m.strings.append(value)
        return len(m.strings)


def string(m, handle):
    require(identifier(handle, len(m.strings)), HANDLE)
    return m.strings[handle - 1]


def node(m, handle, kind=None):
    require(integer(handle) and handle in m.nodes, HANDLE)
    n = m.nodes[handle]
    require(kind is None or n["kind"] == kind, TYPE)
    return n


def child(m, parent, name):
    return next((n for n in m.nodes.values() if n["parent"] == parent and n["name"] == name), None)


def make_dir(m, parent, name):
    node(m, parent, DIR)
    require(name_ok(name), SYNTAX)
    existing = child(m, parent, name)
    if existing is not None:
        require(existing["kind"] == DIR, CONFLICT)
        return existing["id"]
    require(len(m.nodes) < MAX_NODES, QUOTA)
    ident = len(m.nodes) + 1
    intern(m, name)
    m.nodes[ident] = dict(id=ident, kind=DIR, parent=parent, name=name)
    return ident


def folder(m, path):
    require(type(path) is str and path.startswith("/") and len(path) <= 1024, SYNTAX)
    current = 1
    if path == "/":
        return current
    for part in path[1:].split("/"):
        current = make_dir(m, current, part)
    return current


def add_file(m, record):
    require(isinstance(record, dict), SYNTAX)
    parent = record.get("parent", "/")
    parent = folder(m, parent) if type(parent) is str else node(m, parent, DIR)["id"]
    name = record.get("name")
    content = record.get("content")
    if type(content) is str:
        content = content.encode()
    require(name_ok(name) and type(content) is bytes, SYNTAX)
    require(len(content) <= MAX_FILE_BYTES and len(m.nodes) < MAX_NODES, QUOTA)
    require(sum(len(n.get("content", b"")) for n in m.nodes.values()) + len(content) <= MAX_TOTAL_BYTES, QUOTA)
    require(child(m, parent, name) is None, CONFLICT)
    version = record.get("version", 0)
    require(integer(version), TYPE)
    ident = len(m.nodes) + 1
    new = dict(id=ident, kind=FILE, parent=parent, name=name, original=name, content=content, version=version)
    for key in ("project", "date", "type", "group"):
        value = record.get(key, "")
        intern(m, value)
        new[key] = value
    intern(m, name)
    m.nodes[ident] = new
    return ident


def file_ids(m):
    return tuple(i for i, n in m.nodes.items() if n["kind"] == FILE)


def metadata(m, ident, key):
    require(identifier(key, len(FIELDS)), HANDLE)
    value = node(m, ident, FILE)[FIELDS[key - 1]]
    kind = FIELD_TYPES[key - 1]
    return (kind, intern(m, value) if kind == STR else value)


def object_at(m, ident, version=None):
    require(identifier(ident, MAX_OBJECTS) and ident in m.objects, HANDLE)
    versions = m.objects[ident]
    if version is None:
        version = len(versions)
    require(identifier(version, len(versions)), REVISION)
    return versions[version - 1]


@dataclass
class Block:
    input: int
    output: int
    code: tuple
    deps: dict  # numerical handles are bound to immutable versions on verification
    peer: bool


def instruction(words):
    require(words and 1 <= words[0] <= CREATE and len(words) == 1 + (words[0] in ARGUMENT), SYNTAX)
    op = words[0]
    if op in (ANY, CALL, EACH_FILE):
        require(identifier(words[1], MAX_OBJECTS), HANDLE)
    elif op == META:
        require(identifier(words[1], len(FIELDS)), HANDLE)
    elif op == IF_FALSE_SKIP:
        require(0 < words[1] <= MAX_CODE, SYNTAX)
    return tuple(words)


def verify(m, input_type, output_type, code):
    require(1 <= input_type <= BYTES and 0 <= output_type <= BYTES and 0 < len(code) <= MAX_CODE, TYPE)
    deps = {}
    uses_peer = False
    states = {0: ()}
    for pc, insn in enumerate(code):
        op, *operand = instruction(insn)
        # Both outcomes of every forward branch are checked, including code never
        # taken by the current probe file. Merges must have identical typed stacks.
        stack = list(states[pc])
        def consume(*types):
            require(len(stack) >= len(types) and tuple(stack[-len(types):]) == types, TYPE)
            del stack[-len(types):]
        if op == ARG:
            stack.append(input_type)
        elif op == META:
            consume(FILE)
            stack.append(FIELD_TYPES[operand[0] - 1])
        elif op == ROOT:
            stack.append(DIR)
        elif op == CHILD_DIR:
            consume(DIR, STR)
            stack.append(DIR)
        elif op == MOVE:
            consume(FILE, DIR)
        elif op == RENAME:
            consume(FILE, STR)
        elif op in (CALL, ANY, EACH_FILE):
            ident = operand[0]
            target = object_at(m, ident)
            deps[ident] = len(m.objects[ident])
            if op == CALL:
                consume(target.input)
                if target.output != VOID:
                    stack.append(target.output)
                uses_peer |= target.peer
            elif op == ANY:
                require((target.input, target.output) == (FILE, BOOL), TYPE)
                consume(FILE)
                stack.append(BOOL)
            else:
                require((target.input, target.output) == (FILE, VOID) and not target.peer, TYPE)
        elif op == CONST_STR:
            string(m, operand[0])
            stack.append(STR)
        elif op == CONCAT:
            consume(STR, STR)
            stack.append(STR)
        elif op == EQ:
            require(len(stack) >= 2 and stack[-1] == stack[-2], TYPE)
            del stack[-2:]
            stack.append(BOOL)
        elif op == IF_FALSE_SKIP:
            consume(BOOL)
        elif op == DUP:
            require(bool(stack), TYPE)
            stack.append(stack[-1])
        elif op == DROP:
            require(bool(stack), TYPE)
            stack.pop()
        elif op == CONTENT:
            consume(FILE)
            stack.append(BYTES)
        elif op == CONST_INT:
            stack.append(INT)
        elif op == LT:
            consume(INT, INT)
            stack.append(BOOL)
        elif op == PEER:
            stack.append(FILE)
            uses_peer = True
        elif op == AND:
            consume(BOOL, BOOL)
            stack.append(BOOL)
        elif op == NOT:
            consume(BOOL)
            stack.append(BOOL)
        elif op == CREATE:
            consume(DIR, STR, BYTES)
            stack.append(FILE)
        require(len(stack) <= 32, QUOTA)
        destinations = [pc + 1]
        if op == IF_FALSE_SKIP:
            destinations.append(pc + 1 + operand[0])
        for dest in destinations:
            require(dest <= len(code), SYNTAX)
            require(states.setdefault(dest, tuple(stack)) == tuple(stack), TYPE)
    require(states[len(code)] == (() if output_type == VOID else (output_type,)), TYPE)
    return Block(input_type, output_type, tuple(tuple(i) for i in code), deps, uses_peer)


@dataclass
class Fuel:
    remaining: int = MAX_STEPS
    def charge(self):
        require(self.remaining > 0, QUOTA)
        self.remaining -= 1


def execute(m, block, arg, fuel, grants, depth=0, peer=None):
    """Only numeric instructions are fetched. Verification establishes all stack types."""
    require(depth < MAX_DEPTH, QUOTA)
    require(not block.peer or peer is not None, TYPE)
    def write():
        require(grants & WRITE_GRANT, PERMISSION)
    stack = []
    pc = 0
    while pc < len(block.code):
        fuel.charge()
        op, *operands = block.code[pc]
        pc += 1
        if op == ARG:
            stack.append(arg)
        elif op == META:
            stack.append(metadata(m, stack.pop(), operands[0])[1])
        elif op == ROOT:
            stack.append(1)
        elif op == CHILD_DIR:
            name, parent = string(m, stack.pop()), stack.pop()
            if child(m, parent, name) is None:
                write()
            stack.append(make_dir(m, parent, name))
        elif op in (MOVE, RENAME):
            value, file = stack.pop(), stack.pop()
            n = node(m, file, FILE)
            parent = node(m, value, DIR)["id"] if op == MOVE else n["parent"]
            name = string(m, value) if op == RENAME else n["name"]
            require(name_ok(name), SYNTAX)
            existing = child(m, parent, name)
            require(existing is None or existing["id"] == file, CONFLICT)
            write()
            n.update(parent=parent, name=name)
        elif op in (CALL, ANY, EACH_FILE):
            ident = operands[0]
            target = object_at(m, ident, block.deps[ident])
            if op == CALL:
                result = execute(m, target, stack.pop(), fuel, grants, depth + 1, peer)
                if target.output != VOID:
                    stack.append(result)
            elif op == ANY:
                outer = stack.pop()
                # Predicate evaluation is read-only, even for an effectful callee.
                result = any(execute(m, target, outer, fuel, READ_GRANT, depth + 1, other)
                             for other in file_ids(m) if other != outer)
                stack.append(int(result))
            else:
                for file in file_ids(m):
                    execute(m, target, file, fuel, grants, depth + 1)
        elif op == CONST_STR:
            stack.append(operands[0])
        elif op == CONCAT:
            right, left = string(m, stack.pop()), string(m, stack.pop())
            stack.append(intern(m, left + right))
        elif op == EQ:
            stack.append(int(stack.pop() == stack.pop()))
        elif op == IF_FALSE_SKIP:
            if not stack.pop():
                pc += operands[0]
        elif op == DUP:
            stack.append(stack[-1])
        elif op == DROP:
            stack.pop()
        elif op == CONTENT:
            stack.append(node(m, stack.pop(), FILE)["content"])
        elif op == CONST_INT:
            stack.append(operands[0])
        elif op == LT:
            right, left = stack.pop(), stack.pop()
            stack.append(int(left < right))
        elif op == PEER:
            stack.append(peer)
        elif op == AND:
            right, left = stack.pop(), stack.pop()
            stack.append(int(left and right))
        elif op == NOT:
            stack.append(int(not stack.pop()))
        elif op == CREATE:
            content, name, parent = stack.pop(), string(m, stack.pop()), stack.pop()
            write()
            stack.append(add_file(m, dict(name=name, parent=parent, content=content)))
    return stack[0] if stack else 0


def encode(m):
    # Binary persistence at the host boundary. Program words remain binary integers.
    payload = dict(nodes=list(m.nodes.values()), strings=m.strings, active=m.active, events=m.events, objects=[])
    for ident, versions in m.objects.items():
        for b in versions:
            payload["objects"].append([ident, b.input, b.output, b.code, list(b.deps.items()), b.peer])
    packed = plistlib.dumps(payload, fmt=plistlib.FMT_BINARY, sort_keys=True)
    require(len(packed) <= MAX_SNAPSHOT, QUOTA)
    return MAGIC + hashlib.sha256(packed).digest() + packed


def decode(blob):
    # Administrative save images come from dump() or a capability-checked database.
    require(type(blob) is bytes and blob.startswith(MAGIC)
            and len(blob) <= MAX_SNAPSHOT + len(MAGIC) + 32, SYNTAX)
    offset = len(MAGIC) + 32
    packed = blob[offset:]
    require(hashlib.sha256(packed).digest() == blob[len(MAGIC):offset], CONFLICT)
    raw = plistlib.loads(packed, fmt=plistlib.FMT_BINARY)
    m = Memory(nodes={n["id"]:n for n in raw["nodes"]}, strings=raw["strings"],
               active=tuple(raw["active"]), events=raw["events"])
    for ident, inp, out, code, deps, peer in raw["objects"]:
        block = Block(inp, out, tuple(tuple(row) for row in code), dict(deps), peer)
        m.objects.setdefault(ident, []).append(block)
    return m


class Device:
    """One memory image shared by host-granted sessions. Only host code chooses its backing."""
    def __init__(self, m):
        self.memory = m
        self.lock = RLock()
        self.persist = None


class Storage:
    """A session with its own ephemeral draft and numeric handles scoped to one device."""
    def __init__(self, files=(), strings=(), directories=()):
        m = Memory()
        for value in strings:
            intern(m, value)
        intern(m, "")
        for path in directories:
            folder(m, path)
        for record in files:
            add_file(m, record)
        self._attach(Device(m), ALL_GRANTS)

    def _attach(self, device, grants):
        self._device = device
        self._grants = grants
        self._draft = None
        self._probe_strings = ()
        self._preview_deps = None

    def restrict(self, grants):
        """Trusted caller gives another guest an attenuated capability."""
        require(integer(grants) and grants >= 0 and not (grants & ~self._grants), PERMISSION)
        session = self.__class__.__new__(self.__class__)
        session._attach(self._device, grants)
        return session

    def dump(self):
        with self._device.lock:
            require(self._grants == ALL_GRANTS, PERMISSION)
            return encode(self._device.memory)

    @classmethod
    def load(cls, blob):
        s = cls.__new__(cls)
        s._attach(Device(decode(blob)), ALL_GRANTS)
        return s

    def _commit(self, m):
        if self._device.persist is not None:
            try:
                self._device.persist(m)
            except sqlite3.DatabaseError as exc:
                raise Refusal(UNAVAILABLE) from exc
        self._device.memory = m

    def mount(self, kernel):
        """Host-only. Pin a new image to a v3 capability and the kernel's existing SQLite store."""
        from experiments.native_modality_v3.workbench import volumes
        with self._device.lock:
            image = self.dump()
            require(self._device.persist is None, CONFLICT)
            volumes.initialize(kernel)
            with closing(kernel.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                ticket = volumes.allocate(db, 1)
                row = volumes.authorized(db, ticket, True)
                db.execute("""CREATE TABLE IF NOT EXISTS wb_storage_v4
                           (volume INTEGER PRIMARY KEY, rev INTEGER NOT NULL, image BLOB NOT NULL)""")
                db.execute("INSERT INTO wb_storage_v4 VALUES (?,1,?)", (row["id"], image))
            self._bind(kernel, ticket, 1)
            return ticket

    @classmethod
    def reopen(cls, kernel, ticket):
        from experiments.native_modality_v3.workbench import volumes
        with closing(kernel.connect()) as db:
            row = volumes.authorized(db, ticket, True)
            image = db.execute("SELECT rev,image FROM wb_storage_v4 WHERE volume=?", (row["id"],)).fetchone()
            require(image is not None, HANDLE)
        s = cls.load(image["image"])
        s._bind(kernel, ticket, image["rev"])
        return s

    def _bind(self, kernel, ticket, revision):
        from experiments.native_modality_v3.workbench import volumes
        def persist(m):
            nonlocal revision
            encoded = encode(m)
            with closing(kernel.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                row = volumes.authorized(db, ticket, True)
                result = db.execute("UPDATE wb_storage_v4 SET rev=rev+1,image=? WHERE volume=? AND rev=?",
                                    (encoded, row["id"], revision))
                require(result.rowcount == 1, REVISION)
            revision += 1
        self._device.persist = persist

    @property
    def events(self):
        with self._device.lock:
            require(self._grants & READ_GRANT, PERMISSION)
            return self._device.memory.events

    def snapshot(self):
        """Host audit view. The neural controller sees numeric step() replies only."""
        with self._device.lock:
            require(self._grants & READ_GRANT, PERMISSION)
            m = self._device.memory
            result = []
            for n in m.nodes.values():
                parts = []
                current = n
                while current["parent"]:
                    parts.append(current["name"])
                    current = m.nodes[current["parent"]]
                result.append(dict(n, path="/" + "/".join(reversed(parts)),
                                   kind="file" if n["kind"] == FILE else "dir"))
            return result

    def arrive(self, record):
        """Host injection of a synthetic file and its installed event, in one transaction."""
        with self._device.lock:
            try:
                require(self._grants & WRITE_GRANT, PERMISSION)
                m = deepcopy(self._device.memory)
                handle = add_file(m, record)
                if m.active:
                    b = object_at(m, *m.active)
                    execute(m, b, handle, Fuel(), self._grants)
                    m.events += 1
                self._commit(m)
                return (OK, handle)
            except Refusal as exc:
                return (exc.status,)

    def _run(self, committed, block, argument, probe):
        m = deepcopy(committed)
        if block.input in (FILE, DIR):
            node(m, argument, block.input)
        elif block.input == STR:
            string(m, argument)
        elif block.input == BOOL:
            require(argument in (0, 1), TYPE)
        elif block.input == BYTES:
            argument = node(m, argument, FILE)["content"]
        value = execute(m, block, argument, Fuel(), self._grants)
        changed = []
        for ident, n in m.nodes.items():
            if n["kind"] == FILE and n != committed.nodes.get(ident):
                changed.extend((ident, n["parent"], intern(m, n["name"])))
        result = (len(value), *value) if block.output == BYTES else (value,)
        if probe:
            self._probe_strings = tuple(m.strings)
        elif m != committed:
            require(self._grants & WRITE_GRANT, PERMISSION)
            self._commit(m)
        return (OK, block.output, *result, len(changed) // 3, *changed)

    def _dispatch(self, a):
        require(self._grants & READ_GRANT, PERMISSION)
        require(type(a) in (tuple, list) and 1 <= len(a) <= 3 and all(integer(w) for w in a), SYNTAX)
        action = a[0]
        if action == APPEND:
            require(len(a) >= 2, SYNTAX)
        else:
            require(action in COMMAND_LENGTH and COMMAND_LENGTH[action] == len(a), SYNTAX)
        m = self._device.memory
        if action == CATALOG:
            words = [OK, len(m.nodes)]
            for n in m.nodes.values():
                words.extend((n["id"], n["kind"], n["parent"], intern(m, n["name"])))
            return tuple(words)
        if action == INSPECT:
            return (OK, *(metadata(m, a[1], k)[1] for k in range(1, len(FIELDS) + 1)))
        if action == READ:
            data = node(m, a[1], FILE)["content"]
            return (OK, len(data), *data)
        if action == STATUS:
            return (OK, *(m.active or (0, 0)), m.events)
        if action == DEPENDENCIES:
            b = object_at(m, a[1], a[2])
            return (OK, len(b.deps), *(n for pair in sorted(b.deps.items()) for n in pair))
        if action in (STRINGS, PROBE_STRINGS):
            strings = m.strings if action == STRINGS else self._probe_strings
            words = [OK, len(strings)]
            for i, s in enumerate(strings, 1):
                data = s.encode()
                words.extend((i, len(data), *data))
            return tuple(words)
        if action == OBJECTS:
            words = [OK, len(m.objects)]
            for ident, versions in sorted(m.objects.items()):
                b = versions[-1]
                raw = [v for i in b.code for v in (len(i), *i)]
                words.extend((ident, len(versions), b.input, b.output, len(b.code), len(raw), *raw))
            return tuple(words)
        if action == BEGIN:
            require(FILE <= a[1] <= BYTES and VOID <= a[2] <= BYTES, TYPE)
            self._preview_deps = None
            self._draft = (a[1], a[2], [])
            return (OK,)
        if action == DISCARD:
            self._preview_deps = None
            self._draft = None
            return (OK,)
        if action in (APPEND, PROBE, SAVE):
            require(self._draft is not None, HANDLE)
            inp, out, code = self._draft
            if action == APPEND:
                require(len(code) < MAX_CODE, QUOTA)
                code.append(instruction(a[1:]))
                self._preview_deps = None
                return (OK, len(code))
            block = verify(m, inp, out, code)
            if action == PROBE:
                result = self._run(m, block, a[1], probe=True)
                self._preview_deps = block.deps
                return result
            require(self._grants & INSTALL_GRANT, PERMISSION)
            require(self._preview_deps is None or self._preview_deps == block.deps, REVISION)
            ident, expected = a[1:]
            require(identifier(ident, MAX_OBJECTS), HANDLE)
            old = m.objects.get(ident, ())
            require(expected == len(old), REVISION)
            require(len(old) < MAX_VERSIONS, QUOTA)
            if old:
                require((old[-1].input, old[-1].output) == (inp, out), TYPE)
            updated = deepcopy(m)
            updated.objects.setdefault(ident, []).append(block)
            self._commit(updated)
            self._draft = None
            return (OK, ident, expected + 1)
        if action == ACTIVATE:
            require(self._grants & INSTALL_GRANT and self._grants & WRITE_GRANT, PERMISSION)
            ident, version = a[1:]
            block = object_at(m, ident, version)
            require((block.input, block.output) == (FILE, VOID) and not block.peer, TYPE)
            updated = deepcopy(m)
            fuel = Fuel()
            for f in file_ids(updated):
                execute(updated, block, f, fuel, self._grants)
            updated.active = (ident, version)
            self._commit(updated)
            return (OK, ident, version)
        if action == RUN:
            return self._run(m, object_at(m, a[1]), a[2], probe=False)
        raise Refusal(SYNTAX)

    def step(self, action):
        """The only guest command interface. It accepts integer packets and returns integer observations."""
        with self._device.lock:
            try:
                return self._dispatch(action)
            except Refusal as exc:
                return (exc.status,)
