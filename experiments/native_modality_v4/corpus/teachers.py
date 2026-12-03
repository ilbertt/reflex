"""Offline verified programs. The neural inference path does not call these constructors."""
from dataclasses import replace
from .. import storage as vm
from .cases import STRINGS, layout, library_handles

_ATTRIBUTES = ((vm.PROJECT, "project"), (vm.DATE, "date"), (vm.EXT, "type"), (vm.ORIGINAL, "original filename"))


def block(obj, out, code, version=0):
    return [(vm.BEGIN, vm.FILE, out), *((vm.APPEND, *row) for row in code), (vm.SAVE, obj, version)]


def memory_lessons():
    return [(label, f"Make a reusable block returning a file's {label}.",
             block(slot, vm.STR, [(vm.ARG,), (vm.META, field)]))
            for slot, (field, label) in enumerate(_ATTRIBUTES, 1)]


def teacher(case, memory=False, version=None):
    if version is None:
        version = int(bool(case.previous))
    handles = library_handles(case)
    op_for = {field: ((vm.CALL, handles[slot]) if memory else (vm.META, field))
              for slot, (field, _) in enumerate(_ATTRIBUTES, 1)}
    arg, root, child, move = (vm.ARG,), (vm.ROOT,), (vm.CHILD_DIR,), (vm.MOVE,)
    def regroup(*keys):
        code = [arg, root]
        for field in keys:
            code.extend([arg, op_for[field], child])
        return code + [move]

    rename = [arg, arg, op_for[vm.PROJECT], (vm.CONST_STR, 1), (vm.CONCAT,),
              arg, op_for[vm.ORIGINAL], (vm.CONCAT,), (vm.RENAME,)]
    extra = []
    simple = {"project": vm.PROJECT, "type": vm.EXT, "date": vm.DATE}
    if case.law in simple:
        code = regroup(simple[case.law])
    elif case.law == "rename":
        code = rename
    elif case.law == "nested_project_date":
        code = regroup(vm.PROJECT, vm.DATE)
    elif case.law == "group_rename":
        code = regroup(vm.EXT) + rename
    elif case.law in ("duplicates", "versions"):
        peer = (vm.PEER,)
        if case.law == "versions":
            field, ver = (vm.META, vm.GROUP), (vm.META, vm.VERSION)
            predicate = [arg, field, peer, field, (vm.EQ,), arg, ver, peer, ver, (vm.LT,), (vm.AND,)]
            on_match, otherwise = 3, 2
        else:
            ident, content = (vm.META, vm.ID), (vm.CONTENT,)
            predicate = [arg, content, peer, content, (vm.EQ,), peer, ident, arg, ident, (vm.LT,), (vm.AND,)]
            on_match, otherwise = 5, 4
        def put(folder_id):
            return [arg, root, (vm.CONST_STR, folder_id), child, move]
        yes, no = put(on_match), put(otherwise)
        test = [arg, (vm.ANY, 13)]
        choose = test + [(vm.IF_FALSE_SKIP, len(yes))] + yes + test + [(vm.NOT,), (vm.IF_FALSE_SKIP, len(no))] + no
        extra = block(13, vm.BOOL, predicate) + block(14, vm.VOID, choose)
        code = [(vm.EACH_FILE, 14)]
    else:
        raise ValueError(case.law)
    return ([(vm.OBJECTS,)] if memory else []) + extra + block(16, vm.VOID, code, version) + [(vm.ACTIVATE, 16, version + 1)]


def checked(session, actions):
    for action in actions:
        reply = session.step(action)
        if reply[0] != vm.OK:
            raise ValueError(f"refused numeric teacher action {action}: status {reply[0]}")


def build(case, memory=False, learned_library=None):
    initial, _ = layout(case)
    session = vm.Storage(initial, strings=STRINGS)
    if memory:
        if learned_library is None:
            learned_library = {i: row[2] for i, row in enumerate(memory_lessons(), 1)}
        slots = library_handles(case)
        for key, actions in learned_library.items():
            canonical = int(key)
            # Relocate the exported helper object into a case-local slot. Bodies have no dependencies.
            # Only imports are relocated; the controller's action stream is never modified.
            relocated = []
            for action in actions:
                action = tuple(action)
                if action[0] == vm.SAVE:
                    if action[1] != canonical:
                        raise ValueError("learned library manifest and object handle disagree")
                    action = (vm.SAVE, slots[canonical], action[2])
                relocated.append(action)
            checked(session, relocated)
    if case.previous:
        previous = replace(case, law=case.previous, previous="")
        checked(session, teacher(previous))
    return session
