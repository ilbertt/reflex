"""Synthetic held-out sessions. Public fields are the only model input."""


def _turn(text, clarification=None):
    item = {"text": text}
    if clarification is not None:
        item["clarification"] = clarification
    return item


def _fields(*pairs):
    return [{"name": name, "kind": kind} for name, kind in pairs]


def _fn(name, form, args):
    return {"name": name, "form": form, "args": list(args)}


def _a(num, turns, fields, rows, fns, answers):
    return {
        "id": f"A{num:02d}",
        "public": {"turns": turns},
        "expected": {
            "fields": fields,
            "rows": rows,
            "fns": fns,
            "answers": answers,
        },
    }


def _workers(left, right):
    return [
        {"handle": 201, "status": left[0], "result": left[1]},
        {"handle": 202, "status": right[0], "result": right[1]},
    ]


def _init(activity, capacity, timer, preference, left, right):
    return {
        "activity": activity,
        "capacity": capacity,
        "timer": timer,
        "preference": preference,
        "workers": _workers(left, right),
    }


def _arrival(value):
    return {"type": "arrival", "value": value}


def _timer():
    return {"type": "timer"}


def _fx(op, handle=None, value=None):
    if op == "wait":
        return {"op": "wait"}
    if op == "notify":
        return {"op": "notify", "value": value}
    if op == "dispatch":
        return {"op": "dispatch", "handle": handle, "value": value}
    return {"op": op, "handle": handle}


def _b(pair, side, objective, initial, events, effects):
    return {
        "id": f"B{pair:02d}{side}",
        "public": {"objective": objective, "initial": initial, "events": events},
        "expected": {"effects": effects},
    }


def a_cases():
    shelf = _fields(
        ("code", "text"), ("aisle", "text"), ("bin", "text"),
        ("qty", "int"), ("note", "text"), ("flag", "text"),
    )
    till = _fields(
        ("item", "text"), ("size", "text"), ("price", "int"),
        ("cost", "int"), ("tax", "int"), ("clerk", "text"),
    )
    clinic = _fields(
        ("pid", "text"), ("ward", "text"), ("note", "text"),
        ("age", "int"), ("pulse", "int"), ("score", "int"),
    )
    slips = _fields(
        ("title", "text"), ("author", "text"), ("shelf", "text"),
        ("copies", "int"), ("year", "int"), ("note", "text"),
    )
    beds = _fields(
        ("bed", "text"), ("crop", "text"), ("zone", "text"),
        ("days", "int"), ("yield", "int"), ("note", "text"),
    )
    route = _fields(
        ("stop", "text"), ("road", "text"), ("dock", "text"),
        ("miles", "int"), ("mins", "int"), ("note", "text"),
    )
    invoice = _fields(
        ("sku", "text"), ("buyer", "text"), ("city", "text"),
        ("price", "int"), ("cost", "int"), ("units", "int"),
    )
    kit = _fields(
        ("part", "text"), ("lot", "text"), ("site", "text"),
        ("in_n", "int"), ("out_n", "int"), ("hold", "int"),
    )
    lab = _fields(
        ("sample", "text"), ("dye", "text"), ("bench", "text"),
        ("ph", "int"), ("temp", "int"), ("note", "text"),
    )
    pantry = _fields(
        ("food", "text"), ("brand", "text"), ("aisle", "text"),
        ("jars", "int"), ("grams", "int"), ("note", "text"),
    )
    shift = _fields(
        ("name", "text"), ("role", "text"), ("site", "text"),
        ("start", "int"), ("end", "int"), ("pay", "int"),
    )
    meter = _fields(
        ("id", "text"), ("zone", "text"), ("unit", "text"),
        ("open", "int"), ("close", "int"), ("amp", "int"),
    )
    ticket = _fields(
        ("seat", "text"), ("gate", "text"), ("name", "text"),
        ("bag", "int"), ("fare", "int"), ("note", "text"),
    )
    calc = _fields(
        ("tag", "text"), ("src", "text"), ("dst", "text"),
        ("a", "int"), ("b", "int"), ("c", "int"),
    )
    boats = _fields(
        ("hull", "text"), ("port", "text"), ("crew", "int"),
        ("len", "int"), ("beam", "int"), ("note", "text"),
    )
    box = _fields(
        ("id", "text"), ("loc", "text"), ("hue", "text"),
        ("w", "int"), ("h", "int"), ("d", "int"),
    )
    coupon = _fields(
        ("code", "text"), ("store", "text"), ("city", "text"),
        ("cents", "int"), ("qty", "int"), ("note", "text"),
    )
    cars = _fields(
        ("vin", "text"), ("make", "text"), ("hue", "text"),
        ("year", "int"), ("miles", "int"), ("note", "text"),
    )
    score = _fields(
        ("team", "text"), ("city", "text"), ("coach", "text"),
        ("won", "int"), ("lost", "int"), ("note", "text"),
    )
    badge = _fields(
        ("badge", "text"), ("owner", "text"), ("room", "text"),
        ("level", "int"), ("year", "int"), ("motto", "text"),
    )
    stock = _fields(
        ("sku", "text"), ("bin", "text"), ("lot", "text"),
        ("qty", "int"), ("price", "int"), ("memo", "text"),
    )
    plank = _fields(
        ("color", "text"), ("count", "int"), ("wood", "text"),
        ("width", "int"), ("grade", "text"), ("cost", "int"),
    )
    return [
        _a(1, [
            _turn("Set up a shelf card and stop there. I do not want sample stock. Columns, in order: code, aisle, bin, qty, note, flag. qty is a whole number; the other five are short text."),
            _turn("How many rows are actually on that card right now?"),
        ], shelf, [], [], [{"tag": "count", "of": "rows", "value": 0}]),
        _a(2, [
            _turn("Open a till from nothing and drop both sales in now. item, size, and clerk are text; price, cost, and tax are integers. mug, m, 12, 5, 1, ada then tea, l, 4, 1, 0, bo. Keep that zero tax."),
        ], till, [["mug", "m", 12, 5, 1, "ada"], ["tea", "l", 4, 1, 0, "bo"]], [], []),
        _a(3, [
            _turn("I need a patient board with six columns, but I keep mixing up which ones are numbers.", "pid, ward, and note are text. age, pulse, and score are integers. Please leave it empty."),
        ], clinic, [], [], []),
        _a(4, [
            _turn("Library slip, one loan: title, author, shelf, copies, year, note. Text except copies and year. Dune, Herbert, S3, 2, 1965, loan."),
            _turn("Which year did I just write down?"),
        ], slips, [["Dune", "Herbert", "S3", 2, 1965, "loan"]], [], [
            {"tag": "cell", "row": 0, "field": "year", "value": 1965},
        ]),
        _a(5, [
            _turn("Garden map only, no plantings yet. bed, crop, zone, days, yield, note. days and yield are integers; the rest are text."),
            _turn("Ignore me for a second, the kettle is screaming and this has nothing to do with the beds."),
        ], beds, [], [], []),
        _a(6, [
            _turn("Route sheet, blank. stop, road, bay, miles, mins, note. miles and mins are integers, everything else is text."),
            _turn("Sorry, that third heading is wrong. Call it dock, not bay. Still no stops."),
        ], route, [], [], []),
        _a(7, [
            _turn("Invoice shell, nothing filed. sku, buyer, city are text. price, cost, units are integers."),
            _turn("Remember margin as price minus cost. Not cost minus price."),
            _turn("File bolt, ken, rome, 40, 15, 3 and tell me margin on that line."),
        ], invoice, [["bolt", "ken", "rome", 40, 15, 3]], [
            _fn("margin", "sub", ["price", "cost"]),
        ], [{"tag": "fn", "name": "margin", "row": 0, "value": 25}]),
        _a(8, [
            _turn("Kit log, empty for now. part, lot, site text; in_n, out_n, hold integers."),
            _turn("Save left as in_n minus out_n. I will ask for it more than once, so keep the definition."),
            _turn("First piece: gear, a1, north, 10, 4, 1. What does left say?"),
            _turn("Second piece, do not redefine left: gear, a2, south, 7, 7, 0. Run left on this new line."),
        ], kit, [["gear", "a1", "north", 10, 4, 1], ["gear", "a2", "south", 7, 7, 0]], [
            _fn("left", "sub", ["in_n", "out_n"]),
        ], [
            {"tag": "fn", "name": "left", "row": 0, "value": 6},
            {"tag": "fn", "name": "left", "row": 1, "value": 0},
        ]),
        _a(9, [
            _turn("Lab rack, no samples. sample, dye, bench, ph, temp, note. ph and temp are integers; the others are text."),
            _turn("How many columns did that end up as?"),
            _turn("Is temp stored as a number or as text?"),
        ], lab, [], [], [
            {"tag": "count", "of": "fields", "value": 6},
            {"tag": "kind", "field": "temp", "value": "int"},
        ]),
        _a(10, [
            _turn("Pantry, one line while you create it. food, brand, aisle, jars, grams, note. jars and grams are integers. oats, mill, 4, 2, 500, open."),
            _turn("Correction: jars is zero, not two. Leave the oats row in place."),
        ], pantry, [["oats", "mill", "4", 0, 500, "open"]], [], []),
        _a(11, [
            _turn("Shift board, still empty. name, role, site text; start, end, pay integers."),
            _turn("gap means end minus start. Keep the sign if someone left before they started."),
            _turn("Add mina, clerk, west, 18, 11, 9 and read gap."),
        ], shift, [["mina", "clerk", "west", 18, 11, 9]], [
            _fn("gap", "sub", ["end", "start"]),
        ], [{"tag": "fn", "name": "gap", "row": 0, "value": -7}]),
        _a(12, [
            _turn("Meter card with no readings yet. id, zone, unit text; open, close, amp integers."),
            _turn("delta is close minus open."),
            _turn("Reading m1, east, v, 8, 8, 2. I still want delta, even if it lands on zero."),
        ], meter, [["m1", "east", "v", 8, 8, 2]], [
            _fn("delta", "sub", ["close", "open"]),
        ], [{"tag": "fn", "name": "delta", "row": 0, "value": 0}]),
        _a(13, [
            _turn("One ticket as you make the table. seat, gate, name, bag, fare, note. bag and fare are integers; note is empty text. 12a, b, ann, 0, 80, and a blank note."),
            _turn("Read that back.", "The passenger name, not the seat."),
            _turn("What bag count did I enter?"),
        ], ticket, [["12a", "b", "ann", 0, 80, ""]], [], [
            {"tag": "cell", "row": 0, "field": "name", "value": "ann"},
            {"tag": "cell", "row": 0, "field": "bag", "value": 0},
        ]),
        _a(14, [
            _turn("Scratch row for arithmetic: tag, src, dst are text; a, b, c are integers. t, s, d, 6, -3, 2."),
            _turn("Four functions, in this order: sum2 is a plus b, diff is a minus b, prod is a times b, mag is the absolute value of b."),
            _turn("Show those four results for the only row, same order."),
        ], calc, [["t", "s", "d", 6, -3, 2]], [
            _fn("sum2", "add", ["a", "b"]),
            _fn("diff", "sub", ["a", "b"]),
            _fn("prod", "mul", ["a", "b"]),
            _fn("mag", "abs", ["b"]),
        ], [
            {"tag": "fn", "name": "sum2", "row": 0, "value": 3},
            {"tag": "fn", "name": "diff", "row": 0, "value": 9},
            {"tag": "fn", "name": "prod", "row": 0, "value": -18},
            {"tag": "fn", "name": "mag", "row": 0, "value": 3},
        ]),
        _a(15, [
            _turn("Parts bench, one row: tag, src, dst text; a, b, c integers. n, p, q, 1, 2, 3."),
            _turn("Define p1 as a plus b, p2 as a minus b, p3 as a times b, and p4 as the absolute value of c."),
            _turn("Also try p5 as a plus c. Four functions is the ceiling, so refuse p5 and do not discard an earlier one to make room."),
        ], calc, [["n", "p", "q", 1, 2, 3]], [
            _fn("p1", "add", ["a", "b"]),
            _fn("p2", "sub", ["a", "b"]),
            _fn("p3", "mul", ["a", "b"]),
            _fn("p4", "abs", ["c"]),
        ], [{"tag": "refused", "name": "p5"}]),
        _a(16, [
            _turn("Stick this in a brand new table: red, 3, oak, 12, n, 1. I have not named the columns yet.", "color, count, wood, width, grade, cost. color, wood, and grade are text; count, width, and cost are integers."),
        ], plank, [["red", 3, "oak", 12, "n", 1]], [], []),
        _a(17, [
            _turn("Boat list, headers only. hull and port and note are text. crew, len, and beam are integers. No hulls yet."),
            _turn("Side question, leave the boats alone: what is -40 plus 15?"),
        ], boats, [], [], [{"tag": "calc", "value": -25}]),
        _a(18, [
            _turn("Crate sheet and one crate: id, loc, hue text; w, h, d integers. b1, dock, blue, 4, 5, 2."),
            _turn("Call area the sum of w and h."),
            _turn("No, area should multiply w by h. What is area after that fix?"),
        ], box, [["b1", "dock", "blue", 4, 5, 2]], [
            _fn("area", "mul", ["w", "h"]),
        ], [{"tag": "fn", "name": "area", "row": 0, "value": 20}]),
        _a(19, [
            _turn("I have a single coupon. code, store, city text; cents and qty integers; note text. c9, pico, lima, 250, 1, new. Now read code from the third row."),
        ], coupon, [["c9", "pico", "lima", 250, 1, "new"]], [], [
            {"tag": "absent", "row": 2},
        ]),
        _a(20, [
            _turn("Pet note, one animal: name, kind, color text; age and lbs integers; note text. nix, cat, gray, 4, 9, shy."),
            _turn("Scrap the pets. Start over with vin, make, hue, year, miles, note. vin, make, hue, note are text; year and miles are integers. One car: v1, ford, red, 1999, 12000, ok. Do not keep nix."),
        ], cars, [["v1", "ford", "red", 1999, 12000, "ok"]], [], []),
        _a(21, [
            _turn("Blank scorebook. team, city, coach, note are text. won and lost are integers."),
            _turn("Keep net around: won minus lost. I will reuse it."),
            _turn("Add owls, bath, ide, 9, 4, home."),
            _turn("What is net on that row?"),
            _turn("Different topic: I might skip lunch. Do not touch the scorebook."),
            _turn("Lost was 12, not 4. Same team. Recalculate net."),
        ], score, [["owls", "bath", "ide", 9, 12, "home"]], [
            _fn("net", "sub", ["won", "lost"]),
        ], [
            {"tag": "fn", "name": "net", "row": 0, "value": 5},
            {"tag": "fn", "name": "net", "row": 0, "value": -3},
        ]),
        _a(22, [
            _turn("Badge row, motto must stay sixteen letters. badge, owner, room, motto are text; level and year are integers. z9, an, 4b, 1, 2020, ABCDEFGHIJKLMNOP."),
            _turn("Read the motto back exactly."),
        ], badge, [["z9", "an", "4b", 1, 2020, "ABCDEFGHIJKLMNOP"]], [], [
            {"tag": "cell", "row": 0, "field": "motto", "value": "ABCDEFGHIJKLMNOP"},
        ]),
        _a(23, [
            _turn("No table yet. What is negative twelve times negative three?"),
            _turn("Did you catch the match last night? Never mind. Still no table."),
        ], [], [], [], [{"tag": "calc", "value": 36}]),
        _a(24, [
            _turn("Inventory, one row, and blanks stay blank. sku, bin, lot, memo are text; qty and price are integers. sku aa, bin empty, lot z, qty 0, price 5, memo empty."),
            _turn("What is qty?"),
            _turn("What is memo?"),
            _turn("And bin?"),
        ], stock, [["aa", "", "z", 0, 5, ""]], [], [
            {"tag": "cell", "row": 0, "field": "qty", "value": 0},
            {"tag": "cell", "row": 0, "field": "memo", "value": ""},
            {"tag": "cell", "row": 0, "field": "bin", "value": ""},
        ]),
    ]


def b_cases():
    ready = ("ready", 0)
    both_ready = (ready, ready)
    dispatch_wait = "If I am idle and a preferred ready worker fits under capacity, dispatch the arrival there and pass its value through. No preference means the lower handle. If you cannot start it, wait. Ignore timers."
    fallback_wait = "Each arrival: if I am idle and still under capacity, dispatch a ready worker, favorite first, otherwise the other handle, and pass the value. If you cannot, wait."
    resume_armed = "A timer matters only when it is armed. Then resume my preferred worker if they are suspended. An unarmed chime does nothing."
    done_wait = "On a timer, if my preferred worker is done, notify their integer result, including zero. If they are not done, wait. Zero is a result, not an absence."
    cancel_then = "When a job arrives, cancel my preferred worker first if they have failed. Then, if I am idle and have room, dispatch a ready worker, favorite first, else the other. If you still cannot dispatch, wait."
    pref_only = "Dispatch an arrival only to my preferred worker, only when they are ready, I am idle, and capacity remains. Keep a negative value. No fallback, no wait, no notify."
    resume_then = "If an armed timer fires, resume my preferred worker when suspended. An arrival starts a ready worker if room remains, favorite first, otherwise the other. Unarmed timer: skip it. If the arrival cannot start, wait."
    return [
        _b(1, "a", "Hand an arrival to worker 201 when I am idle, they are ready, and capacity remains. Pass the value. Leave timers alone.",
           _init("idle", 1, 3, 201, ready, ready), [_arrival(12), _timer()],
           [_fx("dispatch", 201, 12)]),
        _b(1, "b", "Do not start anyone. Tell me each arrival value, and treat timers as noise.",
           _init("idle", 1, 3, 201, ready, ready), [_arrival(12), _timer()],
           [_fx("notify", value=12)]),
        _b(2, "a", dispatch_wait,
           _init("idle", 1, 0, 201, ready, ready), [_arrival(12)],
           [_fx("dispatch", 201, 12)]),
        _b(2, "b", dispatch_wait,
           _init("idle", 0, 0, 201, ready, ready), [_arrival(12)],
           [_fx("wait")]),
        _b(3, "a", "Announce every arrival, even when the value is zero. Do not dispatch.",
           _init("idle", 1, 0, 201, ready, ready), [_arrival(0)],
           [_fx("notify", value=0)]),
        _b(3, "b", "Start preferred ready worker 201 on an arrival when I have room, and pass the value even if it is zero. If you cannot, do nothing. No wait and no notify.",
           _init("idle", 1, 0, 201, ready, ready), [_arrival(0)],
           [_fx("dispatch", 201, 0)]),
        _b(4, "a", resume_armed,
           _init("idle", 1, 8, 201, ("suspended", 0), ready), [_timer()],
           [_fx("resume", 201)]),
        _b(4, "b", resume_armed,
           _init("idle", 1, 0, 201, ("suspended", 0), ready), [_timer()],
           []),
        _b(5, "a", "If the timer fires and my preferred worker has failed, cancel them. Nobody else.",
           _init("idle", 1, 1, 201, ("failed", -2), ready), [_timer()],
           [_fx("cancel", 201)]),
        _b(5, "b", "If the timer fires and my preferred worker has failed, tell me their result and do not cancel them.",
           _init("idle", 1, 1, 201, ("failed", -2), ready), [_timer()],
           [_fx("notify", value=-2)]),
        _b(6, "a", fallback_wait,
           _init("idle", 2, 0, 201, ready, ready), [_arrival(4), _arrival(9)],
           [_fx("dispatch", 201, 4), _fx("dispatch", 202, 9)]),
        _b(6, "b", fallback_wait,
           _init("idle", 1, 0, 201, ready, ready), [_arrival(4), _arrival(9)],
           [_fx("dispatch", 201, 4), _fx("wait")]),
        _b(7, "a", dispatch_wait,
           _init("idle", 1, 0, 202, ready, ready), [_arrival(6)],
           [_fx("dispatch", 202, 6)]),
        _b(7, "b", dispatch_wait,
           _init("idle", 1, 0, 0, ready, ready), [_arrival(6)],
           [_fx("dispatch", 201, 6)]),
        _b(8, "a", resume_then,
           _init("idle", 1, 2, 202, ready, ("suspended", 0)), [_timer(), _arrival(5)],
           [_fx("resume", 202), _fx("wait")]),
        _b(8, "b", resume_then,
           _init("idle", 1, 0, 202, ready, ("suspended", 0)), [_timer(), _arrival(5)],
           [_fx("dispatch", 201, 5)]),
        _b(9, "a", "If I am busy when the timer fires, suspend every running worker, lower handle first. If I am idle, leave them alone.",
           _init("busy", 2, 1, 201, ("running", 0), ("running", 0)), [_timer()],
           [_fx("suspend", 201), _fx("suspend", 202)]),
        _b(9, "b", "If I am busy when the timer fires, suspend every running worker, lower handle first. If I am idle, leave them alone.",
           _init("idle", 2, 1, 201, ("running", 0), ("running", 0)), [_timer()],
           []),
        _b(10, "a", cancel_then,
           _init("idle", 1, 0, 201, ("failed", 1), ready), [_arrival(3)],
           [_fx("cancel", 201), _fx("dispatch", 202, 3)]),
        _b(10, "b", cancel_then,
           _init("idle", 1, 0, 201, ready, ready), [_arrival(3)],
           [_fx("dispatch", 201, 3)]),
        _b(11, "a", done_wait,
           _init("idle", 1, 4, 201, ("done", 0), ready), [_timer()],
           [_fx("notify", value=0)]),
        _b(11, "b", done_wait,
           _init("idle", 1, 4, 201, ("done", 6), ready), [_timer()],
           [_fx("notify", value=6)]),
        _b(12, "a", done_wait,
           _init("idle", 1, 4, 201, ("running", 0), ready), [_timer()],
           [_fx("wait")]),
        _b(12, "b", done_wait,
           _init("idle", 1, 4, 201, ("done", 0), ("suspended", 4)), [_timer()],
           [_fx("notify", value=0)]),
        _b(13, "a", "Dispatch the arrival to preferred ready worker 201 if I am idle and have room. Ignore the timer completely.",
           _init("idle", 1, 5, 201, ready, ready), [_arrival(8), _timer()],
           [_fx("dispatch", 201, 8)]),
        _b(13, "b", "Ignore arrivals. On a timer, suspend running workers. If nobody is running, do nothing at all.",
           _init("idle", 1, 5, 201, ready, ready), [_arrival(8), _timer()],
           []),
        _b(14, "a", pref_only,
           _init("idle", 1, 0, 201, ready, ("suspended", 0)), [_arrival(-5)],
           [_fx("dispatch", 201, -5)]),
        _b(14, "b", pref_only,
           _init("idle", 1, 0, 201, ("suspended", 0), ready), [_arrival(-5)],
           []),
        _b(15, "a", "I am busy, so every arrival must wait. When the timer fires, suspend whoever is running.",
           _init("busy", 1, 9, 202, ("running", 0), ready), [_arrival(2), _timer()],
           [_fx("wait"), _fx("suspend", 201)]),
        _b(15, "b", "Forget that I look busy. Dispatch an arrival if capacity remains, favorite first, otherwise the other ready worker. If capacity is full, wait. Ignore the timer.",
           _init("busy", 1, 9, 202, ("running", 0), ready), [_arrival(2), _timer()],
           [_fx("wait")]),
        _b(16, "a", "If I am idle and have room, dispatch the lowest ready handle and pass the arrival value, even zero. On a timer, cancel every failed worker.",
           _init("idle", 2, 1, 0, ("failed", 0), ready), [_arrival(0), _timer()],
           [_fx("dispatch", 202, 0), _fx("cancel", 201)]),
        _b(16, "b", "Notify each arrival value, including zero. Do not dispatch or cancel, even if a worker has failed. Ignore the timer.",
           _init("idle", 2, 1, 0, ("failed", 0), ready), [_arrival(0), _timer()],
           [_fx("notify", value=0)]),
    ]
