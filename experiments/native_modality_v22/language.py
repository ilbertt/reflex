"""English rendering of typed arithmetic requirements for the v22 experiment."""

from hashlib import sha256


def phrase(spec, conversational=False) -> str:
    """Describe a well-formed specification without evaluating any expression."""
    style = sha256(spec["id"].encode("utf-8")).digest()

    def choose(slot, *variants):
        return variants[style[slot] % len(variants)]

    entry = choose(0, "reading", "measurement", "sample")
    total = choose(1, "total", "running total", "tally")
    names = {
        "scalar": choose(2, "the original state", "the incoming state", "the old state"),
        "length": choose(3, "the full list length", f"the number of {entry}s in the list"),
        "entry": f"the current {entry}",
        "position": choose(
            4,
            f"the {entry}'s original zero-based index",
            f"the {entry}'s index in the original list (starting at zero)",
        ),
        "total": f"the {total}",
    }
    arithmetic = {
        "+": choose(5, "{} plus {}", "the sum of {} and {}"),
        "-": choose(6, "{} minus {}", "{} diminished by {}"),
        "*": choose(7, "{} times {}", "the product of {} and {}", "{} multiplied by {}"),
    }
    comparisons = {
        "<": choose(8, "is less than", "is below", "is strictly smaller than"),
        ">": choose(9, "is greater than", "exceeds", "is strictly larger than"),
        "==": choose(10, "equals", "is equal to", "matches"),
        "!=": choose(11, "differs from", "is unequal to", "does not equal"),
    }

    def expression(node, nested=False):
        if isinstance(node, int):
            return str(node)
        if isinstance(node, str):
            return names[node]
        if node[0] == "abs":
            words = "the absolute value of " + expression(node[1], nested=True)
        else:
            op, left, right = node
            words = arithmetic[op].format(expression(left, True), expression(right, True))
        return f"({words})" if nested else words

    def comparison(test):
        op, left, right = test
        return f"{expression(left)} {comparisons[op]} {expression(right)}"

    sentences = []
    if conversational:
        sentences.append(choose(
            12,
            "I'm checking a figure for the handover this afternoon.",
            "My colleague is away and I'm finishing the weekly report.",
            "Could you help me double-check something for our dashboard?",
            "We're moving our reports out of a spreadsheet and I need a sanity check.",
            "I'm putting together an example for a workshop tomorrow.",
            "This is for a chart our team reviews on Fridays.",
        ))

    if spec["kind"] == "reduction":
        initial = expression(spec["initial"])
        sentences.append(choose(
            13, f"Start the {total} at {initial}.", f"The {total} begins at {initial}."
        ))
        sentences.append(choose(
            14, f"Read the {entry}s in order.", f"Go through the {entry}s from first to last."
        ))
        step = f"For each {entry}"
        if spec["predicate"] is not None:
            step = f"Whenever {comparison(spec['predicate'])}"
        term = expression(spec["term"], nested=True)
        update = {
            "+": f"add {term} to the {total}",
            "-": f"subtract {term} from the {total}",
            "*": f"multiply the {total} by {term}",
        }[spec["combine"]]
        sentences.append(f"{step}, {update}.")

    answer = expression(spec["result"])
    verb = choose(15, "return", "report", "give me" if conversational else "output")
    prefix = "Once the list is exhausted, " if spec["kind"] == "reduction" else ""
    if spec.get("condition") is not None:
        test = comparison(spec["condition"])
        fallback = expression(spec["alternative"])
        response = f"if {test}, {verb} {answer}. Otherwise, {verb} {fallback}."
    else:
        response = f"{verb} {answer}."
    response = prefix + response
    sentences.append(response[0].upper() + response[1:])

    if spec["save"]:
        sentences.append(choose(
            16, "Store the answer as the new state.", "Replace the state with the result."
        ))
    else:
        sentences.append(choose(
            16, "Keep the state unchanged.", "Leave the stored state alone."
        ))
    sentences.append(choose(
        17,
        "Check every arithmetic step for signed 32-bit overflow.",
        "Use checked signed 32-bit arithmetic throughout, including intermediate results.",
    ))
    return " ".join(sentences)
