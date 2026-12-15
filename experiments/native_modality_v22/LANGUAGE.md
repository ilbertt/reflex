# English requirements for the training experiment

An independent author received the typed schema and the repository instructions.
The author had no access to existing examples, prompts, implementations or test
panels during drafting. These descriptions are synthetic, template-based English.
Shared mathematical structure and vocabulary are expected even across different
identifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone cannot eidentifiers. This procedure alone d reduction, indices still refer to the original list. The
accumulator begins at the supplied initial value and updates in list order. The
final choice applies after the whole list, even if nothing matched. The state
instruction applies to either outcome.

## Synthetic examples

Run these examples on Boat from the repository root with
`python -m doctest experiments/native_modality_v22/LANGUAGE.md`.

```pycon
>>> from experiments.native_modality_v22.language import phrase
>>> single = dict(id="example-a", kind="scalar", save=False, result=["-", 7, ["-", 4, 2]])
>>> text = phrase(single)
>>> text == phrase(dict(reversed(list(single.items()))))
True
>>> "7 " in text and "(4 " in text and " 2)" in text and "signed 32-bit" in text
True
>>> choice = dict(single, kind="piecewise", condition=["!=", "scalar", 0], alternative=-3)
>>> "Otherwise," in phrase(choice) and " -3." in phrase(choice)
True
>>> series = dict(id="example-b", kind="reduction", save=True, initial="scalar",
...               predicate=["<", "position", "length"], combine="-", term=["abs", "entry"],
...               condition=[">", "total", 0], result="total", alternative=0)
>>> request = phrase(series, conversational=True)
>>> request.index("index") < request.index("subtract (the absolute value") < request.index("Otherwise,")
True
>>> request != phrase(series) and request == phrase(series, conversational=True)
True
>>> "For each " in phrase(dict(series, predicate=None, combine="*"))
True

```
