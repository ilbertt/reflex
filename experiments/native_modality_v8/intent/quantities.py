"""Normalize standalone cardinal words solely when followed by an explicit physical unit."""
import re

WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
PREFIX = set(WORDS + "twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million minus negative point".split())
UNITS = "ms milliseconds millisecond s sec secs seconds second mib".split()
PATTERN = re.compile(r"(?<![A-Za-z0-9_'.-])(" + "|".join(WORDS) +
                     r")(?=[ \t]+(?:" + "|".join(UNITS) + r")(?![A-Za-z0-9_'-]))", re.I | re.ASCII)


def normalize(prompt):
    def substitute(match):
        previous = re.search(r"([a-z]+)[ \t]+$", prompt[:match.start()], re.I | re.ASCII)
        if previous and previous[1].lower() in PREFIX:
            return match[0]
        return str(WORDS.index(match[0].lower()))
    return PATTERN.sub(substitute, prompt)
