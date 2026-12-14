"""Supervision for independent native attributes. No questions or complete programs."""
from pathlib import Path
import json
GROUPS=[
 ["sum|total|add|aggregate|addition|accumulate|combine|plus|running sum",
  "count|how many|number of|tally|frequency|quantity|cardinality|how often",
  "minimum|lowest|smallest|least|min|lower bound|floor|coldest",
  "maximum|highest|largest|most|max|upper bound|peak|hottest"],
 ["all|every|each|everything|any sign|unfiltered|entire|all values",
  "positive|above zero|strictly positive|greater than zero|positives|credits|inflows|gains",
  "negative|below zero|strictly negative|less than zero|negatives|losses|debits|deficits",
  "zero values|zeros|equal to zero|exactly zero|empty cells|zero readings",
  "even|divisible by two|multiples of two|even numbers|divisible by 2"],
 ["identity|unchanged|raw|ordinary|as is|no scaling|original measurements|plain",
  "square|squares|squared|second power|multiply by itself|quadratic|power of two|squaring",
  "negate|negated|opposite sign|reverse sign|negative of|flip signs|additive inverse"],
 ["stateless|once|fresh|independent|temporary|without saving|leave unchanged|keep state",
  "persistent|carry forward|remember|save balance|running balance|update state|retain|prior total|previous state|persist"],
 ["equal|fair|balanced|both|round robin|share evenly|evenly",
  "first|one|left|foreground|first job|first task|first application",
  "second|two|right|background|second job|second task|second application"]
]
EXAMPLES=[(a,b,s) for a,g in enumerate(GROUPS) for b,ss in enumerate(g) for s in ss.split('|')]
if __name__=="__main__":
    print(json.dumps([s for _,_,s in EXAMPLES]))
