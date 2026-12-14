"""One supervised axis at a time. Never load workflow data."""
ATOMS = (
    (  # Per-record operator
        "plus|add together|pair sum|sum of both|add the columns|add both|combine both|"
        "both readings|combined amount|combined units|combined value|total the two|"
        "add x and y|increase by|first plus second|sum the pair|surcharge|base and fee|"
        "sum of the two|two amounts together|x + y|y + x",
        "minus|less|subtract|subtraction|take away|remove|net|net of|after costs|"
        "after fees|after returns|after deductions|profit|loss|profit margin|margin|"
        "change|gap|difference|differences|shortfall|surplus|deficit|remaining|"
        "left over|leftover|owed|overrun|underspend|balance|earned less spent|"
        "incoming minus outgoing|net movement|net flow|outflow|deviation|excess|"
        "refunds|discount|x - y|y - x",
        "times|multiply|multiplied|multiplication|product|products|unit price|"
        "unit cost|rate|each at|at each|line total|line cost|line value|"
        "quantity by price|price and quantity|units by cost|units at|cost of units|"
        "extended price|value of stock|weighted|weight by|area|charge per|"
        "hours at|pay rate|at the rate|price per|unit value|pairwise product|"
        "scale by|units of|quantity times price|x * y|y * x",
    ),
    (  # Accumulator operator
        "sum|total|total up|add|running total|running balance|aggregate|accumulate|"
        "increase the counter|increase the balance|increment|gain|credit|credit me|"
        "cumulative|grow|count up|add to zero|sum up|roll up|across all|tally|"
        "starting from zero|plus each|compute the total",
        "deduct|deduct each|subtract each|subtract every|subtract the result|"
        "subtract that|subtract it|subtract from zero|subtract from the balance|"
        "from the total|from the accumulator|from the running|from zero subtract|"
        "running deduction|deductions|negative|negative total|negative sum|"
        "negate|negated|decrease|decrement|reduce the balance|reduce the total|"
        "reduce the counter|count down|debit|debit me|deplete|drain|"
        "charge against|take off|take each|take away each|lower the balance|"
        "subtract this|remove each|take from zero|subtract from my balance|"
        "spent from|down from zero|less each|loss of|reduce by",
    ),
    (  # Argument ordering
        "forward|normal order|left to right|first minus second|first less second|"
        "second from first|second from the first|second from column one|x minus y|"
        "x - y|y from x|x less y|a less b|a minus b|a - b|b from a|"
        "one minus two|2 from 1|1 minus 2|first less the second|first minus the|"
        "left minus right|right from left|column one minus|column 1 minus|"
        "x then y|original order|a then b|column zero minus|y from the x",
        "reverse|reversed|backwards|swap|swapped|right to left|second minus first|"
        "second less first|first from second|first from the second|first from column two|"
        "y minus x|y - x|x from y|y less x|b less a|b minus a|b - a|a from b|"
        "two minus one|1 from 2|2 minus 1|second less the first|second minus the|"
        "right minus left|left from right|column two minus|column 2 minus|"
        "y then x|opposite order|b then a|x from the y",
    ),
    (  # Row eligibility
        "all|everything|any row|every record|unconditional|regardless|ignore flags|"
        "regardless of flag|entire table|no filter|without filtering|unfiltered|"
        "include both|both categories|every item|all entries|both kinds|all rows",
        "marked|selected|tagged|enabled|flagged|checked|active|eligible|approved|"
        "valid|included|qualifying|reimbursable|confirmed|nonzero|non zero|non-zero|"
        "true|set flag|is set|flag set|with a flag|has a tag|only marked|"
        "not zero|only ones|flag 1|key 1|category 1|is 1|equals 1|c 1|is one|"
        "has a mark|ignore zeros|skip zeros|exclude zero|skip unmarked|"
        "skip unflagged|except unmarked|except unflagged|omit unmarked|"
        "flag on|switched on|with flag|with the tag|not empty|yes rows",
        "unmarked|unselected|untagged|disabled|unflagged|unchecked|inactive|"
        "ineligible|rejected|invalid|excluded|unconfirmed|zero|false|clear flag|"
        "flag clear|is clear|unset|without a flag|not marked|not tagged|not flagged|"
        "only zeros|flag 0|key 0|category 0|is 0|equals 0|c 0|is zero|no mark|"
        "ignore nonzero|skip nonzero|exclude nonzero|skip marked|skip flagged|"
        "except marked|except flagged|omit marked|omit tagged|skip tagged|"
        "ignore marked|ignore flagged|exclude marked|exclude flagged|flag off|"
        "switched off|no flag|with no tag|not set|is blank|no rows",
    ),
    (  # Presentation
        "number|numeric|numeral|figure|just the number|digits|plain|plain text|"
        "scalar|counter|readout|as text|text only|value only|single value",
        "bar|bars|chart|bar chart|bar graph|histogram|gauge|meter|progress|"
        "horizontal|graph|visualize|plot|proportional|length",
        "history|trail|timeline|list|past|previous|last values|over time|"
        "running values|trend|trends|ledger|sequence|log|series|trace|"
        "sparkline|steps|line chart|recent|each step|show the path",
    ),
    (  # Event
        "manual|manually|on demand|by hand|when I ask|when clicked|click|button|"
        "on request|freeze|once|pause|paused|static|no automatic updates|"
        "do not refresh|do not update|no updates|stop updating|only on command",
        "automatic|automatically|auto|live|on change|on edit|on append|refresh|"
        "update|updates|recalculate|recompute|continuously|immediately|instantly|"
        "when added|whenever|every time|reactive|always|keep updated|on every change",
    ),
)

# Do not teach articles, conjunctions or isolated column names as evidence.
# These negative examples participate in fitting only.
NEUTRAL = ("a|an|the|of|by|to|on|in|from|is|it|when|my|as|please|"
           "each|every|both|only|and|or|for|these|this|row|rows|records|"
           "entry|per|item|items|amount|amounts|values|show|give me|"
           "list of|table|column|first|second|one|two|left|right|x|y|a|b|c|"
           "1|2|0|flag|key|category|with|without|that|me|i|do|at|"
           "running|value|data|input|result|out|new|all of the|using")

