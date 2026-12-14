"""Offline numeric witnesses, independent semantic functions and requests."""

def rows(*instructions):
    return [list(row)+(4-len(row))*[0] for row in instructions]


def scan(body, opening=(), finish=((13,4),), suffix=()):
    # xs=r0, length=r1, step=r2, index=r3, accumulator=r4, current=r6, zero=r8.
    head=len(opening)+2
    tail=head+3+len(body)
    return rows((2,1,0),(5,2,1),*opening,(9,5,3,1),(15,5,tail+2),(18,6,0,3),
                *body,(6,3,3,2),(14,head),*finish,*suffix)


def source(expr, remember=False):
    if expr.startswith("def "): return expr
    if remember:
        return f'def f(xs, state):\n    value = {expr}\n    return value, value'
    return f'def f(xs, state):\n    return {expr}, state'


def directed():
    tasks={}
    def add(name,p,txt,fn,store=False):
        tasks[name]=(p,source(txt,store),fn,store)

    add('area',rows((2,1,0),(8,4,1,1),(13,4)),'len(xs) ** 2',lambda x,s:len(x)*len(x))
    add('stamp',rows((2,1,0),(3,4),(6,4,4,1),(4,4),(13,4)),
        'state + len(xs)',lambda x,s:s+len(x),True)
    for name,op,symbol in [('endpoint',7,'-'),('edges',6,'+')]:
        add(name,rows((2,1,0),(15,1,7),(5,2,1),(7,3,1,2),(18,6,0,3),(18,7,0,8),
                      (op,4,6,7),(13,4)),f'xs[-1] {symbol} xs[0] if xs else 0',
            (lambda x,s:x[-1]-x[0] if x else 0) if op==7 else (lambda x,s:x[-1]+x[0] if x else 0))

    add('range',rows((2,1,0),(15,1,17),(5,2,1),(18,4,0,3),(11,7,4),
                     (9,5,3,1),(15,5,16),(18,6,0,3),(9,5,6,4),(15,5,11),(11,4,6),
                     (9,5,7,6),(15,5,14),(11,7,6),(6,3,3,2),(14,5),(7,4,7,4),(13,4)),
        'max(xs) - min(xs) if xs else 0',lambda x,s:sorted(x)[-1]-sorted(x)[0] if x else 0)

    add('sentinel',scan([(15,6,9)],finish=[(5,3,-1),(13,3)]),
        'def f(xs, state):\n    for i, x in enumerate(xs):\n        if x == 0:\n            return i, state\n    return -1, state',
        lambda x,s:x.index(0) if 0 in x else -1)
    add('prefix',scan([(15,6,9),(6,4,4,6)]),
        'def f(xs, state):\n    n = 0\n    for x in xs:\n        if x == 0:\n            return n, state\n        n += x\n    return n, state',
        lambda x,s:sum(x[:x.index(0)] if 0 in x else x))
    add('gated_energy',scan([(9,7,8,6),(15,7,9),(12,7,12,6),(6,4,4,7)],
                           suffix=[(8,1,0,0),(13,1)]),
        'sum(v * v for v in xs if v > 0)',lambda x,s:sum(max(0,i)**2 for i in x))
    add('climb',scan([(7,7,3,2),(18,7,0,7),(9,7,7,6),(6,4,4,7)],opening=[(11,3,2)]),
        'sum(xs[i] > xs[i-1] for i in range(1,len(xs)))',
        lambda x,s:sum(a<b for a,b in zip(x,x[1:])))
    add('line_prefix',scan([(19,9,3,6),(18,7,9,3),(10,5,7,10),(15,5,12),(14,14)],
                         opening=[(16,9,1,2),(5,10,10)],finish=[(17,9),(13,3)]),
        'def f(xs, state):\n    for i, x in enumerate(xs):\n        if x == 10:\n            return i, state\n    return len(xs), state',
        lambda x,s:len(bytes(x).split(b'\n')[0]))
    add('persistent_floor',scan([(9,5,6,4),(15,5,9),(11,4,6)],opening=[(3,4)],finish=[(4,4),(13,4)]),
        'min(state,min(xs)) if xs else state',lambda x,s:min([s,*x]),True)
    add('diameter',rows((2,1,0),(6,4,1,1),(13,4)),'2 * len(xs)',lambda x,s:len(x)+len(x))
    add('triples',scan([(8,7,6,6),(8,7,7,6),(6,4,4,7)]),
        'sum(x*x*x for x in xs)',lambda x,s:sum(i**3 for i in x))
    return tasks


def train():
    tasks={}
    def add(name,p,expr,fn,words,store=False):
        tasks[name]=(p,source(expr,store),fn,store,words.split('|'))
    add('size',rows((2,1,0),(13,1)),'len(xs)',lambda x,s:len(x),
        'Count the entries.|How many items are there?|Return the size of the list.|Report the number of records.')
    add('saved',rows((3,4),(13,4)),'state',lambda x,s:s,
        'Return the saved state.|Report my existing balance.|Read the current state without changing it.|What number is in memory?')
    add('clear',rows((4,4),(13,4)),'0',lambda x,s:0,
        'Clear state and return zero.|Reset the saved value to zero and report it.|Zero the stored counter and show the result.|Forget the old balance and keep zero as the result.',True)
    add('set_length',rows((2,1,0),(4,1),(13,1)),'len(xs)',lambda x,s:len(x),
        'Save and return the list length.|Replace state with the batch size and report it.|Remember how many entries there are and tell me.|Count every item and store that count as state.',True)
    add('saved_square',rows((3,4),(8,4,4,4),(13,4)),'state * state',lambda x,s:s**2,
        'Return the square of state.|Multiply the saved value by itself.|How much is my counter squared?|Give the second power of the retained number.')
    add('remaining',rows((2,1,0),(3,4),(7,4,4,1),(13,4)),'state - len(xs)',lambda x,s:s-len(x),
        'Subtract list length from state.|What remains of the stored value after deducting item count?|Report state less the size of this batch.|Each record costs one. How much of the saved budget would remain?')
    add('increment',rows((3,4),(5,2,1),(6,4,4,2),(4,4),(13,4)),'state + 1',lambda x,s:s+1,
        'Add one to state, save it and return it.|Increment my counter once and tell me the new value.|Advance the saved number by one and keep it.|Remember and report the next number after state.',True)
    add('decrement',rows((3,4),(5,2,1),(7,4,4,2),(4,4),(13,4)),'state - 1',lambda x,s:s-1,
        'Subtract one from state and store and report the result.|Decrement my counter once and tell me the new value.|Move the saved value down by one and keep it.|Remember and report the number before state.',True)
    add('first',rows((2,1,0),(15,1,3),(18,4,0,3),(13,4)),'xs[0] if xs else 0',lambda x,s:next(iter(x),0),
        'Read the first value, zero if empty.|What is the initial reading or zero if none?|Give the opening number, using zero if missing.|Show item zero or zero for no records.')
    add('last',rows((2,1,0),(15,1,5),(5,2,1),(7,3,1,2),(18,4,0,3),(13,4)),
        'xs[-1] if xs else 0',lambda x,s:next(reversed(x),0),
        'Read the last item or zero if missing.|Return the closing reading, or zero with no data.|Show the final value or zero for no items.|What is the most recent sample, default zero?')
    add('total',scan([(6,4,4,6)]),'sum(xs)',lambda x,s:sum(x),
        'Return the sum of all items.|Total the signed readings.|Add every entry to a fresh total.|What is the sum of the numbers?')
    add('debit',scan([(7,4,4,6)],opening=[(3,4)],finish=[(4,4),(13,4)]),
        'state - sum(xs)',lambda x,s:s-sum(x),
        'Subtract all charges from state, save and return the result.|Deduct these values from my running balance and keep the new balance.|Reduce state by the whole sum and remember and return it.|Apply every debit against saved funds and show the updated balance.',True)
    add('sum_negative',scan([(9,7,6,8),(15,7,8),(6,4,4,6)]),'sum(x for x in xs if x < 0)',
        lambda x,s:sum(min(0,i) for i in x),
        'Sum the negative items.|Add up the readings below zero.|Total my losses with signs intact.|How much do negative entries add up to?')
    add('count_positive',scan([(9,7,8,6),(6,4,4,7)]),'sum(x > 0 for x in xs)',lambda x,s:len([v for v in x if v>0]),
        'Count positive values.|How many items are above zero?|Tally the readings greater than zero.|Give the number of strictly positive samples.')
    add('count_even',scan([(21,7,6,9),(10,7,7,8),(6,4,4,7)],opening=[(5,9,2)]),
        'sum(x % 2 == 0 for x in xs)',lambda x,s:sum(not (v&1) for v in x),
        'Count even values.|How many numbers have no remainder when divided by two?|Give the number of even items.|Tally the multiples of two.')
    add('count_odd',scan([(21,7,6,9),(15,7,9),(6,4,4,2)],opening=[(5,9,2)]),
        'sum(x % 2 != 0 for x in xs)',lambda x,s:sum(v&1 for v in x),
        'Count odd values.|How many are not divisible by two?|Give the number of odd items.|Tally numbers with an odd remainder modulo two.')
    add('high',rows((2,1,0),(5,2,1),(15,1,12),(18,4,0,3),(9,5,3,1),(15,5,12),(18,6,0,3),
                    (9,7,4,6),(15,7,10),(11,4,6),(6,3,3,2),(14,4,0,0),(13,4)),
        'max(xs,default=0)',lambda x,s:sorted(x)[-1] if x else 0,
        'Maximum of these values, zero if empty.|What is the highest value? Use zero if none.|Return the biggest item or zero if empty.|Give the peak reading or zero with no data.')
    add('absolute',scan([(9,5,6,8),(15,5,8),(7,6,8,6),(6,4,4,6)]),
        'sum(abs(x) for x in xs)',lambda x,s:sum(-v if v<0 else v for v in x),
        'Sum absolute values.|Total the magnitudes of all entries.|Remove signs and add all numbers.|Sum distances from zero.')
    add('weighted',scan([(6,7,3,2),(8,7,7,6),(6,4,4,7)]),
        'sum((i+1)*v for i,v in enumerate(xs))',lambda x,s:sum(i*v for i,v in enumerate(x,1)),
        'Sum the values weighted by their one-based index.|Multiply each entry by its position starting at one, then add.|Add the first once, the second twice, and so on.|Use weights 1, 2, 3 and so on to total this list.')
    add('count_match',scan([(10,7,6,9),(6,4,4,7)],opening=[(3,9)]),
        'xs.count(state)',lambda x,s:sum(v==s for v in x),
        'Count occurrences of state in the list.|How many readings equal the saved value?|Tally the exact matches to state.|Give the frequency of my stored number.')
    add('squared_state',scan([(12,7,12,6),(6,4,4,7)],opening=[(3,4)],finish=[(4,4),(13,4)],
                             suffix=[(8,1,0,0),(13,1)]),
        'state + sum(v*v for v in xs)',lambda x,s:s+sum(i**2 for i in x),
        'Add the sum of squares to state and save and report it.|Accumulate squared readings into saved energy and return it.|Keep the running energy by adding each value squared and report it.|Increase state by each square and remember the resulting number.',True)
    add('distance',scan([(7,7,6,9),(8,7,7,7),(6,4,4,7)],opening=[(3,9)]),
        'sum((x-state)**2 for x in xs)',lambda x,s:sum((s-v)*(s-v) for v in x),
        'Sum squared deviations from state.|How much total squared error is there relative to the stored reference?|Square each gap to state then total the results.|Measure squared distance from each reading to the saved number and add.')
    add('greater',scan([(9,7,9,6),(6,4,4,7)],opening=[(3,9)]),
        'sum(x > state for x in xs)',lambda x,s:sum(1 for v in x if v>s),
        'Count items above state.|How many exceeded the stored limit?|Tally values greater than the saved threshold.|How often was the current reference exceeded?')
    add('spaces',scan([(19,8,3,6),(18,6,8,3),(10,7,6,9),(6,4,4,7)],
                        opening=[(16,8,1,2),(5,9,32)],finish=[(17,8),(13,4)]),
        'xs.count(32)',lambda x,s:bytes(x).count(b' '),
        'Count ASCII space bytes.|How many byte values are 32?|Give the frequency of spaces in this byte buffer.|Count bytes with code 32.')
    return tasks
