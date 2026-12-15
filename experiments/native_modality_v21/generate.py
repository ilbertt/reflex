"""Lazy offline experience candidates. All randomness uses a stream-local seed."""
import random

from .generator_compiler import compile_source, Unsupported


FAMILIES = ('scalar', 'conditional', 'endpoints', 'fold', 'selective', 'prefix',
            'first', 'coupled', 'two_pass', 'triangular', 'cascade')
S = ('s', 'the original state')
N = ('len(xs)', 'the list length')
X = ('xs[i]', 'the reading')
I = ('i', 'its zero-based index')
A = ('a', 'the running value')
B = ('b', 'the secondary value')
ONE = ('1', 'one')
ZERO = ('0', 'zero')


def combine(left, op, right):
    x, a = left
    y, b = right
    word = {'+':'plus', '-':'minus', '*':'times'}[op]
    return f'({x} {op} {y})', f'({a} {word} {b})'


def square(arg):
    x, a = arg
    return f'({x} * {x})', f'the square of {a}'


def absolute(arg):
    x, a = arg
    return f'abs({x})', f'the magnitude of {a}'


def expand(rng, item, others, level):
    """Generate shallow arithmetic trees with explicit grouping in both views."""
    for _ in range(level):
        neighbor = rng.choice(others)
        if rng.randrange(6)==0:
            item = rng.choice((square,absolute))(item)
            continue
        op = rng.choice('++--*')
        if op=='-' and item==neighbor:
            op = '+'
        if rng.randrange(3):
            item = combine(item,op,neighbor)
        else:
            item = combine(neighbor,op,item)
    return item


def compare(rng, item, others):
    operand = rng.choice(others)
    symbol, word = rng.choice([('<','is below'),('>','exceeds'),('==','equals'),('!=','differs from')])
    return f'{item[0]} {symbol} {operand[0]}', f'{item[1]} {word} {operand[1]}'


def make(rng, family, simple):
    lines=['def solve(xs, s):']
    words=[]
    save=bool(rng.randrange(2))
    k=str(rng.randrange(2,9))
    literal=(k,k)
    seed=rng.choice((ZERO, ZERO, S, N, ONE, literal))
    depth=passes=0

    def line(code, indent=1):
        lines.append('    '*indent+code)

    def finish(value, indent=1):
        line(f"return {value}, {value if save else 's'}",indent)

    def action(op, term, indent=2):
        line('a '+op+'= '+term[0],indent)
        verb={'+':'Add', '-':'Subtract', '*':'Multiply the running value by'}[op]
        suffix={'+':' to the running value', '-':' from the running value', '*':''}[op]
        words.append(f'{verb} {term[1]}{suffix}.')

    def scan():
        line('for i in range(len(xs)):')

    def choose_term():
        first=rng.choice((X, X, ONE, I, square(X), combine(X,'-',S)))
        if simple:
            return first
        return expand(rng,first,(X,N,I,S,ONE,literal),rng.choice((1,1,2)))

    def start():
        line('a = '+seed[0])
        words.append(rng.choice(('Start at ', 'Initialize the running value to ',
                                 'Starting balance is '))+seed[1]+'.')

    def post(value, alternatives):
        if simple:
            return value
        if rng.randrange(4)==0:
            guard=compare(rng,value,alternatives)
            line(f'if {guard[0]}:')
            finish(value[0],2)
            words.append(f'If {guard[1]}, use {value[1]} as the final result. Otherwise,')
        return expand(rng,value,alternatives,rng.choice((1,1,2)))

    scan_word = rng.choice(('Process readings in order.', 'Go left to right.',
                            'Scan each entry from the beginning.'))
    if family=='scalar':
        value=expand(rng,rng.choice((N,S)),(N,S,literal,ONE),1 if simple else rng.randint(2,4))
    elif family=='conditional':
        test=compare(rng,rng.choice((N,S)),(literal,ZERO,ONE))
        yes=expand(rng,S,(N,literal,ONE),int(not simple))
        value=expand(rng,N,(S,literal,ONE),1 if simple else 2)
        line(f'if {test[0]}:')
        finish(yes[0],2)
        words.append(f'Use {yes[1]} if {test[1]}. Otherwise,')
    elif family=='endpoints':
        line('if len(xs) == 0:')
        finish(seed[0],2)
        words.append(f'For no readings, use {seed[1]}. Otherwise,')
        ends=(('xs[0]','the first reading'), ('xs[len(xs)-1]','the last reading'))
        value=expand(rng,rng.choice(ends),(*ends,N,S,literal),0 if simple else rng.randint(1,3))
    elif family=='first':
        depth=passes=1
        scan()
        test=compare(rng,X,(S,ZERO,ONE,I,literal))
        initial=rng.choice((X,I,combine(I,'+',ONE)))
        found=expand(rng,initial,(N,S,X,literal,I),0 if simple else rng.randint(1,3))
        words.append(f'Find the first reading such that {test[1]}. Use {found[1]} on a match. If none,')
        line(f'if {test[0]}:',2)
        finish(found[0],3)
        value=expand(rng,seed,(S,N,literal),int(not simple))
    elif family=='triangular':
        depth=2
        passes=1
        start()
        scan()
        line('for j in range(i):',2)
        words.append('For each reading in order, visit all strictly earlier entries in their original order.')
        term=combine(X,rng.choice('+-*'),('xs[j]','the earlier entry'))
        if not simple:
            term=combine(term,rng.choice('+-'),rng.choice((I,S,N,('j','the earlier zero-based index'))))
        action(rng.choice('+-'),term,3)
        value=post(A,(N,S,literal))
    elif family=='cascade':
        # The scalar helper is called only on the selected branch.
        test=compare(rng,S,(N,literal,ZERO))
        left=expand(rng,N,(S,literal,ONE),1)
        right=expand(rng,S,(N,literal,ONE),1)
        if rng.randrange(2):
            left=absolute(left)
            right=square(right)
        else:
            left=square(absolute(left))
            right=absolute(right)
        line(f'if {test[0]}:')
        finish(left[0],2)
        words.append(f'If {test[1]}, use {left[1]}. Otherwise,')
        value=right
    else:
        depth=passes=1
        start()
        if family=='coupled':
            second=rng.choice((ZERO,N,S,ONE))
            line('b = '+second[0])
            words.append(f'Set the secondary value to {second[1]}.')
        words.append(scan_word)
        scan()
        if family=='prefix':
            line('if xs[i] == 0:',2)
            line('break',3)
            words.append('End before the first zero.')
        indent=2
        if family=='selective' or (family!='fold' and not simple and rng.randrange(2)):
            test=compare(rng,X,(ZERO,S,I,literal,ONE))
            line('if '+test[0]+':',2)
            words.append('Only perform the following update(s) when '+test[1]+'.')
            indent=3
        op=rng.choice('++-') if seed==ZERO else rng.choice('++--*')
        term=choose_term()
        if family=='coupled':
            if not simple and rng.randrange(2):
                term=combine(term,rng.choice('+-'),B)
            action(op,term,indent)
            more=expand(rng,('a','the updated running value'),(S,X,I,literal),int(not simple))
            op2=rng.choice('+-')
            line(f'b {op2}= {more[0]}',indent)
            if op2=='+':
                words.append(f'Next add {more[1]} to the secondary value.')
            else:
                words.append(f'Next subtract {more[1]} from the secondary value.')
            value=combine(A,rng.choice('+-*'),B)
        elif family=='two_pass':
            passes=2
            action(op,term,indent)
            line('b = a')
            line('a = 0')
            words.append('Keep that final running value as the baseline. Reset the running value to zero.')
            words.append('Visit the entire list again from left to right.')
            scan()
            baseline=('b','the baseline')
            if rng.randrange(2):
                guard=compare(rng,X,(baseline,))
                line(f'if {guard[0]}:',2)
                words.append(f'Update only when {guard[1]}.')
                action(rng.choice('+-'),choose_term(),3)
            else:
                action(rng.choice('+-'),combine(choose_term(),rng.choice('+-*'),baseline))
            value=A
        else:
            action(op,term,indent)
            value=post(A,(S,N,literal,ONE))
    finish(value[0])
    words.append('Use '+value[1]+' as the result.')
    words.append(rng.choice(('Save and return the result.', 'Return it and store it in state.')) if save else
                 rng.choice(('Return the result without changing state.', 'Report it. Preserve state.')))
    return ' '.join(words), '\n'.join(lines)+'\n', depth, passes


def stream(seed=21):
    """Deterministic infinite stream of candidates. Deduplicate before counting."""
    rng=random.Random(seed)
    # Cycle through a shuffled, fixed mixture to limit accidental prefix bias.
    while True:
        batch=list(FAMILIES)+['fold','selective','coupled','two_pass','first']
        rng.shuffle(batch)
        for family in batch:
            request,source,depth,passes=make(rng,family,rng.randrange(5)==0)
            outline=family=='cascade' or bool(rng.randrange(2))
            try:
                actions=compile_source(source,outline)
            except Unsupported:
                # A family can produce overlong variants. No truncation or repair.
                continue
            yield dict(request=request,actions=actions,source=source,family=family,
                       depth=depth,passes=passes,provenance='generated-python-subset/v21'
                       + ('/outline' if outline else '/inline'))
