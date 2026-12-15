"""V22 independent steward. No training module may import this file."""
import ast
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

from reflex.graph import lower, inspect_graph
from ..native_modality_v19.bench import canonical
from ..native_modality_v19.record import engines
from ..native_modality_v20.corpus import topology
from ..native_modality_v20.text_judge import body, run
from ..native_modality_v21.generator_compiler import Compiler
from ..native_modality_v21.generator_layout import relabel
from ..native_modality_v21.seal import EXTRA, LIVE, digest, encoded, hidden

ROOT = Path(__file__).parent
PUBLIC = [([1,5,0,-2,2],3), ([], -2), ([3,4,4,-1],4), ([-2,0,-1],0),
          ([2,-4,2,0,6],2), ([7,1,0,8],-1)]
SCAN = 'for i in range(len(xs)):'
ORDER = 'Process readings in order. '
ZERO = 'Start at zero. ' + ORDER
STATE = 'Start at the original state. ' + ORDER
ADMIT = 'Only perform the following update(s) when '
PLUS = 'Add the reading to the running value.'
AS_RESULT = ' Use the running value as the result.'


class WitnessCompiler(Compiler):
    """Only the oracle subset permits a comparison as an arithmetic operand."""
    def expr(self, node):
        if isinstance(node, ast.Compare):
            x, invert = self.predicate(node)
            assert not invert
            return x
        return super().expr(node)


def ret(expression, save):
    return f"return {expression}, {expression if save else 's'}"


def source(lines):
    return 'def solve(xs, s):\n' + ''.join('    ' + line + '\n' for line in lines)


def controlled(text):
    # Meaning-neutral substitution with a common change in discourse structure.
    for left,right in (
        ('Process readings in order.', 'Go from first to last.'),
        ('Only perform the following update(s) when ', 'Make this change only if '),
        ('the running value','the accumulator'),
        ('the original state','the initial stored number'),
        ('the list length','the number of entries'),
        ('the reading','the observation'),
        ('Start at ', 'The starting value is '),
        ('the result', 'the answer'),
        ('exceeds', 'is greater than'),
        ('is below', 'is less than'),
        ('Otherwise,','In all other cases,'),
    ):
        text=text.replace(left,right)
    return 'For this sequence, use the following rules. ' + text


def item(family, lines, value, request, save=False, outline=False, graph=None):
    program = source([*lines,ret(value,save)])
    if graph is None:
        graph = WitnessCompiler(outline).compile(program)
    wording = request + (' Save and return the result.' if save else
                         ' Return the result without changing state.')
    return dict(source=program,actions=graph,family=family,canonical=wording)


def familiar():
    for save in (False,True):
        yield item('scalar',[],'(len(xs) + 3) * 2',
                   'Use ((the list length plus 3) times 2) as the result.',save)
    for op,word in [('+','plus'),('-','minus')]:
        yield item('scalar',[],f'(s - len(xs)) {op} 6',
                   f'Use ((the original state minus the list length) {word} 6) as the result.')
    for op,word in [('+','plus'),('-','minus')]:
        yield item('fold',['a = 0',SCAN,f'    a += xs[i] {op} 3'],'a',
                   ZERO+f'Add (the reading {word} 3) to the running value.'+AS_RESULT)
    for op,verb in [('+','Add (the reading times 2) to'),('-','Subtract (the reading times 2) from')]:
        yield item('fold',['a = s',SCAN,f'    a {op}= xs[i] * 2'],'a',
                   STATE+verb+' the running value.'+AS_RESULT,True)
    for op,word in [('>','exceeds'),('<','is below')]:
        yield item('selective',['a = 0',SCAN,f'    if xs[i] {op} s:','        a += 1'],'a + 3',
                   ZERO+ADMIT+f'the reading {word} the original state. Add one to the running value. '
                   'Use (the running value plus 3) as the result.')
    for save in (True,False):
        yield item('selective',['a = 0',SCAN,'    if xs[i] > 4:','        a += xs[i]'],'a',
                   ZERO+ADMIT+'the reading exceeds 4. '+PLUS+AS_RESULT,save)
    for save in (False,True):
        yield item('conditional',['if s < 0:','    '+ret('len(xs) + 7',save)],'len(xs) - 7',
                   'Use (the list length plus 7) if the original state is below zero. Otherwise, '
                   'use (the list length minus 7) as the result.',save)
    for op,word in [('+','plus'),('-','minus')]:
        yield item('conditional',['if len(xs) < 3:','    return 5, s'],f's {op} 1',
                   'Use 5 if the list length is below 3. Otherwise, '
                   f'use (the original state {word} one) as the result.')


def combinations():
    for save in (False,True):
        yield item('scalar',[],'(len(xs) + 4) * (len(xs) + 4) - s',
                   'Use (the square of (the list length plus 4) minus the original state) as the result.',
                   save,True)
    for op,word in [('-','minus'),('+','plus')]:
        yield item('scalar',[],f'(s {op} 2) * (s {op} 2) + len(xs)',
                   f'Use (the square of (the original state {word} 2) plus the list length) as the result.',
                   outline=True)
    for save in (False,True):
        yield item('fold',['a = 0',SCAN,'    a += (xs[i] - 3) * (xs[i] - 3)'],'a',
                   ZERO+'Add the square of (the reading minus 3) to the running value.'+AS_RESULT,
                   save,True)
    for op,verb,prep in [('+','Add','to'),('-','Subtract','from')]:
        yield item('fold',['a = s',SCAN,f'    a {op}= (i + 1) * (i + 1)'],'a',
                   STATE+f'{verb} the square of (its zero-based index plus one) {prep} the running value.'
                   +AS_RESULT,outline=True)
    for op,word in [('-','minus'),('+','plus')]:
        yield item('prefix',['a = 0',SCAN,'    if xs[i] < 0:','        break',
                            f'    a += xs[i] {op} i'],'a',
                   ZERO+'End before the first negative. '
                   f'Add (the reading {word} its zero-based index) to the running value.'+AS_RESULT)
    for save in (True,False):
        yield item('prefix',['a = s',SCAN,'    if xs[i] == 0:','        break','    a += xs[i] * 3'],'a',
                   STATE+'End before the first zero. Add (the reading times 3) to the running value.'
                   +AS_RESULT,save)
    for save in (False,True):
        yield item('two_pass',['a = 0',SCAN,'    a += xs[i]',SCAN,'    a -= xs[i] - s'],'a',
                   ZERO+PLUS+' Visit the entire list again from left to right. '
                   'Subtract (the reading minus the original state) from the running value.'+AS_RESULT,save)
    for op,word in [('-','minus'),('+','plus')]:
        yield item('two_pass',['a = 0',SCAN,'    a += xs[i]','b = a','a = 0',SCAN,
                              f'    a += xs[i] {op} b'],'a',
                   ZERO+PLUS+' Keep that final running value as the baseline. Reset the running value to zero. '
                   f'Visit the entire list again from left to right. Add (the reading {word} the baseline) '
                   'to the running value.'+AS_RESULT)


def branch_pair(negative, save):
    """One conditional choosing between two traversals, shared compiled body ABI."""
    guard='s < 0' if negative else 's == 0'
    pos='a += xs[i]' if negative else 'a += xs[i] + 1'
    neg='a *= xs[i]' if negative else 'a += xs[i] - 1'
    start='1' if negative else '0'
    left=['a = 0',SCAN,'    '+pos]
    right=['a = '+start,SCAN,'    '+neg]
    full=['if '+guard+':',*['    '+line for line in left],'    '+ret('a',save),*right]
    # Entry passes the immutable sequence to whichever loop the state selected.
    rows=[(22,0,1),(23,0),(24,0,1),(3,1),(5,2,0),(9 if negative else 10,3,1,2),
          (25,0,0),(25,1,0),(15,3,1,2)]
    for index,lines in enumerate((right,left),1):
        rows.extend([(23,index),(24,0,1),(12,1,index,0),(13,1)])
    graph=[[*r,*([0]*(6-len(r)))] for r in rows]
    for index,lines in enumerate((right,left),1):
        sub=WitnessCompiler(False).compile(source([*lines,ret('a',save)]))
        sub[0][1]=index
        graph.extend(sub)
    if negative:
        words=('If the original state is below zero, use the ordered sum starting at zero. '
               'Otherwise, use the ordered product starting at one as the result.')
    else:
        words=('If the original state equals zero, use the ordered sum of (the reading plus one). '
               'Otherwise, use the ordered sum of (the reading minus one) as the result. Sums start at zero.')
    return item('dispatch',full,'a',words,save,graph=graph)


def unfamiliar():
    for op,word in [('-','minus'),('+','plus')]:
        yield item('two_guards',['if len(xs) == 0:','    return s, s',
                            'if len(xs) == 1:','    return xs[0], s'],f'xs[0] {op} xs[1]',
                   'For no readings, use the original state. For one, use the first reading. '
                   f'Otherwise, use (the first reading {word} the second reading) as the result.')
    for save in (True,False):
        yield item('two_guards',['if len(xs) == 0:','    '+ret('0',save),
                            'if len(xs) == 1:','    '+ret('xs[0]',save)],'xs[0] * xs[1]',
                   'For no readings, use zero. For one, use the first reading. '
                   'Otherwise, use (the first reading times the second reading) as the result.',save)
    for save in (False,True):
        yield item('two_stops',['a = 0',SCAN,'    if xs[i] == 2:','        break',
                           '    if xs[i] == 7:','        break','    a += xs[i]'],'a',
                   ZERO+'End before the first reading equal to 2 or 7. '+PLUS+AS_RESULT,save)
    for save in (False,True):
        yield item('two_stops',['a = 0',SCAN,'    if xs[i] == 3:','        break',
                           '    if xs[i] == s:','        break','    a += 1'],'a',
                   ZERO+'End before the first reading equal to 3 or the original state. '
                   'Add one to the running value.'+AS_RESULT,save)
    for negative in (True,False):
        for save in (False,True):
            yield branch_pair(negative,save)
    for save in (False,True):
        yield item('two_searches',[SCAN,'    if xs[i] > 3:','        '+ret('xs[i]',save),
                                SCAN,'    if xs[i] < 0:','        '+ret('xs[i]',save)],'7',
                   'Find the first reading that exceeds 3. Use the reading on a match. If none, '
                   'use the first negative reading. If none, use 7 as the result.',save)
    for save in (False,True):
        yield item('two_searches',[SCAN,'    if xs[i] == s:','        '+ret('i',save),
                                SCAN,'    if xs[i] == 0:','        '+ret('i',save)],'len(xs)',
                   'Find the first reading equal to the original state. If none, find the first zero. '
                   'Use its zero-based index on a match. If neither exists, use the list length as the result.',save)


def families():
    for lag,family,phrase in [(1,'adjacent','the previous reading'),(2,'lag','the reading two positions earlier')]:
        for op,word,save in [('==','equals',False),('==','equals',True),
                             ('>','exceeds',False),('<','is below',False)]:
            yield item(family,['a = 0',SCAN,f'    if i > {lag-1}:',
                               f'        a += (xs[i] {op} xs[i - {lag}])'],'a',
                       ZERO+f'Ignore the first {lag} entries as comparison targets. '
                       f'Add one to the running value each time the reading {word} {phrase}.'+AS_RESULT,save)
    for save in (False,True):
        yield item('reflection',['a = 0',SCAN,
                           '    if xs[i] == xs[len(xs) - 1 - i]:','        a += 1'],'a',
                   ZERO+'Whenever the reading equals the reading at the same position counting from '
                   'the other end, add one to the running value.'+AS_RESULT,save)
    for save in (False,True):
        yield item('reflection',['a = 0',SCAN,'    a += xs[i] * xs[len(xs) - 1 - i]'],'a',
                   ZERO+'Add (the reading times the reading at the same position counting from the other end) '
                   'to the running value.'+AS_RESULT,save)
    for test,neg,word in [('> 2','< 3','exceeds 2'),('== s','!= s','equals the original state')]:
        for save in (False,True):
            yield item('suffix',['a = 0',SCAN,f'    if xs[i] {test}:','        a += 1',
                                 f'    if xs[i] {neg}:','        a = 0'],'a',
                       ZERO+f'If the reading {word}, add one to the running value. Otherwise, '
                       'reset the running value to zero.'+AS_RESULT,save)


def guest():
    yield item('scalar',[],'len(xs) * 2 + 1','Use ((the list length times 2) plus one) as the result.')
    yield item('scalar',[],'len(xs) + 4','Use (the list length plus 4) as the result.',True)
    yield item('fold',['a = 0',SCAN,'    a += xs[i] + 2'],'a',
               ZERO+'Add (the reading plus 2) to the running value.'+AS_RESULT)
    yield item('selective',['a = 0',SCAN,'    if xs[i] > 2:','        a += xs[i]'],'a',
               ZERO+ADMIT+'the reading exceeds 2. '+PLUS+AS_RESULT)
    yield item('selective',['a = 0',SCAN,'    if xs[i] == 4:','        a += 1'],'a',
               ZERO+ADMIT+'the reading equals 4. Add one to the running value.'+AS_RESULT,True)
    yield item('scalar',[],'s + len(xs) + 1',
               'Use ((the original state plus the list length) plus one) as the result.',True)
    yield item('endpoints',['if len(xs) < 2:','    return 3, s'],'xs[1]',
               'Use 3 if the list length is below 2. Otherwise, use the second reading as the result.')
    yield item('adjacent',['a = 0','b = s',SCAN,'    if xs[i] > b:','        a += 1','    b = xs[i]'],'a',
               ZERO+'Set the secondary value to the original state. Whenever the reading exceeds '
               'the secondary value, add one to the running value. Always set the secondary value '
               'to the reading afterwards.'+AS_RESULT)


def development():
    """Pilot-only wording. These prompts do not carry a blind-author claim."""
    for k in [2,5,7,8]:
        yield item('scalar',[],f's + len(xs) * {k}',
                   f'Use (the original state plus (the list length times {k})) as the result.'), \
              f'Credit {k} per reading on top of the balance. Report that sum but preserve the balance.'
        yield item('fold',['a = s',SCAN,f'    a += xs[i] - {k}'],'a',
                   STATE+f'Add (the reading minus {k}) to the running value.'+AS_RESULT,True), \
              f'Apply the entries in order less a charge of {k} each to the saved balance. Report and save it.'
        yield item('first',[SCAN,f'    if xs[i] == {k}:','        return i, s'],'len(xs) + 1',
                   f'Find the first reading equal to {k}. Use its zero-based index on a match. '
                   'If none, use (the list length plus one) as the result.'), \
              f'At what zero-based position does {k} appear first? Use one more than the list size if absent. Keep state.'
        yield item('selective',['a = 0',SCAN,f'    if xs[i] < {k}:','        a += i * i'],'a',
                   ZERO+ADMIT+f'the reading is below {k}. Add the square of its zero-based index '
                   'to the running value.'+AS_RESULT,True,True), \
              f'Add up the squared zero-based positions of entries under {k}. Return this total and remember it.'


def record(task, spec, alternate, cohort, counterpart=None):
    question = task['canonical']
    words=[question,controlled(question),*alternate]
    assert len(words)==len(set(words))==4
    assert all(type(w) is str and w.strip()==w and w for w in words)
    live=cohort=='guest'
    public,probes=(LIVE,EXTRA) if live else (PUBLIC,[])
    ref=body(task['source'])

    def labels(cases):
        data=[]
        for xs,s in cases:
            rc,y,t,after=run(ref,xs,s)
            assert after==xs and rc in (0,6) and (not rc or (y==0 and t==s))
            data.append([xs,s,None if rc else y,t])
        return data

    private=hidden('v22/'+spec['id'],public+probes)
    row=dict(id=spec['id'],words=words,cohort=cohort,counterpart=counterpart,
             family=task['family'],behavior=spec['behavior'],actions=task['actions'],
             source=task['source'],public=labels(public),hidden=labels(private))
    assert all(y is not None for _,_,y,_ in row['public'])
    assert len(set(digest(c) for c in public+private+probes))==len(public)+96+len(probes)
    if live:
        assert words[2].isascii() and len(words[2])<=150
        row.update(request=words[2],probes=labels(probes))
    return row


def panels():
    specs=json.loads((ROOT/'specs.json').read_bytes())
    alternate=json.loads((ROOT/'wording.json').read_bytes())
    assert len(specs)==len(alternate)==72 and set(alternate)=={t['id'] for t in specs}
    final=[]
    live=[]
    dev=[]
    for group,make in enumerate((familiar,combinations,unfamiliar,families,guest)):
        cohort=('A','B','C','D','guest')[group]
        tasks=list(make())
        assert len(tasks)==(16 if group<4 else 8)
        for j,t in enumerate(tasks):
            index=group*16+j
            spec=specs[index]
            other=specs[index^1]['id'] if group<4 else None
            row=record(t,spec,alternate[spec['id']],cohort,other)
            (final if group<4 else live).append(row)
    for j,(t,q) in enumerate(development()):
        spec=dict(id=f'dev{j:02}',behavior=q)
        dev.append(record(t,spec,[q,'I have another batch of readings. '+q],'dev'))
    assert len(dev)==16
    all_rows=final+live+dev
    assert len({digest(t['actions']) for t in all_rows})==len(all_rows)
    assert len({w for t in all_rows for w in t['words']})==4*len(all_rows)
    shapes=[{topology(t['actions']) for t in final if t['cohort']==c} for c in 'ABCD']
    assert len(shapes[0]|shapes[1])==8
    assert len(shapes[2])==4 and shapes[2].isdisjoint(shapes[0]|shapes[1])
    return sorted(final,key=lambda t:t['id']),live,dev


def witness(t,vm,traced):
    graph=t['actions']
    alternate=relabel(graph)
    for fn in (canonical,topology):
        assert fn(graph)==fn(alternate)
    info=inspect_graph(graph)
    assert 0<len(graph)<=96 and not info['errors']
    assert len(info['reachable'])==len(info['blocks'])
    variants=[lower(g) for g in (graph,alternate)]
    peaks=[0,0]
    cases=t['public']+t.get('probes',[])+t['hidden']
    for xs,s,y,state in cases:
        expected=(6 if y is None else 0,y or 0,state,xs)
        for j,program in enumerate(variants):
            result=vm(program,xs,s)
            if result[:4]!=expected or result!=traced(program,xs,s):
                raise ValueError((t['id'],j,xs,s,expected,result))
            peaks[j]=max(peaks[j],result[4])
    if t['cohort']=='guest':
        assert max(peaks)<=4096
    return dict(id=t['id'],program=variants[0],relabeled=alternate,peak=peaks,
                dependency=digest(canonical(graph)),flow=digest(topology(graph)),
                cases=len(cases),overflows=sum(y is None for _,_,y,_ in cases))


def seal(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    final,live,dev=panels()
    rows=final+live+dev
    with tempfile.TemporaryDirectory() as work:
        vm,traced,_=engines(Path(work))
        proofs=[witness(t,vm,traced) for t in rows]
        # Identical diagnostic inputs across computations, distinct from a
        # full-domain equivalence proof. No matching trajectory is accepted.
        inputs=PUBLIC+hidden('r22-shared-signatures',PUBLIC)
        signatures=[digest([vm(p['program'],x,s)[:4] for x,s in inputs]) for p in proofs]
        assert len(set(signatures))==len(rows)
    public=[{k:r[k] for k in ('id','words','public')} for r in final]
    files=dict(public=public,private=final,dev=dev,guest=live,witnesses=proofs)
    manifest=dict(total=len(rows),layouts=2,cases=sum(p['cases'] for p in proofs),
            overflows=sum(p['overflows'] for p in proofs),counts=Counter(t['cohort'] for t in rows),
            max_fuel=max(max(p['peak']) for p in proofs),counterfactual_pairs=32,sha256={},
            author_inputs={f:digest(json.loads((ROOT/f).read_bytes())) for f in ('specs.json','wording.json')})
    for name,data in files.items():
        path=folder/(name+'.json')
        with path.open('xb') as f:
            f.write(encoded(data))
        manifest['sha256'][path.name]=digest(data)
    with (folder/'manifest.json').open('xb') as f:
        f.write(encoded(manifest))
    print(encoded(manifest).decode())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    seal(sys.argv[1])
