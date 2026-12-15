"""Offline diagnostic only. Never compile, import or execute a model's source."""
import ast
import re
from ..native_modality_v16.study.score import Reject, integer, need, parse, series
from ..native_modality_v18.bench import TextMachine
from .execute import truth


class BreakLoop(Exception):
    pass


class SkipItem(Exception):
    pass


class Diagnostic(TextMachine):
    def call(self, n):
        if not (isinstance(n.func,ast.Name) and n.func.id=='sum'):
            return super().call(n)
        self.charge()
        need(len(n.args)==1 and not n.keywords,'sum')
        arg = n.args[0]
        parent = self.env
        try:
            if isinstance(arg,ast.GeneratorExp):
                need(len(arg.generators)<=3,'depth')
                self.env = parent.copy()
                items = self.comprehension(arg,0)
            else:
                items = series(self.expr(arg))
            total = 0
            for value in items:
                self.charge()
                total = integer(total+integer(value))
            return total
        finally:
            self.env = parent

    def block(self,body):
        for n in body:
            if isinstance(n,ast.Break):
                raise BreakLoop
            if isinstance(n,ast.Continue):
                raise SkipItem
            if isinstance(n,(ast.For,ast.While)):
                self.charge()
                need(not n.orelse,'loop else')
                it = iter(self.iterate(n.iter)) if isinstance(n,ast.For) else None
                while True:
                    self.charge()
                    if it is not None:
                        try:
                            item = next(it)
                        except StopIteration:
                            break
                        self.assign(n.target,item)
                    elif not self.expr(n.test):
                        break
                    try:
                        result = self.block(n.body)
                    except BreakLoop:
                        break
                    except SkipItem:
                        continue
                    if result is not None:
                        return result
            else:
                result = super().block([n])
                if result is not None:
                    return result


def body(source):
    need(type(source) is str and len(source)<=4096,'length')
    code, count = re.subn(r'^(\s*(?:```(?:python|py)?\s*\n\s*)?)def\s+solve\s*\(\s*xs\s*,\s*s\s*\)\s*:',
                          r'\1def f(xs, state):',source,count=1)
    need(count==1,'signature')
    return parse(code)


def run(code,xs,state):
    machine = Diagnostic(xs,state)
    machine.env['s'] = machine.env.pop('state')
    machine.fuel = 50000
    try:
        answer = machine.block(code)
        need(answer is not None,'return')
        return (0,*answer,machine.xs)
    except Reject as err:
        if str(err)=='overflow':
            return (6,0,state,list(xs))
        raise


def check(source,cases):
    passed = 0
    try:
        code = body(source)
        for case in cases:
            if run(code,*case[:2])!=truth(case):
                return passed,'wrong'
            passed += 1
        return passed,'correct'
    except Reject as err:
        return passed,'unsupported/'+str(err)
    except (BreakLoop,SkipItem,ArithmeticError,IndexError,ValueError,TypeError,RecursionError) as err:
        return passed,'runtime/'+type(err).__name__
