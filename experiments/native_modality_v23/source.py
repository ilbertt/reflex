"""Offline v23 comparison results have numerical 0/1 return values."""
import ast
import re
from unittest.mock import patch
from ..native_modality_v20 import text_judge as old


class NumericReturn(old.Diagnostic):
    def expr(self,n):
        value=super().expr(n)
        if isinstance(n,ast.Tuple) and len(value)==2 and type(value[0]) is bool:
            return int(value[0]),value[1]
        return value


def run(*args):
    with patch.object(old,'Diagnostic',NumericReturn):
        return old.run(*args)


def unframe(text):
    match=re.fullmatch(r'\s*```(?:python|py)?\s*\n(.*?)\n?\s*```\s*',text,re.I|re.S)
    return (match.group(1) if match else text).strip()


def positional(text):
    """Alpha-rename only formal parameters. Reject capture or shadowing."""
    if not isinstance(text,str) or len(text)>4096:
        return text
    try:
        tree=ast.parse(unframe(text))
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
            return text
        f=tree.body[0]
        args=f.args
        if f.name!='solve' or f.decorator_list or f.returns or len(args.args)!=2 or (
                args.kwonlyargs or args.posonlyargs or args.defaults or args.vararg or args.kwarg
                or any(a.annotation for a in args.args)):
            return text
        names=[a.arg for a in args.args]
        if names==['xs','s'] or len(set(names))!=2:
            return text
        keys=dict(zip(names,('xs','s')))
        nodes=list(ast.walk(tree))
        if len(nodes)>350 or any(isinstance(n,ast.Name) and n.id in {'xs','s'}-set(names)
                                 for n in nodes):
            return text
        for n in nodes:
            if isinstance(n,ast.Name) and n.id in keys:
                n.id=keys[n.id]
        for a in args.args:
            a.arg=keys[a.arg]
        return ast.unparse(tree)
    except (SyntaxError,ValueError,RecursionError):
        return text


def check(text,cases):
    with patch.object(old,'Diagnostic',NumericReturn):
        return old.check(positional(text),cases)
