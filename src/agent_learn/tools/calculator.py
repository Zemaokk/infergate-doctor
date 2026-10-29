import ast
import operator

from simpleeval import SimpleEval


def calculator(expression: str) -> str:
    s = SimpleEval()
    s.operators = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }
    res = s.eval(expr=expression)
    return f"result is {res}"
