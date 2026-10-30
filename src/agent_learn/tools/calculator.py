import ast
import operator

from simpleeval import SimpleEval

from agent_learn.tools.base import Tool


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


CALCULATOR = Tool(
    name="calculator",
    description="精确计算四则运算表达式，凡涉及数值计算都应调用，不要心算。支持加法、减法、乘法、除法，除此之外的所有运算均不支持，支持括号、小数、负数",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "数学运算表达式，可以使用 + - * /、括号、整数、小数、负号，例如 (24 - 19) * 60",
            }
        },
        "required": ["expression"],
    },
    fn=calculator,
)
