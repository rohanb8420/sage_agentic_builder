"""Calculator tool examples."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable

from pydantic import BaseModel, Field

from agentic_lab.tools.base import Tool, ToolError


class CalculatorInput(BaseModel):
    """Input for arithmetic evaluation."""

    expression: str = Field(min_length=1, examples=["(12 + 8) / 5"])


class CalculatorOutput(BaseModel):
    """Calculator result."""

    result: float
    expression: str


class CalculatorTool(Tool[CalculatorInput, CalculatorOutput]):
    """Safely evaluate simple arithmetic expressions."""

    name = "calculator"
    description = "Evaluate arithmetic expressions with +, -, *, /, **, %, and parentheses."
    input_model = CalculatorInput
    output_model = CalculatorOutput

    _binary_operators: dict[type[ast.operator], Callable[[float, float], float]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
    }
    _unary_operators: dict[type[ast.unaryop], Callable[[float], float]] = {
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def run(self, args: CalculatorInput) -> CalculatorOutput:
        node = ast.parse(args.expression, mode="eval")
        result = self._eval(node.body)
        return CalculatorOutput(result=float(result), expression=args.expression)

    def _eval(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in self._binary_operators:
                raise ToolError(f"Unsupported operator: {op_type.__name__}")
            return float(
                self._binary_operators[op_type](self._eval(node.left), self._eval(node.right))
            )
        if isinstance(node, ast.UnaryOp):
            unary_op_type = type(node.op)
            if unary_op_type not in self._unary_operators:
                raise ToolError(f"Unsupported unary operator: {unary_op_type.__name__}")
            return float(self._unary_operators[unary_op_type](self._eval(node.operand)))
        raise ToolError(f"Unsupported expression node: {type(node).__name__}")
