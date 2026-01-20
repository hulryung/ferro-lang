"""Unit tests for the Ferro parser."""

import pytest

from ferro.compiler.ast import (
    BinaryOp,
    BlockExpr,
    BoolLiteral,
    CallExpr,
    ExpressionStatement,
    FunctionDef,
    Identifier,
    IfExpr,
    IntegerLiteral,
    LetStatement,
    PrimitiveType,
    Program,
    ReturnStatement,
    StructDef,
    WhileStatement,
)
from ferro.compiler.parser import parse


class TestParser:
    """Test suite for the Ferro parser."""

    def test_empty_program(self) -> None:
        """Test parsing an empty program."""
        ast, errors = parse("")

        assert len(errors) == 0
        assert ast is not None
        assert isinstance(ast, Program)
        assert len(ast.items) == 0

    def test_simple_function(self) -> None:
        """Test parsing a simple function."""
        source = """
        fn main() -> i32 {
            return 0;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], FunctionDef)

        func = ast.items[0]
        assert func.name == "main"
        assert len(func.parameters) == 0
        assert isinstance(func.return_type, PrimitiveType)
        assert func.return_type.name == "i32"

    def test_function_with_parameters(self) -> None:
        """Test parsing a function with parameters."""
        source = """
        fn add(a: i32, b: i32) -> i32 {
            return a + b;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        func = ast.items[0]
        assert isinstance(func, FunctionDef)
        assert func.name == "add"
        assert len(func.parameters) == 2
        assert func.parameters[0].name == "a"
        assert func.parameters[1].name == "b"

    def test_let_statement(self) -> None:
        """Test parsing let statements."""
        source = """
        fn main() {
            let x: i32 = 42;
            let mut y = 10;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        assert isinstance(func, FunctionDef)
        assert len(func.body.statements) == 2

        let1 = func.body.statements[0]
        assert isinstance(let1, LetStatement)
        assert let1.name == "x"
        assert not let1.mutable
        assert isinstance(let1.type_annotation, PrimitiveType)

        let2 = func.body.statements[1]
        assert isinstance(let2, LetStatement)
        assert let2.name == "y"
        assert let2.mutable

    def test_arithmetic_expressions(self) -> None:
        """Test parsing arithmetic expressions."""
        source = """
        fn calc() -> i32 {
            return 1 + 2 * 3;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        ret_stmt = func.body.statements[0]
        assert isinstance(ret_stmt, ReturnStatement)
        assert isinstance(ret_stmt.value, BinaryOp)

    def test_comparison_expressions(self) -> None:
        """Test parsing comparison expressions."""
        source = """
        fn check(x: i32) -> bool {
            return x > 0;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        ret_stmt = func.body.statements[0]
        assert isinstance(ret_stmt, ReturnStatement)
        assert isinstance(ret_stmt.value, BinaryOp)
        assert ret_stmt.value.operator == ">"

    def test_if_expression(self) -> None:
        """Test parsing if expressions."""
        # Simple if expression that works with current grammar
        source = """
        fn check(x: i32) -> i32 {
            let result = if x > 0 { 1 } else { 0 };
            return result;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        # The if is inside the function body via let statement
        assert len(func.body.statements) >= 1

    def test_while_statement(self) -> None:
        """Test parsing while statements."""
        source = """
        fn loop_test() {
            let mut x: i32 = 0;
            while x < 10 {
                x = x + 1;
            }
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        assert len(func.body.statements) == 2
        assert isinstance(func.body.statements[1], WhileStatement)

    def test_function_call(self) -> None:
        """Test parsing function calls."""
        source = """
        fn foo(x: i32) -> i32 {
            return x;
        }
        fn main() -> i32 {
            return foo(42);
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 2

        main_func = ast.items[1]
        ret_stmt = main_func.body.statements[0]
        assert isinstance(ret_stmt, ReturnStatement)
        assert isinstance(ret_stmt.value, CallExpr)
        assert isinstance(ret_stmt.value.callee, Identifier)
        assert ret_stmt.value.callee.name == "foo"

    def test_struct_definition(self) -> None:
        """Test parsing struct definitions."""
        source = """
        struct Point {
            x: f64,
            y: f64,
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], StructDef)

        struct = ast.items[0]
        assert struct.name == "Point"
        assert len(struct.fields) == 2
        assert struct.fields[0].name == "x"
        assert struct.fields[1].name == "y"

    def test_boolean_literals(self) -> None:
        """Test parsing boolean literals."""
        source = """
        fn test() -> bool {
            return true;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        ret_stmt = func.body.statements[0]
        assert isinstance(ret_stmt, ReturnStatement)
        assert isinstance(ret_stmt.value, BoolLiteral)
        assert ret_stmt.value.value is True

    def test_logical_operators(self) -> None:
        """Test parsing logical operators."""
        source = """
        fn test(a: bool, b: bool) -> bool {
            return a && b || !a;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

    def test_multiple_functions(self) -> None:
        """Test parsing multiple functions."""
        source = """
        fn foo() -> i32 {
            return 1;
        }
        fn bar() -> i32 {
            return 2;
        }
        fn baz() -> i32 {
            return 3;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 3

    def test_syntax_error(self) -> None:
        """Test that syntax errors are reported."""
        source = """
        fn main( {
            return 0;
        }
        """
        ast, errors = parse(source)

        assert len(errors) > 0

    def test_nested_expressions(self) -> None:
        """Test parsing nested expressions."""
        source = """
        fn calc() -> i32 {
            return (1 + 2) * (3 + 4);
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

    def test_operator_precedence(self) -> None:
        """Test that operator precedence is handled correctly."""
        source = """
        fn calc() -> i32 {
            return 1 + 2 * 3;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        ret_stmt = func.body.statements[0]
        assert isinstance(ret_stmt.value, BinaryOp)
        # The top-level operator should be + because * binds tighter
        assert ret_stmt.value.operator == "+"
        assert isinstance(ret_stmt.value.right, BinaryOp)
        assert ret_stmt.value.right.operator == "*"
