"""Unit tests for the Ferro type checker."""

import pytest

from ferro.compiler.parser import parse
from ferro.compiler.semantic import type_check


class TestTypeChecker:
    """Test suite for the Ferro type checker."""

    def test_simple_function(self) -> None:
        """Test type checking a simple function."""
        source = """
        fn main() -> i32 {
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_arithmetic_operations(self) -> None:
        """Test type checking arithmetic operations."""
        source = """
        fn calc() -> i32 {
            let a: i32 = 10;
            let b: i32 = 20;
            return a + b;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_undefined_variable(self) -> None:
        """Test that undefined variables are caught."""
        source = """
        fn main() -> i32 {
            return x;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "Undefined variable" in type_errors[0].message

    def test_type_mismatch(self) -> None:
        """Test that type mismatches are caught."""
        source = """
        fn main() -> i32 {
            let x: bool = 42;
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "Type mismatch" in type_errors[0].message

    def test_function_call_type(self) -> None:
        """Test type checking function calls."""
        source = """
        fn add(a: i32, b: i32) -> i32 {
            return a + b;
        }
        fn main() -> i32 {
            return add(1, 2);
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_wrong_argument_count(self) -> None:
        """Test that wrong argument counts are caught."""
        source = """
        fn add(a: i32, b: i32) -> i32 {
            return a + b;
        }
        fn main() -> i32 {
            return add(1);
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "expects" in type_errors[0].message and "arguments" in type_errors[0].message

    def test_boolean_condition(self) -> None:
        """Test that conditions must be boolean."""
        source = """
        fn main() -> i32 {
            let result = if 42 { 1 } else { 0 };
            return result;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "Type mismatch" in type_errors[0].message

    def test_comparison_returns_bool(self) -> None:
        """Test that comparisons return boolean."""
        source = """
        fn check() -> bool {
            return 1 < 2;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_struct_definition(self) -> None:
        """Test type checking struct definitions."""
        source = """
        struct Point {
            x: i32,
            y: i32,
        }
        fn main() -> i32 {
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        # Check that struct is in symbol table
        point = symbol_table.resolve_struct("Point")
        assert point is not None
        assert "x" in point.fields
        assert "y" in point.fields

    def test_struct_instantiation(self) -> None:
        """Test type checking struct instantiation."""
        source = """
        struct Point {
            x: i32,
            y: i32,
        }
        fn main() -> i32 {
            let p = Point { x: 1, y: 2 };
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_struct_missing_field(self) -> None:
        """Test that missing struct fields are caught."""
        source = """
        struct Point {
            x: i32,
            y: i32,
        }
        fn main() -> i32 {
            let p = Point { x: 1 };
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "Missing field" in type_errors[0].message

    def test_duplicate_function(self) -> None:
        """Test that duplicate functions are caught."""
        source = """
        fn foo() -> i32 {
            return 0;
        }
        fn foo() -> i32 {
            return 1;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "already defined" in type_errors[0].message

    def test_immutable_variable_assignment(self) -> None:
        """Test that assignment to immutable variables is caught."""
        source = """
        fn main() -> i32 {
            let x: i32 = 1;
            x = 2;
            return x;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "immutable" in type_errors[0].message

    def test_mutable_variable_assignment(self) -> None:
        """Test that assignment to mutable variables works."""
        source = """
        fn main() -> i32 {
            let mut x: i32 = 1;
            x = 2;
            return x;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_while_loop(self) -> None:
        """Test type checking while loops."""
        source = """
        fn main() -> i32 {
            let mut x: i32 = 0;
            while x < 10 {
                x = x + 1;
            }
            return x;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_logical_operators(self) -> None:
        """Test type checking logical operators."""
        source = """
        fn test() -> bool {
            let a: bool = true;
            let b: bool = false;
            return a && b || !a;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_float_arithmetic(self) -> None:
        """Test type checking float arithmetic."""
        source = """
        fn calc() -> f64 {
            let a: f64 = 1.5;
            let b: f64 = 2.5;
            return a + b;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0
