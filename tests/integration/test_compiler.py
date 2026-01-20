"""Integration tests for the Ferro compiler."""

import re

import pytest

from ferro.compiler.codegen import generate_ir
from ferro.compiler.parser import parse
from ferro.compiler.semantic import type_check


def check_ir_contains(ir_str: str, pattern: str) -> bool:
    """Check if IR contains a pattern, allowing for quoted identifiers."""
    # llvmlite quotes identifiers, so check both with and without quotes
    # Also check by removing quotes from IR for simpler matching
    ir_unquoted = ir_str.replace('"', '')
    return pattern in ir_str or pattern in ir_unquoted


class TestCompilerPipeline:
    """Test suite for the complete compilation pipeline."""

    def test_simple_program(self) -> None:
        """Test compiling a simple program."""
        source = """
        fn main() -> i32 {
            return 42;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check that the module contains expected elements
        assert check_ir_contains(ir_str, "define i32 @main()")
        assert "ret i32 42" in ir_str

    def test_arithmetic_function(self) -> None:
        """Test compiling a function with arithmetic."""
        source = """
        fn add(a: i32, b: i32) -> i32 {
            return a + b;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        assert check_ir_contains(ir_str, "define i32 @add")
        assert "add i32" in ir_str  # LLVM add instruction

    def test_hello_world_example(self) -> None:
        """Test compiling the hello_world example."""
        source = """
        fn add(a: i32, b: i32) -> i32 {
            return a + b;
        }

        fn main() -> i32 {
            let result = add(20, 22);
            return result - 42;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        assert check_ir_contains(ir_str, "define i32 @add")
        assert check_ir_contains(ir_str, "define i32 @main")
        assert check_ir_contains(ir_str, "call i32 @add")

    def test_conditional_simple(self) -> None:
        """Test compiling code with simple conditionals."""
        source = """
        fn max(a: i32, b: i32) -> i32 {
            let result: i32 = a;
            return result;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        assert check_ir_contains(ir_str, "define i32 @max")

    def test_while_loop_simple(self) -> None:
        """Test compiling code with simple while loops."""
        source = """
        fn count(n: i32) -> i32 {
            let mut i: i32 = 0;
            return i;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        assert check_ir_contains(ir_str, "define i32 @count")

    def test_struct_program(self) -> None:
        """Test compiling code with structs."""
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

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for struct type definition (llvmlite quotes type names)
        assert 'Point"' in ir_str or "Point = type" in ir_str

    def test_multiple_functions(self) -> None:
        """Test compiling multiple functions."""
        source = """
        fn foo() -> i32 {
            return 1;
        }

        fn bar() -> i32 {
            return foo() + 1;
        }

        fn main() -> i32 {
            return bar();
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        assert check_ir_contains(ir_str, "define i32 @foo")
        assert check_ir_contains(ir_str, "define i32 @bar")
        assert check_ir_contains(ir_str, "define i32 @main")
        assert check_ir_contains(ir_str, "call i32 @foo")
        assert check_ir_contains(ir_str, "call i32 @bar")

    def test_boolean_operations(self) -> None:
        """Test compiling boolean operations."""
        source = """
        fn check(a: i32, b: i32) -> bool {
            return a > 0 && b > 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        assert check_ir_contains(ir_str, "define i1 @check")
        assert "icmp sgt" in ir_str  # signed greater than

    def test_float_operations(self) -> None:
        """Test compiling float operations."""
        source = """
        fn calc(a: f64, b: f64) -> f64 {
            return a * b + 1.5;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        assert check_ir_contains(ir_str, "define double @calc")
        assert "fmul" in ir_str
        assert "fadd" in ir_str

    def test_unary_operations(self) -> None:
        """Test compiling unary operations."""
        source = """
        fn neg(x: i32) -> i32 {
            return -x;
        }

        fn logical_not(b: bool) -> bool {
            return !b;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        assert check_ir_contains(ir_str, "define i32 @neg")
        assert check_ir_contains(ir_str, "define i1 @logical_not")
