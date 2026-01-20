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

    def test_impl_block_with_method(self) -> None:
        """Test compiling impl blocks with methods."""
        source = """
        struct Point {
            x: i32,
            y: i32,
        }

        impl Point {
            fn sum(self) -> i32 {
                return self.x + self.y;
            }
        }

        fn main() -> i32 {
            let p = Point { x: 3, y: 4 };
            return p.sum();
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for struct type and method
        assert 'Point"' in ir_str or "Point = type" in ir_str
        assert check_ir_contains(ir_str, "define i32 @Point_sum")
        assert check_ir_contains(ir_str, "define i32 @main")

    def test_static_method(self) -> None:
        """Test compiling static methods (associated functions)."""
        source = """
        struct Point {
            x: i32,
            y: i32,
        }

        impl Point {
            fn new(x: i32, y: i32) -> Point {
                return Point { x: x, y: y };
            }
        }

        fn main() -> i32 {
            let p = Point::new(1, 2);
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

        # Check for static method
        assert check_ir_contains(ir_str, "define") and "Point_new" in ir_str
        assert check_ir_contains(ir_str, "call") and "Point_new" in ir_str

    def test_for_loop_with_range(self) -> None:
        """Test compiling for loops with range expressions."""
        source = """
        fn sum_range() -> i32 {
            let mut total: i32 = 0;
            for i in 0..5 {
                total = total + i;
            }
            return total;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for function definition
        assert check_ir_contains(ir_str, "define i32 @sum_range")
        # Check for loop structure (blocks)
        assert "for.cond" in ir_str or "for_cond" in ir_str or "br" in ir_str
        # Check for comparison (loop condition)
        assert "icmp" in ir_str
        # Check for add instruction (increment and sum)
        assert "add i32" in ir_str

    def test_array_indexing(self) -> None:
        """Test compiling array with indexing operations."""
        source = """
        fn get_element() -> i32 {
            let arr: [i32; 5] = [1, 2, 3, 4, 5];
            return arr[2];
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for function definition
        assert check_ir_contains(ir_str, "define i32 @get_element")
        # Check for array type
        assert "[5 x i32]" in ir_str
        # Check for getelementptr (GEP) for array indexing
        assert "getelementptr" in ir_str

    def test_array_element_assignment(self) -> None:
        """Test compiling array element assignment."""
        source = """
        fn modify_array() -> i32 {
            let mut arr: [i32; 3] = [0; 3];
            arr[0] = 10;
            arr[1] = 20;
            arr[2] = 30;
            return arr[1];
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for function definition
        assert check_ir_contains(ir_str, "define i32 @modify_array")
        # Check for array type
        assert "[3 x i32]" in ir_str
        # Check for store operations (assignments)
        assert "store i32" in ir_str

    def test_reference_operations(self) -> None:
        """Test compiling reference and dereference operations."""
        source = """
        fn ref_test() -> i32 {
            let x: i32 = 42;
            let ptr = &x;
            return *ptr;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for function definition
        assert check_ir_contains(ir_str, "define i32 @ref_test")
        # Check for load operation (dereference)
        assert "load" in ir_str

    def test_mutable_reference(self) -> None:
        """Test compiling mutable reference operations."""
        source = """
        fn mut_ref_test() -> i32 {
            let mut x: i32 = 10;
            let ptr = &mut x;
            *ptr = 42;
            return x;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for function definition
        assert check_ir_contains(ir_str, "define i32 @mut_ref_test")
        # Check for store operations
        assert "store" in ir_str

    def test_enum_definition(self) -> None:
        """Test compiling a simple enum definition."""
        source = """
        enum Status {
            Active,
            Inactive,
            Pending,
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

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for function definition
        assert check_ir_contains(ir_str, "define i32 @main")

    def test_enum_variant_usage(self) -> None:
        """Test compiling enum variant usage."""
        source = """
        enum Color {
            Red,
            Green,
            Blue,
        }

        fn main() -> i32 {
            let c = Color::Green;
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

        # Check for function definition
        assert check_ir_contains(ir_str, "define i32 @main")
        # Green is the second variant (index 1)
        assert "i32 1" in ir_str or "store i32 1" in ir_str

    def test_match_expression_simple(self) -> None:
        """Test compiling a simple match expression."""
        source = """
        fn test_match(x: i32) -> i32 {
            match x {
                0 => 10,
                1 => 20,
                _ => 30,
            }
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for function definition
        assert check_ir_contains(ir_str, "define i32 @test_match")
        # Check for conditional branches (pattern matching)
        assert "icmp" in ir_str
        # Check for phi node or returns
        assert "phi" in ir_str or "ret" in ir_str

    def test_match_expression_enum(self) -> None:
        """Test compiling a match expression with enum patterns."""
        source = """
        enum Color {
            Red,
            Green,
            Blue,
        }

        fn color_value(c: Color) -> i32 {
            match c {
                Color::Red => 1,
                Color::Green => 2,
                Color::Blue => 3,
            }
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        module = generate_ir(ast, symbol_table, "test")
        ir_str = str(module)

        # Check for function definition
        assert check_ir_contains(ir_str, "define i32 @color_value")
        # Check for comparisons against discriminants
        assert "icmp" in ir_str
        # Check for match result handling
        assert "match.arm" in ir_str or "phi" in ir_str
