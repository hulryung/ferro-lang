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

    def test_type_inference_integer(self) -> None:
        """Test type inference for integer literals."""
        source = """
        fn main() -> i32 {
            let x = 42;
            return x;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_type_inference_float(self) -> None:
        """Test type inference for float literals."""
        source = """
        fn main() -> f64 {
            let x = 3.14;
            return x;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_type_inference_bool(self) -> None:
        """Test type inference for boolean literals."""
        source = """
        fn main() -> bool {
            let x = true;
            return x;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_type_inference_from_expression(self) -> None:
        """Test type inference from complex expressions."""
        source = """
        fn main() -> i32 {
            let a: i32 = 10;
            let b = a + 5;
            return b;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_type_inference_struct(self) -> None:
        """Test type inference for struct expressions."""
        source = """
        struct Point {
            x: i32,
            y: i32,
        }
        fn main() -> i32 {
            let p = Point { x: 1, y: 2 };
            return p.x;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_enum_definition(self) -> None:
        """Test type checking a simple enum definition."""
        source = """
        enum Color {
            Red,
            Green,
            Blue,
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
        assert symbol_table.resolve_enum("Color") is not None

    def test_enum_duplicate_definition(self) -> None:
        """Test that duplicate enum definitions are rejected."""
        source = """
        enum Color {
            Red,
        }

        enum Color {
            Blue,
        }

        fn main() -> i32 {
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "already defined" in type_errors[0].message

    def test_enum_unit_variant_usage(self) -> None:
        """Test using unit enum variants."""
        source = """
        enum Color {
            Red,
            Green,
            Blue,
        }

        fn main() -> i32 {
            let c = Color::Red;
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_enum_tuple_variant_usage(self) -> None:
        """Test using tuple enum variants."""
        source = """
        enum Option {
            Some(i32),
            None,
        }

        fn main() -> i32 {
            let x = Option::Some(42);
            let y = Option::None;
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

    def test_enum_invalid_variant(self) -> None:
        """Test error for invalid enum variant."""
        source = """
        enum Color {
            Red,
            Green,
        }

        fn main() -> i32 {
            let c = Color::Blue;
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "no variant" in type_errors[0].message

    def test_generic_function(self) -> None:
        """Test generic function type checking."""
        source = """
        fn identity<T>(x: T) -> T {
            return x;
        }

        fn main() -> i32 {
            let a = identity(42);
            let b = identity(true);
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        # Verify the function has type parameters
        func = symbol_table.resolve_function("identity")
        assert func is not None
        assert len(func.type_parameters) == 1
        assert func.type_parameters[0] == "T"

    def test_generic_function_multiple_params(self) -> None:
        """Test generic function with multiple type parameters."""
        source = """
        fn pair<A, B>(a: A, b: B) -> A {
            return a;
        }

        fn main() -> i32 {
            let x = pair(1, true);
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) == 0

        # Verify the function has type parameters
        func = symbol_table.resolve_function("pair")
        assert func is not None
        assert len(func.type_parameters) == 2
        assert func.type_parameters[0] == "A"
        assert func.type_parameters[1] == "B"

    def test_generic_struct(self) -> None:
        """Test generic struct type checking."""
        source = """
        struct Container<T> {
            value: T,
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

        # Verify the struct has type parameters
        struct = symbol_table.resolve_struct("Container")
        assert struct is not None
        assert len(struct.type_parameters) == 1
        assert struct.type_parameters[0] == "T"

    def test_generic_struct_multiple_params(self) -> None:
        """Test generic struct with multiple type parameters."""
        source = """
        struct Pair<K, V> {
            key: K,
            value: V,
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

        # Verify the struct has type parameters
        struct = symbol_table.resolve_struct("Pair")
        assert struct is not None
        assert len(struct.type_parameters) == 2
        assert struct.type_parameters[0] == "K"
        assert struct.type_parameters[1] == "V"

    def test_trait_definition(self) -> None:
        """Test type checking a simple trait definition."""
        source = """
        trait Printable {
            fn print(&self);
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

        # Verify trait is in symbol table
        trait = symbol_table.resolve_trait("Printable")
        assert trait is not None
        assert "print" in trait.methods
        assert trait.methods["print"].self_param == "&self"

    def test_trait_duplicate_definition(self) -> None:
        """Test that duplicate trait definitions are rejected."""
        source = """
        trait Foo {
            fn bar(&self);
        }

        trait Foo {
            fn baz(&self);
        }

        fn main() -> i32 {
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "already defined" in type_errors[0].message

    def test_trait_with_multiple_methods(self) -> None:
        """Test trait with multiple method signatures."""
        source = """
        trait Calculator {
            fn add(&self, a: i32, b: i32) -> i32;
            fn subtract(&self, a: i32, b: i32) -> i32;
            fn multiply(a: i32, b: i32) -> i32;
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

        trait = symbol_table.resolve_trait("Calculator")
        assert trait is not None
        assert len(trait.methods) == 3
        assert trait.methods["add"].self_param == "&self"
        assert trait.methods["subtract"].self_param == "&self"
        assert trait.methods["multiply"].self_param is None  # No self param

    def test_generic_trait(self) -> None:
        """Test generic trait definition."""
        source = """
        trait Container<T> {
            fn get(&self) -> T;
            fn set(&mut self, value: T);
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

        trait = symbol_table.resolve_trait("Container")
        assert trait is not None
        assert len(trait.type_parameters) == 1
        assert trait.type_parameters[0] == "T"
        assert len(trait.methods) == 2

    def test_trait_implementation_valid(self) -> None:
        """Test valid trait implementation."""
        source = """
        trait Printable {
            fn print(&self);
        }

        struct Point {
            x: i32,
            y: i32,
        }

        impl Printable for Point {
            fn print(&self) {
                return;
            }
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

    def test_trait_implementation_missing_method(self) -> None:
        """Test that missing trait method implementation is caught."""
        source = """
        trait Printable {
            fn print(&self);
            fn display(&self);
        }

        struct Point {
            x: i32,
            y: i32,
        }

        impl Printable for Point {
            fn print(&self) {
                return;
            }
        }

        fn main() -> i32 {
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "Missing implementation" in type_errors[0].message
        assert "display" in type_errors[0].message

    def test_trait_implementation_wrong_signature(self) -> None:
        """Test that wrong method signature is caught."""
        source = """
        trait Calculator {
            fn add(&self, a: i32, b: i32) -> i32;
        }

        struct MyCalc {
            base: i32,
        }

        impl Calculator for MyCalc {
            fn add(&self, a: i32) -> i32 {
                return a;
            }
        }

        fn main() -> i32 {
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "wrong number of parameters" in type_errors[0].message

    def test_trait_implementation_wrong_receiver(self) -> None:
        """Test that wrong receiver type is caught."""
        source = """
        trait Printable {
            fn print(&self);
        }

        struct Point {
            x: i32,
            y: i32,
        }

        impl Printable for Point {
            fn print(&mut self) {
                return;
            }
        }

        fn main() -> i32 {
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "wrong receiver" in type_errors[0].message

    def test_trait_implementation_unknown_trait(self) -> None:
        """Test that implementing unknown trait is caught."""
        source = """
        struct Point {
            x: i32,
            y: i32,
        }

        impl UnknownTrait for Point {
            fn foo(&self) {
                return;
            }
        }

        fn main() -> i32 {
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "not found" in type_errors[0].message

    def test_trait_implementation_extra_method(self) -> None:
        """Test that extra methods not in trait are caught."""
        source = """
        trait Printable {
            fn print(&self);
        }

        struct Point {
            x: i32,
            y: i32,
        }

        impl Printable for Point {
            fn print(&self) {
                return;
            }
            fn extra(&self) {
                return;
            }
        }

        fn main() -> i32 {
            return 0;
        }
        """
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0
        assert ast is not None

        symbol_table, type_errors = type_check(ast)
        assert len(type_errors) > 0
        assert "not declared in trait" in type_errors[0].message
