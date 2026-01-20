"""Unit tests for the Ferro parser."""

import pytest

from ferro.compiler.ast import (
    BinaryOp,
    BlockExpr,
    BoolLiteral,
    CallExpr,
    EnumDef,
    EnumPattern,
    EnumVariant,
    ExpressionStatement,
    ExternFunctionDecl,
    ForStatement,
    FunctionDef,
    Identifier,
    IdentifierPattern,
    IfExpr,
    IntegerLiteral,
    LetStatement,
    MatchArm,
    MatchExpr,
    ModuleDef,
    PrimitiveType,
    Program,
    RangeExpr,
    ReturnStatement,
    StructDef,
    UseItem,
    UseStatement,
    WhileStatement,
    WildcardPattern,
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

    def test_if_with_identifier_condition(self) -> None:
        """Test parsing if with identifier-based conditions (no struct literal ambiguity)."""
        source = """
        fn max(a: i32, b: i32) -> i32 {
            if a > b {
                return a;
            } else {
                return b;
            }
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        func = ast.items[0]
        assert isinstance(func, FunctionDef)
        assert func.name == "max"

        # First statement should be an if expression
        stmt = func.body.statements[0]
        assert isinstance(stmt, ExpressionStatement)
        assert isinstance(stmt.expression, IfExpr)

        # Condition should be a > b
        if_expr = stmt.expression
        assert isinstance(if_expr.condition, BinaryOp)
        assert if_expr.condition.operator == ">"

    def test_while_with_identifier_condition(self) -> None:
        """Test parsing while with identifier-based conditions."""
        source = """
        fn count(n: i32) -> i32 {
            let mut i: i32 = 0;
            while i < n {
                i = i + 1;
            }
            return i;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        # Second statement should be a while loop
        while_stmt = func.body.statements[1]
        assert isinstance(while_stmt, WhileStatement)

        # Condition should be i < n
        assert isinstance(while_stmt.condition, BinaryOp)
        assert while_stmt.condition.operator == "<"

    def test_for_loop_with_range(self) -> None:
        """Test parsing for loop with range expression."""
        source = """
        fn sum_range() -> i32 {
            let mut total: i32 = 0;
            for i in 0..10 {
                total = total + i;
            }
            return total;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        # Second statement should be a for loop
        for_stmt = func.body.statements[1]
        assert isinstance(for_stmt, ForStatement)
        assert for_stmt.variable == "i"

        # Iterable should be a range expression
        assert isinstance(for_stmt.iterable, RangeExpr)
        assert isinstance(for_stmt.iterable.start, IntegerLiteral)
        assert for_stmt.iterable.start.value == 0
        assert isinstance(for_stmt.iterable.end, IntegerLiteral)
        assert for_stmt.iterable.end.value == 10
        assert for_stmt.iterable.inclusive is False

    def test_range_expression(self) -> None:
        """Test parsing range expressions in different contexts."""
        source = """
        fn test() -> i32 {
            let r = 1..5;
            return 0;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        let_stmt = func.body.statements[0]
        assert isinstance(let_stmt, LetStatement)
        assert isinstance(let_stmt.initializer, RangeExpr)
        assert let_stmt.initializer.start.value == 1
        assert let_stmt.initializer.end.value == 5

    def test_enum_definition_simple(self) -> None:
        """Test parsing a simple enum definition."""
        source = """
        enum Color {
            Red,
            Green,
            Blue,
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        enum_def = ast.items[0]
        assert isinstance(enum_def, EnumDef)
        assert enum_def.name == "Color"
        assert len(enum_def.variants) == 3

        assert enum_def.variants[0].name == "Red"
        assert enum_def.variants[1].name == "Green"
        assert enum_def.variants[2].name == "Blue"

    def test_enum_definition_with_tuple_variants(self) -> None:
        """Test parsing an enum with tuple variants."""
        source = """
        enum Option {
            Some(i32),
            None,
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        enum_def = ast.items[0]
        assert isinstance(enum_def, EnumDef)
        assert enum_def.name == "Option"
        assert len(enum_def.variants) == 2

        some_variant = enum_def.variants[0]
        assert some_variant.name == "Some"
        assert len(some_variant.fields) == 1

        none_variant = enum_def.variants[1]
        assert none_variant.name == "None"
        assert len(none_variant.fields) == 0

    def test_match_expression_simple(self) -> None:
        """Test parsing a simple match expression."""
        source = """
        fn test(x: i32) -> i32 {
            match x {
                0 => 10,
                1 => 20,
                _ => 30,
            }
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[0]
        assert isinstance(func, FunctionDef)

        # The body should contain a match expression
        match_expr = func.body.final_expr
        assert isinstance(match_expr, MatchExpr)
        assert len(match_expr.arms) == 3

        # Check wildcard pattern
        assert isinstance(match_expr.arms[2].pattern, WildcardPattern)

    def test_match_expression_enum(self) -> None:
        """Test parsing a match expression with enum patterns."""
        source = """
        enum Option {
            Some(i32),
            None,
        }

        fn get_or_default(opt: Option) -> i32 {
            match opt {
                Option::Some(x) => x,
                Option::None => 0,
            }
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        func = ast.items[1]
        assert isinstance(func, FunctionDef)

        match_expr = func.body.final_expr
        assert isinstance(match_expr, MatchExpr)
        assert len(match_expr.arms) == 2

        # Check enum pattern with binding
        some_pattern = match_expr.arms[0].pattern
        assert isinstance(some_pattern, EnumPattern)
        assert some_pattern.enum_name == "Option"
        assert some_pattern.variant_name == "Some"
        assert len(some_pattern.bindings) == 1
        assert isinstance(some_pattern.bindings[0], IdentifierPattern)
        assert some_pattern.bindings[0].name == "x"

        # Check unit enum pattern
        none_pattern = match_expr.arms[1].pattern
        assert isinstance(none_pattern, EnumPattern)
        assert none_pattern.enum_name == "Option"
        assert none_pattern.variant_name == "None"
        assert len(none_pattern.bindings) == 0

    def test_generic_function(self) -> None:
        """Test parsing a generic function."""
        source = """
        fn identity<T>(x: T) -> T {
            return x;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        func = ast.items[0]
        assert isinstance(func, FunctionDef)
        assert func.name == "identity"
        assert len(func.type_parameters) == 1
        assert func.type_parameters[0].name == "T"
        assert len(func.parameters) == 1
        assert func.parameters[0].name == "x"

    def test_generic_function_multiple_params(self) -> None:
        """Test parsing a generic function with multiple type parameters."""
        source = """
        fn swap<T, U>(a: T, b: U) -> T {
            return a;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        func = ast.items[0]
        assert isinstance(func, FunctionDef)
        assert func.name == "swap"
        assert len(func.type_parameters) == 2
        assert func.type_parameters[0].name == "T"
        assert func.type_parameters[1].name == "U"

    def test_generic_struct(self) -> None:
        """Test parsing a generic struct."""
        source = """
        struct Container<T> {
            value: T,
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        struct = ast.items[0]
        assert isinstance(struct, StructDef)
        assert struct.name == "Container"
        assert len(struct.type_parameters) == 1
        assert struct.type_parameters[0].name == "T"
        assert len(struct.fields) == 1
        assert struct.fields[0].name == "value"

    def test_generic_struct_multiple_params(self) -> None:
        """Test parsing a generic struct with multiple type parameters."""
        source = """
        struct Pair<K, V> {
            key: K,
            value: V,
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        struct = ast.items[0]
        assert isinstance(struct, StructDef)
        assert struct.name == "Pair"
        assert len(struct.type_parameters) == 2
        assert struct.type_parameters[0].name == "K"
        assert struct.type_parameters[1].name == "V"

    def test_trait_definition_simple(self) -> None:
        """Test parsing a simple trait definition."""
        source = """
        trait Display {
            fn display(&self) -> i32;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        from ferro.compiler.ast import TraitDef
        trait = ast.items[0]
        assert isinstance(trait, TraitDef)
        assert trait.name == "Display"
        assert len(trait.methods) == 1
        assert trait.methods[0].name == "display"
        assert trait.methods[0].self_param == "&self"

    def test_trait_definition_with_params(self) -> None:
        """Test parsing a trait with method parameters."""
        source = """
        trait Add {
            fn add(&self, other: i32) -> i32;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        from ferro.compiler.ast import TraitDef
        trait = ast.items[0]
        assert isinstance(trait, TraitDef)
        assert trait.name == "Add"
        assert len(trait.methods) == 1
        assert trait.methods[0].name == "add"
        assert trait.methods[0].self_param == "&self"
        assert len(trait.methods[0].parameters) == 1
        assert trait.methods[0].parameters[0].name == "other"

    def test_trait_definition_generic(self) -> None:
        """Test parsing a generic trait definition."""
        source = """
        trait Convert<T> {
            fn convert(&self) -> T;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        from ferro.compiler.ast import TraitDef
        trait = ast.items[0]
        assert isinstance(trait, TraitDef)
        assert trait.name == "Convert"
        assert len(trait.type_parameters) == 1
        assert trait.type_parameters[0].name == "T"

    def test_impl_trait_for_struct(self) -> None:
        """Test parsing impl Trait for Type syntax."""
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
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 3

        from ferro.compiler.ast import ImplBlock, TraitDef
        impl_block = ast.items[2]
        assert isinstance(impl_block, ImplBlock)
        assert impl_block.target_type == "Point"
        assert impl_block.trait_name == "Printable"
        assert len(impl_block.methods) == 1
        assert impl_block.methods[0].name == "print"

    def test_closure_no_params(self) -> None:
        """Test parsing a closure with no parameters."""
        source = """
        fn main() -> i32 {
            let f = || 42;
            return 0;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        from ferro.compiler.ast import ClosureExpr, LetStatement
        func = ast.items[0]
        let_stmt = func.body.statements[0]
        assert isinstance(let_stmt, LetStatement)
        closure = let_stmt.initializer
        assert isinstance(closure, ClosureExpr)
        assert len(closure.parameters) == 0
        assert closure.return_type is None

    def test_closure_single_param(self) -> None:
        """Test parsing a closure with a single typed parameter."""
        source = """
        fn main() -> i32 {
            let f = |x: i32| x + 1;
            return 0;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        from ferro.compiler.ast import ClosureExpr, LetStatement
        func = ast.items[0]
        let_stmt = func.body.statements[0]
        assert isinstance(let_stmt, LetStatement)
        closure = let_stmt.initializer
        assert isinstance(closure, ClosureExpr)
        assert len(closure.parameters) == 1
        assert closure.parameters[0].name == "x"

    def test_closure_multiple_params(self) -> None:
        """Test parsing a closure with multiple parameters."""
        source = """
        fn main() -> i32 {
            let add = |a: i32, b: i32| a + b;
            return 0;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        from ferro.compiler.ast import ClosureExpr, LetStatement
        func = ast.items[0]
        let_stmt = func.body.statements[0]
        assert isinstance(let_stmt, LetStatement)
        closure = let_stmt.initializer
        assert isinstance(closure, ClosureExpr)
        assert len(closure.parameters) == 2
        assert closure.parameters[0].name == "a"
        assert closure.parameters[1].name == "b"

    def test_closure_with_block_body(self) -> None:
        """Test parsing a closure with a block body."""
        source = """
        fn main() -> i32 {
            let f = |x: i32| {
                let y = x + 1;
                return y;
            };
            return 0;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        from ferro.compiler.ast import BlockExpr, ClosureExpr, LetStatement
        func = ast.items[0]
        let_stmt = func.body.statements[0]
        assert isinstance(let_stmt, LetStatement)
        closure = let_stmt.initializer
        assert isinstance(closure, ClosureExpr)
        assert isinstance(closure.body, BlockExpr)

    def test_closure_with_return_type(self) -> None:
        """Test parsing a closure with explicit return type."""
        source = """
        fn main() -> i32 {
            let f = |x: i32| -> i32 {
                return x + 1;
            };
            return 0;
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None

        from ferro.compiler.ast import ClosureExpr, LetStatement, PrimitiveType
        func = ast.items[0]
        let_stmt = func.body.statements[0]
        assert isinstance(let_stmt, LetStatement)
        closure = let_stmt.initializer
        assert isinstance(closure, ClosureExpr)
        assert closure.return_type is not None
        assert isinstance(closure.return_type, PrimitiveType)
        assert closure.return_type.name == "i32"

    # Module tests

    def test_module_def_external(self) -> None:
        """Test parsing an external module declaration (mod foo;)."""
        source = """
        mod utils;
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], ModuleDef)

        module = ast.items[0]
        assert module.name == "utils"
        assert module.items is None  # External module
        assert module.is_public is False

    def test_module_def_external_pub(self) -> None:
        """Test parsing a public external module declaration (pub mod foo;)."""
        source = """
        pub mod api;
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], ModuleDef)

        module = ast.items[0]
        assert module.name == "api"
        assert module.items is None  # External module
        assert module.is_public is True

    def test_module_def_inline(self) -> None:
        """Test parsing an inline module definition (mod foo { ... })."""
        source = """
        mod math {
            fn add(a: i32, b: i32) -> i32 {
                return a + b;
            }
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], ModuleDef)

        module = ast.items[0]
        assert module.name == "math"
        assert module.items is not None
        assert len(module.items) == 1
        assert isinstance(module.items[0], FunctionDef)
        assert module.items[0].name == "add"

    def test_module_def_inline_pub(self) -> None:
        """Test parsing a public inline module definition (pub mod foo { ... })."""
        source = """
        pub mod utils {
            fn helper() -> i32 {
                return 42;
            }
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        module = ast.items[0]
        assert isinstance(module, ModuleDef)
        assert module.name == "utils"
        assert module.is_public is True
        assert module.items is not None
        assert len(module.items) == 1

    def test_nested_modules(self) -> None:
        """Test parsing nested modules."""
        source = """
        mod outer {
            mod inner {
                fn foo() -> i32 {
                    return 1;
                }
            }
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        outer = ast.items[0]
        assert isinstance(outer, ModuleDef)
        assert outer.name == "outer"
        assert outer.items is not None
        assert len(outer.items) == 1

        inner = outer.items[0]
        assert isinstance(inner, ModuleDef)
        assert inner.name == "inner"
        assert inner.items is not None
        assert len(inner.items) == 1

    # Use statement tests

    def test_use_statement_simple(self) -> None:
        """Test parsing a simple use statement (use foo::bar;)."""
        source = """
        use std::io;
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], UseStatement)

        use_stmt = ast.items[0]
        assert use_stmt.path == ["std"]
        assert len(use_stmt.items) == 1
        assert use_stmt.items[0].name == "io"
        assert use_stmt.items[0].alias is None
        assert use_stmt.is_glob is False

    def test_use_statement_alias(self) -> None:
        """Test parsing a use statement with alias (use foo::bar as baz;)."""
        source = """
        use std::collections::HashMap as Map;
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], UseStatement)

        use_stmt = ast.items[0]
        assert use_stmt.path == ["std", "collections"]
        assert len(use_stmt.items) == 1
        assert use_stmt.items[0].name == "HashMap"
        assert use_stmt.items[0].alias == "Map"

    def test_use_statement_glob(self) -> None:
        """Test parsing a glob use statement (use foo::*;)."""
        source = """
        use std::prelude::*;
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], UseStatement)

        use_stmt = ast.items[0]
        assert use_stmt.path == ["std", "prelude"]
        assert use_stmt.is_glob is True
        assert len(use_stmt.items) == 0

    def test_use_statement_multi(self) -> None:
        """Test parsing a multi-item use statement (use foo::{A, B, C};)."""
        source = """
        use std::collections::{Vec, HashMap, HashSet};
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], UseStatement)

        use_stmt = ast.items[0]
        assert use_stmt.path == ["std", "collections"]
        assert len(use_stmt.items) == 3
        assert use_stmt.items[0].name == "Vec"
        assert use_stmt.items[1].name == "HashMap"
        assert use_stmt.items[2].name == "HashSet"

    def test_use_statement_multi_with_alias(self) -> None:
        """Test parsing a multi-item use statement with aliases."""
        source = """
        use std::collections::{Vec, HashMap as Map};
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], UseStatement)

        use_stmt = ast.items[0]
        assert use_stmt.path == ["std", "collections"]
        assert len(use_stmt.items) == 2
        assert use_stmt.items[0].name == "Vec"
        assert use_stmt.items[0].alias is None
        assert use_stmt.items[1].name == "HashMap"
        assert use_stmt.items[1].alias == "Map"

    def test_module_with_use(self) -> None:
        """Test parsing a module containing use statements."""
        source = """
        mod math {
            use std::ops::Add;

            fn sum(a: i32, b: i32) -> i32 {
                return a + b;
            }
        }
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        module = ast.items[0]
        assert isinstance(module, ModuleDef)
        assert module.items is not None
        assert len(module.items) == 2
        assert isinstance(module.items[0], UseStatement)
        assert isinstance(module.items[1], FunctionDef)

    # Extern function tests

    def test_extern_function_decl(self) -> None:
        """Test parsing an extern function declaration."""
        source = """
        extern fn malloc(size: i64) -> *i8;
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], ExternFunctionDecl)

        extern_fn = ast.items[0]
        assert extern_fn.name == "malloc"
        assert len(extern_fn.parameters) == 1
        assert extern_fn.parameters[0].name == "size"
        assert extern_fn.return_type is not None

    def test_extern_function_decl_no_return(self) -> None:
        """Test parsing an extern function declaration with no return type."""
        source = """
        extern fn free(ptr: *i8);
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], ExternFunctionDecl)

        extern_fn = ast.items[0]
        assert extern_fn.name == "free"
        assert len(extern_fn.parameters) == 1
        assert extern_fn.return_type is None

    def test_extern_function_decl_with_link_name(self) -> None:
        """Test parsing an extern function declaration with a link name."""
        source = """
        extern "C" fn ferro_alloc(size: i64) -> *i8;
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1
        assert isinstance(ast.items[0], ExternFunctionDecl)

        extern_fn = ast.items[0]
        assert extern_fn.name == "ferro_alloc"
        assert extern_fn.link_name == "C"

    def test_extern_function_multiple_params(self) -> None:
        """Test parsing an extern function with multiple parameters."""
        source = """
        extern fn memcpy(dest: *i8, src: *i8, size: i64);
        """
        ast, errors = parse(source)

        assert len(errors) == 0
        assert ast is not None
        assert len(ast.items) == 1

        extern_fn = ast.items[0]
        assert isinstance(extern_fn, ExternFunctionDecl)
        assert extern_fn.name == "memcpy"
        assert len(extern_fn.parameters) == 3
        assert extern_fn.parameters[0].name == "dest"
        assert extern_fn.parameters[1].name == "src"
        assert extern_fn.parameters[2].name == "size"
