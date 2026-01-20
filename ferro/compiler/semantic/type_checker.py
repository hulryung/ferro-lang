"""Type checker for the Ferro compiler."""

from dataclasses import dataclass
from typing import Optional

from ferro.compiler.ast import (
    ASTVisitor,
    ArrayExpr,
    AssignmentExpr,
    BinaryOp,
    BlockExpr,
    BoolLiteral,
    CallExpr,
    CastExpr,
    ExpressionStatement,
    FieldAccess,
    FloatLiteral,
    ForStatement,
    FunctionDef,
    Identifier,
    IfExpr,
    ImplBlock,
    IndexAccess,
    IntegerLiteral,
    LetStatement,
    MethodCall,
    PathExpression,
    Program,
    ReturnStatement,
    StringLiteral,
    StructDef,
    StructExpr,
    UnaryOp,
    WhileStatement,
)
from ferro.compiler.lexer import SourceLocation

from .symbols import (
    BOOL_TYPE,
    F64_TYPE,
    I32_TYPE,
    PRIMITIVE_TYPES,
    UNKNOWN_TYPE,
    VOID_TYPE,
    FunctionSymbol,
    Scope,
    StructSymbol,
    Symbol,
    SymbolKind,
    SymbolTable,
    Type,
    TypeKind,
    type_from_node,
)


@dataclass(frozen=True)
class TypeError:
    """Represents a type error."""

    message: str
    location: Optional[SourceLocation]


class TypeChecker(ASTVisitor):
    """Type checker for the Ferro language."""

    def __init__(self) -> None:
        self.symbol_table = SymbolTable()
        self.errors: list[TypeError] = []
        self.current_function: Optional[FunctionSymbol] = None
        self.current_struct: Optional[StructSymbol] = None

    def check(self, program: Program) -> tuple[SymbolTable, list[TypeError]]:
        """Type check a program and return the symbol table and errors."""
        # First pass: collect struct and function declarations
        self._collect_declarations(program)
        # Second pass: check function bodies
        program.accept(self)
        return self.symbol_table, self.errors

    def _collect_declarations(self, program: Program) -> None:
        """Collect top-level declarations (structs, functions, impl blocks)."""
        for item in program.items:
            if isinstance(item, StructDef):
                self._declare_struct(item)
            elif isinstance(item, FunctionDef):
                self._declare_function(item)

        # Process impl blocks after structs are declared
        for item in program.items:
            if isinstance(item, ImplBlock):
                self._process_impl_block(item)

    def _declare_struct(self, node: StructDef) -> None:
        """Declare a struct in the symbol table."""
        fields: dict[str, Type] = {}
        for field_def in node.fields:
            field_type = type_from_node(field_def.type_annotation, self.symbol_table)
            fields[field_def.name] = field_type

        struct_symbol = StructSymbol(
            name=node.name,
            kind=SymbolKind.STRUCT,
            type_info=Type(kind=TypeKind.STRUCT, name=node.name),
            location=node.location,
            fields=fields,
        )

        if not self.symbol_table.define(struct_symbol):
            self._error(f"Struct '{node.name}' is already defined", node.location)

    def _declare_function(self, node: FunctionDef) -> None:
        """Declare a function in the symbol table."""
        param_types = []
        for param in node.parameters:
            param_type = type_from_node(param.type_annotation, self.symbol_table)
            param_types.append(param_type)

        return_type = VOID_TYPE
        if node.return_type is not None:
            return_type = type_from_node(node.return_type, self.symbol_table)

        func_symbol = FunctionSymbol(
            name=node.name,
            kind=SymbolKind.FUNCTION,
            type_info=Type(
                kind=TypeKind.FUNCTION,
                param_types=tuple(param_types),
                return_type=return_type,
            ),
            location=node.location,
            param_types=param_types,
            return_type=return_type,
        )

        if not self.symbol_table.define(func_symbol):
            self._error(f"Function '{node.name}' is already defined", node.location)

    def _process_impl_block(self, node: ImplBlock) -> None:
        """Process an impl block and add methods to the struct."""
        struct = self.symbol_table.resolve_struct(node.target_type)
        if struct is None:
            self._error(f"Struct '{node.target_type}' not found", node.location)
            return

        for method in node.methods:
            param_types = []
            for param in method.parameters:
                param_type = type_from_node(param.type_annotation, self.symbol_table)
                param_types.append(param_type)

            return_type = VOID_TYPE
            if method.return_type is not None:
                return_type = type_from_node(method.return_type, self.symbol_table)

            method_symbol = FunctionSymbol(
                name=method.name,
                kind=SymbolKind.METHOD,
                type_info=Type(
                    kind=TypeKind.FUNCTION,
                    param_types=tuple(param_types),
                    return_type=return_type,
                ),
                location=method.location,
                param_types=param_types,
                return_type=return_type,
                is_method=True,
                self_param=method.self_param,
            )

            struct.methods[method.name] = method_symbol

    def _error(self, message: str, location: Optional[SourceLocation]) -> None:
        """Record a type error."""
        self.errors.append(TypeError(message, location))

    def _check_type_compatible(
        self, expected: Type, actual: Type, location: Optional[SourceLocation]
    ) -> bool:
        """Check if actual type is compatible with expected type."""
        if expected == actual:
            return True

        # Allow numeric conversions within the same category
        if expected.is_integer() and actual.is_integer():
            return True
        if expected.is_float() and actual.is_float():
            return True

        # Allow reference to value conversion
        if expected.kind == TypeKind.REFERENCE and actual == expected.element_type:
            return True

        # Unknown types are compatible with anything (for error recovery)
        if expected.kind == TypeKind.UNKNOWN or actual.kind == TypeKind.UNKNOWN:
            return True

        self._error(f"Type mismatch: expected {expected}, got {actual}", location)
        return False

    # Visitor methods

    def visit_program(self, node: Program) -> Type:
        for item in node.items:
            item.accept(self)
        return VOID_TYPE

    def visit_function_def(self, node: FunctionDef) -> Type:
        func = self.symbol_table.resolve_function(node.name)
        if func is None:
            return VOID_TYPE

        old_function = self.current_function
        self.current_function = func

        # Enter function scope
        self.symbol_table.enter_scope(node.name)

        # Add parameters to scope
        for i, param in enumerate(node.parameters):
            param_type = func.param_types[i] if i < len(func.param_types) else UNKNOWN_TYPE
            param_symbol = Symbol(
                name=param.name,
                kind=SymbolKind.PARAMETER,
                type_info=param_type,
                location=param.location,
                mutable=param.mutable,
            )
            self.symbol_table.define(param_symbol)

        # Check function body
        node.body.accept(self)

        # Exit function scope
        self.symbol_table.exit_scope()
        self.current_function = old_function

        return VOID_TYPE

    def visit_struct_def(self, node: StructDef) -> Type:
        # Already processed in _collect_declarations
        return VOID_TYPE

    def visit_impl_block(self, node: ImplBlock) -> Type:
        struct = self.symbol_table.resolve_struct(node.target_type)
        if struct is None:
            return VOID_TYPE

        old_struct = self.current_struct
        self.current_struct = struct

        for method in node.methods:
            self._check_method(method, struct)

        self.current_struct = old_struct
        return VOID_TYPE

    def _check_method(self, node: FunctionDef, struct: StructSymbol) -> None:
        """Type check a method."""
        method = struct.methods.get(node.name)
        if method is None:
            return

        old_function = self.current_function
        self.current_function = method

        # Enter method scope
        self.symbol_table.enter_scope(f"{struct.name}::{node.name}")

        # Add self to scope if present
        if method.self_param is not None:
            self_type: Type
            if method.self_param == "self":
                self_type = Type(kind=TypeKind.STRUCT, name=struct.name)
            elif method.self_param == "&self":
                self_type = Type(
                    kind=TypeKind.REFERENCE,
                    element_type=Type(kind=TypeKind.STRUCT, name=struct.name),
                )
            else:  # "&mut self"
                self_type = Type(
                    kind=TypeKind.REFERENCE,
                    element_type=Type(kind=TypeKind.STRUCT, name=struct.name),
                    mutable=True,
                )
            self_symbol = Symbol(
                name="self",
                kind=SymbolKind.VARIABLE,
                type_info=self_type,
                mutable=method.self_param == "&mut self",
            )
            self.symbol_table.define(self_symbol)

        # Add parameters to scope
        for i, param in enumerate(node.parameters):
            param_type = method.param_types[i] if i < len(method.param_types) else UNKNOWN_TYPE
            param_symbol = Symbol(
                name=param.name,
                kind=SymbolKind.PARAMETER,
                type_info=param_type,
                location=param.location,
                mutable=param.mutable,
            )
            self.symbol_table.define(param_symbol)

        # Check method body
        node.body.accept(self)

        # Exit method scope
        self.symbol_table.exit_scope()
        self.current_function = old_function

    def visit_block_expr(self, node: BlockExpr) -> Type:
        for stmt in node.statements:
            stmt.accept(self)

        if node.final_expr is not None:
            return node.final_expr.accept(self)  # type: ignore
        return VOID_TYPE

    def visit_let_statement(self, node: LetStatement) -> Type:
        # Determine the type
        var_type: Type
        if node.type_annotation is not None:
            var_type = type_from_node(node.type_annotation, self.symbol_table)
        elif node.initializer is not None:
            var_type = node.initializer.accept(self)  # type: ignore
        else:
            self._error(
                f"Variable '{node.name}' must have a type annotation or initializer",
                node.location,
            )
            var_type = UNKNOWN_TYPE

        # Check initializer type
        if node.initializer is not None and node.type_annotation is not None:
            init_type = node.initializer.accept(self)  # type: ignore
            self._check_type_compatible(var_type, init_type, node.location)

        # Add to symbol table
        symbol = Symbol(
            name=node.name,
            kind=SymbolKind.VARIABLE,
            type_info=var_type,
            location=node.location,
            mutable=node.mutable,
        )

        if not self.symbol_table.define(symbol):
            self._error(f"Variable '{node.name}' is already defined in this scope", node.location)

        return VOID_TYPE

    def visit_return_statement(self, node: ReturnStatement) -> Type:
        if self.current_function is None:
            self._error("Return statement outside of function", node.location)
            return VOID_TYPE

        expected = self.current_function.return_type or VOID_TYPE

        if node.value is not None:
            actual = node.value.accept(self)  # type: ignore
            self._check_type_compatible(expected, actual, node.location)
        elif expected != VOID_TYPE:
            self._error(f"Expected return value of type {expected}", node.location)

        return VOID_TYPE

    def visit_expression_statement(self, node: ExpressionStatement) -> Type:
        node.expression.accept(self)
        return VOID_TYPE

    def visit_while_statement(self, node: WhileStatement) -> Type:
        cond_type = node.condition.accept(self)  # type: ignore
        self._check_type_compatible(BOOL_TYPE, cond_type, node.condition.location)

        self.symbol_table.enter_scope("while")
        node.body.accept(self)
        self.symbol_table.exit_scope()

        return VOID_TYPE

    def visit_for_statement(self, node: ForStatement) -> Type:
        # For now, assume iterable provides i32 elements
        self.symbol_table.enter_scope("for")

        iter_symbol = Symbol(
            name=node.variable,
            kind=SymbolKind.VARIABLE,
            type_info=I32_TYPE,  # Simplified
            mutable=False,
        )
        self.symbol_table.define(iter_symbol)

        node.body.accept(self)
        self.symbol_table.exit_scope()

        return VOID_TYPE

    def visit_if_expr(self, node: IfExpr) -> Type:
        cond_type = node.condition.accept(self)  # type: ignore
        self._check_type_compatible(BOOL_TYPE, cond_type, node.condition.location)

        then_type = node.then_branch.accept(self)  # type: ignore

        if node.else_branch is not None:
            else_type = node.else_branch.accept(self)  # type: ignore
            # Both branches should have compatible types
            if then_type != else_type and then_type != VOID_TYPE and else_type != VOID_TYPE:
                self._check_type_compatible(then_type, else_type, node.location)
            return then_type
        return VOID_TYPE

    # Expression visitors

    def visit_integer_literal(self, node: IntegerLiteral) -> Type:
        return I32_TYPE  # Default to i32

    def visit_float_literal(self, node: FloatLiteral) -> Type:
        return F64_TYPE  # Default to f64

    def visit_bool_literal(self, node: BoolLiteral) -> Type:
        return BOOL_TYPE

    def visit_string_literal(self, node: StringLiteral) -> Type:
        # Strings are pointers to i8 for now
        return Type(
            kind=TypeKind.POINTER,
            element_type=PRIMITIVE_TYPES["i8"],
        )

    def visit_identifier(self, node: Identifier) -> Type:
        symbol = self.symbol_table.resolve(node.name)
        if symbol is None:
            self._error(f"Undefined variable '{node.name}'", node.location)
            return UNKNOWN_TYPE
        return symbol.type_info or UNKNOWN_TYPE

    def visit_path_expression(self, node: PathExpression) -> Type:
        # Handle Type::method paths (static methods)
        if len(node.segments) >= 2:
            struct = self.symbol_table.resolve_struct(node.segments[0])
            if struct is not None:
                method_name = node.segments[1]
                method = struct.methods.get(method_name)
                if method is not None:
                    return method.type_info or UNKNOWN_TYPE

        self._error(f"Cannot resolve path '{'.'.join(node.segments)}'", node.location)
        return UNKNOWN_TYPE

    def visit_binary_op(self, node: BinaryOp) -> Type:
        left_type = node.left.accept(self)  # type: ignore
        right_type = node.right.accept(self)  # type: ignore

        # Comparison operators return bool
        if node.operator in {"==", "!=", "<", "<=", ">", ">="}:
            self._check_type_compatible(left_type, right_type, node.location)
            return BOOL_TYPE

        # Logical operators require bool operands and return bool
        if node.operator in {"&&", "||"}:
            self._check_type_compatible(BOOL_TYPE, left_type, node.left.location)
            self._check_type_compatible(BOOL_TYPE, right_type, node.right.location)
            return BOOL_TYPE

        # Arithmetic and bitwise operators
        if node.operator in {"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"}:
            if not left_type.is_numeric():
                self._error(f"Operator '{node.operator}' requires numeric operands", node.location)
            self._check_type_compatible(left_type, right_type, node.location)
            return left_type

        return UNKNOWN_TYPE

    def visit_unary_op(self, node: UnaryOp) -> Type:
        operand_type = node.operand.accept(self)  # type: ignore

        if node.operator == "-":
            if not operand_type.is_numeric():
                self._error("Unary minus requires numeric operand", node.location)
            return operand_type

        if node.operator == "!":
            if not operand_type.is_bool():
                self._error("Logical not requires boolean operand", node.location)
            return BOOL_TYPE

        if node.operator == "~":
            if not operand_type.is_integer():
                self._error("Bitwise not requires integer operand", node.location)
            return operand_type

        if node.operator == "&":
            return Type(kind=TypeKind.REFERENCE, element_type=operand_type)

        if node.operator == "&mut":
            return Type(kind=TypeKind.REFERENCE, element_type=operand_type, mutable=True)

        if node.operator == "*":
            if operand_type.kind not in {TypeKind.REFERENCE, TypeKind.POINTER}:
                self._error("Cannot dereference non-reference type", node.location)
                return UNKNOWN_TYPE
            return operand_type.element_type or UNKNOWN_TYPE

        return UNKNOWN_TYPE

    def visit_assignment_expr(self, node: AssignmentExpr) -> Type:
        target_type = node.target.accept(self)  # type: ignore
        value_type = node.value.accept(self)  # type: ignore

        # Check if target is mutable
        if isinstance(node.target, Identifier):
            symbol = self.symbol_table.resolve(node.target.name)
            if symbol is not None and not symbol.mutable:
                self._error(f"Cannot assign to immutable variable '{node.target.name}'", node.location)

        self._check_type_compatible(target_type, value_type, node.location)
        return target_type

    def visit_field_access(self, node: FieldAccess) -> Type:
        obj_type = node.object.accept(self)  # type: ignore

        # Handle reference types
        actual_type = obj_type
        if obj_type.kind == TypeKind.REFERENCE:
            actual_type = obj_type.element_type or UNKNOWN_TYPE

        if actual_type.kind != TypeKind.STRUCT:
            self._error(f"Cannot access field on non-struct type {obj_type}", node.location)
            return UNKNOWN_TYPE

        struct = self.symbol_table.resolve_struct(actual_type.name)
        if struct is None:
            return UNKNOWN_TYPE

        field_type = struct.fields.get(node.field)
        if field_type is None:
            self._error(f"Struct '{actual_type.name}' has no field '{node.field}'", node.location)
            return UNKNOWN_TYPE

        return field_type

    def visit_index_access(self, node: IndexAccess) -> Type:
        obj_type = node.object.accept(self)  # type: ignore
        index_type = node.index.accept(self)  # type: ignore

        if not index_type.is_integer():
            self._error("Array index must be an integer", node.index.location)

        if obj_type.kind != TypeKind.ARRAY:
            self._error(f"Cannot index non-array type {obj_type}", node.location)
            return UNKNOWN_TYPE

        return obj_type.element_type or UNKNOWN_TYPE

    def visit_call_expr(self, node: CallExpr) -> Type:
        callee_type = node.callee.accept(self)  # type: ignore

        if callee_type.kind != TypeKind.FUNCTION:
            # Could be a struct constructor via path expression
            if isinstance(node.callee, PathExpression):
                struct_name = node.callee.segments[0]
                method_name = node.callee.segments[-1]
                struct = self.symbol_table.resolve_struct(struct_name)
                if struct is not None:
                    method = struct.methods.get(method_name)
                    if method is not None:
                        return self._check_function_call(method, node)

            self._error(f"Cannot call non-function type {callee_type}", node.location)
            return UNKNOWN_TYPE

        # Get function symbol for parameter checking
        func: Optional[FunctionSymbol] = None
        if isinstance(node.callee, Identifier):
            func = self.symbol_table.resolve_function(node.callee.name)

        if func is not None:
            return self._check_function_call(func, node)

        return callee_type.return_type or VOID_TYPE

    def _check_function_call(self, func: FunctionSymbol, node: CallExpr) -> Type:
        """Check a function call and return the return type."""
        if len(node.arguments) != len(func.param_types):
            self._error(
                f"Function '{func.name}' expects {len(func.param_types)} arguments, "
                f"got {len(node.arguments)}",
                node.location,
            )
        else:
            for i, (arg, param_type) in enumerate(zip(node.arguments, func.param_types)):
                arg_type = arg.accept(self)  # type: ignore
                self._check_type_compatible(param_type, arg_type, arg.location)

        return func.return_type or VOID_TYPE

    def visit_method_call(self, node: MethodCall) -> Type:
        obj_type = node.object.accept(self)  # type: ignore

        # Handle reference types
        actual_type = obj_type
        if obj_type.kind == TypeKind.REFERENCE:
            actual_type = obj_type.element_type or UNKNOWN_TYPE

        if actual_type.kind != TypeKind.STRUCT:
            self._error(f"Cannot call method on non-struct type {obj_type}", node.location)
            return UNKNOWN_TYPE

        struct = self.symbol_table.resolve_struct(actual_type.name)
        if struct is None:
            return UNKNOWN_TYPE

        method = struct.methods.get(node.method)
        if method is None:
            self._error(
                f"Struct '{actual_type.name}' has no method '{node.method}'",
                node.location,
            )
            return UNKNOWN_TYPE

        # Check arguments
        if len(node.arguments) != len(method.param_types):
            self._error(
                f"Method '{node.method}' expects {len(method.param_types)} arguments, "
                f"got {len(node.arguments)}",
                node.location,
            )
        else:
            for i, (arg, param_type) in enumerate(zip(node.arguments, method.param_types)):
                arg_type = arg.accept(self)  # type: ignore
                self._check_type_compatible(param_type, arg_type, arg.location)

        return method.return_type or VOID_TYPE

    def visit_array_expr(self, node: ArrayExpr) -> Type:
        if node.repeat_value is not None and node.repeat_count is not None:
            elem_type = node.repeat_value.accept(self)  # type: ignore
            return Type(kind=TypeKind.ARRAY, element_type=elem_type, size=node.repeat_count)

        if not node.elements:
            return Type(kind=TypeKind.ARRAY, element_type=UNKNOWN_TYPE, size=0)

        first_type = node.elements[0].accept(self)  # type: ignore
        for elem in node.elements[1:]:
            elem_type = elem.accept(self)  # type: ignore
            self._check_type_compatible(first_type, elem_type, elem.location)

        return Type(kind=TypeKind.ARRAY, element_type=first_type, size=len(node.elements))

    def visit_struct_expr(self, node: StructExpr) -> Type:
        struct = self.symbol_table.resolve_struct(node.struct_name)
        if struct is None:
            self._error(f"Struct '{node.struct_name}' not found", node.location)
            return UNKNOWN_TYPE

        # Check that all fields are initialized
        initialized_fields = set()
        for field_name, value in node.fields:
            if field_name in initialized_fields:
                self._error(f"Field '{field_name}' initialized multiple times", node.location)
                continue
            initialized_fields.add(field_name)

            expected_type = struct.fields.get(field_name)
            if expected_type is None:
                self._error(
                    f"Struct '{node.struct_name}' has no field '{field_name}'",
                    node.location,
                )
                continue

            actual_type = value.accept(self)  # type: ignore
            self._check_type_compatible(expected_type, actual_type, value.location)

        # Check for missing fields
        for field_name in struct.fields:
            if field_name not in initialized_fields:
                self._error(
                    f"Missing field '{field_name}' in struct initialization",
                    node.location,
                )

        return Type(kind=TypeKind.STRUCT, name=node.struct_name)

    def visit_cast_expr(self, node: CastExpr) -> Type:
        source_type = node.expr.accept(self)  # type: ignore
        target_type = type_from_node(node.target_type, self.symbol_table)

        # Allow numeric casts
        if source_type.is_numeric() and target_type.is_numeric():
            return target_type

        # Allow pointer casts (unsafe)
        if source_type.kind == TypeKind.POINTER and target_type.kind == TypeKind.POINTER:
            return target_type

        self._error(f"Cannot cast {source_type} to {target_type}", node.location)
        return target_type


def type_check(program: Program) -> tuple[SymbolTable, list[TypeError]]:
    """Type check a program and return the symbol table and errors."""
    checker = TypeChecker()
    return checker.check(program)
