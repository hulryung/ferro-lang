"""Abstract Syntax Tree node definitions for the Ferro language."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from ferro.compiler.lexer import SourceLocation


# Base classes


@dataclass
class ASTNode(ABC):
    """Base class for all AST nodes."""

    location: Optional[SourceLocation] = field(default=None, compare=False, kw_only=True)

    @abstractmethod
    def accept(self, visitor: "ASTVisitor") -> object:
        """Accept a visitor."""
        pass


@dataclass
class Expression(ASTNode):
    """Base class for all expressions."""

    pass


@dataclass
class Statement(ASTNode):
    """Base class for all statements."""

    pass


@dataclass
class TypeNode(ASTNode):
    """Base class for type annotations."""

    pass


# Type nodes


@dataclass
class PrimitiveType(TypeNode):
    """Primitive type (i32, f64, bool, etc.)."""

    name: str

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_primitive_type(self)


@dataclass
class ArrayType(TypeNode):
    """Fixed-size array type [T; N]."""

    element_type: TypeNode
    size: int

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_array_type(self)


@dataclass
class ReferenceType(TypeNode):
    """Reference type &T or &mut T."""

    inner_type: TypeNode
    mutable: bool = False

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_reference_type(self)


@dataclass
class PointerType(TypeNode):
    """Pointer type *T or *mut T."""

    inner_type: TypeNode
    mutable: bool = False

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_pointer_type(self)


@dataclass
class NamedType(TypeNode):
    """Named type (struct, enum, type alias)."""

    name: str
    type_args: list[TypeNode] = field(default_factory=list)

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_named_type(self)


@dataclass
class FunctionType(TypeNode):
    """Function type fn(T1, T2) -> R."""

    param_types: list[TypeNode]
    return_type: Optional[TypeNode]

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_function_type(self)


@dataclass
class TypeParameter:
    """Generic type parameter (e.g., T in fn foo<T>)."""

    name: str
    bounds: list["NamedType"] = field(default_factory=list)  # Trait bounds
    location: Optional[SourceLocation] = None


# Literal expressions


@dataclass
class IntegerLiteral(Expression):
    """Integer literal (42, 0xFF, 0b1010)."""

    value: int

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_integer_literal(self)


@dataclass
class FloatLiteral(Expression):
    """Floating point literal (3.14, 1e-10)."""

    value: float

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_float_literal(self)


@dataclass
class BoolLiteral(Expression):
    """Boolean literal (true, false)."""

    value: bool

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_bool_literal(self)


@dataclass
class StringLiteral(Expression):
    """String literal ("hello")."""

    value: str

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_string_literal(self)


@dataclass
class CharLiteral(Expression):
    """Character literal ('a')."""

    value: str

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_char_literal(self)


# Identifier and path expressions


@dataclass
class Identifier(Expression):
    """Simple identifier (x, foo)."""

    name: str

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_identifier(self)


@dataclass
class PathExpression(Expression):
    """Path expression (std::io::print, Self::new)."""

    segments: list[str]

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_path_expression(self)


# Operator expressions


@dataclass
class BinaryOp(Expression):
    """Binary operation (a + b, x && y)."""

    operator: str
    left: Expression
    right: Expression

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_binary_op(self)


@dataclass
class UnaryOp(Expression):
    """Unary operation (-x, !b, &x, *ptr)."""

    operator: str
    operand: Expression

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_unary_op(self)


@dataclass
class AssignmentExpr(Expression):
    """Assignment expression (x = 5, arr[i] = v)."""

    target: Expression
    value: Expression
    operator: str = "="  # =, +=, -=, etc.

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_assignment_expr(self)


# Access expressions


@dataclass
class FieldAccess(Expression):
    """Field access (point.x)."""

    object: Expression
    field: str

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_field_access(self)


@dataclass
class IndexAccess(Expression):
    """Index access (arr[i])."""

    object: Expression
    index: Expression

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_index_access(self)


@dataclass
class CallExpr(Expression):
    """Function call (foo(1, 2), obj.method())."""

    callee: Expression
    arguments: list[Expression]

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_call_expr(self)


@dataclass
class MethodCall(Expression):
    """Method call (obj.method(args))."""

    object: Expression
    method: str
    arguments: list[Expression]

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_method_call(self)


# Compound expressions


@dataclass
class ArrayExpr(Expression):
    """Array expression ([1, 2, 3] or [0; 10])."""

    elements: list[Expression]
    repeat_value: Optional[Expression] = None
    repeat_count: Optional[int] = None

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_array_expr(self)


@dataclass
class StructExpr(Expression):
    """Struct instantiation (Point { x: 1, y: 2 })."""

    struct_name: str
    fields: list[tuple[str, Expression]]

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_struct_expr(self)


@dataclass
class RangeExpr(Expression):
    """Range expression (0..10 or 0..=10)."""

    start: Expression
    end: Expression
    inclusive: bool = False

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_range_expr(self)


@dataclass
class IfExpr(Expression):
    """If expression (if cond { ... } else { ... })."""

    condition: Expression
    then_branch: "BlockExpr"
    else_branch: Optional["BlockExpr | IfExpr"] = None

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_if_expr(self)


@dataclass
class BlockExpr(Expression):
    """Block expression ({ stmt; stmt; expr })."""

    statements: list[Statement]
    final_expr: Optional[Expression] = None

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_block_expr(self)


@dataclass
class CastExpr(Expression):
    """Type cast expression (x as i64)."""

    expr: Expression
    target_type: TypeNode

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_cast_expr(self)


@dataclass
class ClosureExpr(Expression):
    """Closure expression (|x, y| x + y or |x: i32| -> i32 { x + 1 })."""

    parameters: list["Parameter"]
    return_type: Optional[TypeNode]
    body: Expression

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_closure_expr(self)


# Pattern types for match expressions


@dataclass
class Pattern(ASTNode):
    """Base class for match patterns."""

    pass


@dataclass
class WildcardPattern(Pattern):
    """Wildcard pattern (_)."""

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_wildcard_pattern(self)


@dataclass
class IdentifierPattern(Pattern):
    """Identifier pattern that binds a variable."""

    name: str

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_identifier_pattern(self)


@dataclass
class LiteralPattern(Pattern):
    """Literal pattern (42, true, etc.)."""

    value: Expression

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_literal_pattern(self)


@dataclass
class EnumPattern(Pattern):
    """Enum variant pattern (Option::Some(x), Color::Red)."""

    enum_name: str
    variant_name: str
    bindings: list["Pattern"] = field(default_factory=list)  # For tuple variants

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_enum_pattern(self)


@dataclass
class MatchArm:
    """A single arm in a match expression."""

    pattern: Pattern
    body: Expression
    location: Optional[SourceLocation] = None


@dataclass
class MatchExpr(Expression):
    """Match expression (match x { ... })."""

    value: Expression
    arms: list[MatchArm]

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_match_expr(self)


# Statements


@dataclass
class LetStatement(Statement):
    """Variable declaration (let x: i32 = 5)."""

    name: str
    type_annotation: Optional[TypeNode]
    initializer: Optional[Expression]
    mutable: bool = False

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_let_statement(self)


@dataclass
class ExpressionStatement(Statement):
    """Expression as statement (foo();)."""

    expression: Expression

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_expression_statement(self)


@dataclass
class ReturnStatement(Statement):
    """Return statement (return expr)."""

    value: Optional[Expression]

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_return_statement(self)


@dataclass
class WhileStatement(Statement):
    """While loop (while cond { ... })."""

    condition: Expression
    body: BlockExpr

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_while_statement(self)


@dataclass
class ForStatement(Statement):
    """For loop (for i in 0..10 { ... })."""

    variable: str
    iterable: Expression
    body: BlockExpr

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_for_statement(self)


# Top-level items


@dataclass
class Parameter:
    """Function parameter."""

    name: str
    type_annotation: Optional[TypeNode]  # Optional for closure params with type inference
    mutable: bool = False
    location: Optional[SourceLocation] = None


@dataclass
class FunctionDef(ASTNode):
    """Function definition."""

    name: str
    parameters: list[Parameter]
    return_type: Optional[TypeNode]
    body: BlockExpr
    type_parameters: list[TypeParameter] = field(default_factory=list)
    is_public: bool = False
    is_method: bool = False
    self_param: Optional[str] = None  # None, "self", "&self", "&mut self"

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_function_def(self)


@dataclass
class ExternFunctionDecl(ASTNode):
    """External function declaration (no body)."""

    name: str
    parameters: list[Parameter]
    return_type: Optional[TypeNode]
    is_public: bool = False
    link_name: Optional[str] = None  # Optional C name for linking

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_extern_function_decl(self)


@dataclass
class StructField:
    """Struct field."""

    name: str
    type_annotation: TypeNode
    is_public: bool = False
    location: Optional[SourceLocation] = None


@dataclass
class StructDef(ASTNode):
    """Struct definition."""

    name: str
    fields: list[StructField]
    type_parameters: list[TypeParameter] = field(default_factory=list)
    is_public: bool = False

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_struct_def(self)


@dataclass
class EnumVariant:
    """Enum variant."""

    name: str
    fields: list[TypeNode] = field(default_factory=list)  # For tuple variants like Some(T)
    location: Optional[SourceLocation] = None


@dataclass
class EnumDef(ASTNode):
    """Enum definition."""

    name: str
    variants: list[EnumVariant]
    is_public: bool = False

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_enum_def(self)


@dataclass
class TraitMethodSig:
    """Method signature in a trait definition (no body)."""

    name: str
    parameters: list[Parameter]
    return_type: Optional[TypeNode]
    self_param: Optional[str] = None  # None, "self", "&self", "&mut self"
    type_parameters: list[TypeParameter] = field(default_factory=list)
    location: Optional[SourceLocation] = None


@dataclass
class TraitDef(ASTNode):
    """Trait definition."""

    name: str
    methods: list[TraitMethodSig]
    type_parameters: list[TypeParameter] = field(default_factory=list)
    is_public: bool = False

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_trait_def(self)


@dataclass
class ImplBlock(ASTNode):
    """Implementation block (impl Type { ... })."""

    target_type: str
    trait_name: Optional[str]
    methods: list[FunctionDef]

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_impl_block(self)


@dataclass
class UseItem:
    """A single item in a use statement."""

    name: str
    alias: Optional[str] = None  # For `use foo::bar as baz`
    location: Optional[SourceLocation] = None


@dataclass
class UseStatement(ASTNode):
    """Use statement for importing items (use foo::bar, use foo::{A, B})."""

    path: list[str]  # The module path (e.g., ["std", "io"])
    items: list[UseItem]  # Items to import (empty means import the last path segment)
    is_glob: bool = False  # For `use foo::*`

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_use_statement(self)


@dataclass
class ModuleDef(ASTNode):
    """Module definition (mod foo { ... } or mod foo;)."""

    name: str
    items: Optional[list[ASTNode]] = None  # None for external module declarations (mod foo;)
    is_public: bool = False

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_module_def(self)


@dataclass
class Program(ASTNode):
    """Root node of the AST."""

    items: list[ASTNode]

    def accept(self, visitor: "ASTVisitor") -> object:
        return visitor.visit_program(self)


# Visitor interface


class ASTVisitor(ABC):
    """Visitor interface for AST traversal."""

    # Types
    def visit_primitive_type(self, node: PrimitiveType) -> object:
        return None

    def visit_array_type(self, node: ArrayType) -> object:
        return None

    def visit_reference_type(self, node: ReferenceType) -> object:
        return None

    def visit_pointer_type(self, node: PointerType) -> object:
        return None

    def visit_named_type(self, node: NamedType) -> object:
        return None

    def visit_function_type(self, node: FunctionType) -> object:
        return None

    # Literals
    def visit_integer_literal(self, node: IntegerLiteral) -> object:
        return None

    def visit_float_literal(self, node: FloatLiteral) -> object:
        return None

    def visit_bool_literal(self, node: BoolLiteral) -> object:
        return None

    def visit_string_literal(self, node: StringLiteral) -> object:
        return None

    def visit_char_literal(self, node: CharLiteral) -> object:
        return None

    # Identifiers
    def visit_identifier(self, node: Identifier) -> object:
        return None

    def visit_path_expression(self, node: PathExpression) -> object:
        return None

    # Operators
    def visit_binary_op(self, node: BinaryOp) -> object:
        return None

    def visit_unary_op(self, node: UnaryOp) -> object:
        return None

    def visit_assignment_expr(self, node: AssignmentExpr) -> object:
        return None

    # Access
    def visit_field_access(self, node: FieldAccess) -> object:
        return None

    def visit_index_access(self, node: IndexAccess) -> object:
        return None

    def visit_call_expr(self, node: CallExpr) -> object:
        return None

    def visit_method_call(self, node: MethodCall) -> object:
        return None

    # Compound expressions
    def visit_array_expr(self, node: ArrayExpr) -> object:
        return None

    def visit_struct_expr(self, node: StructExpr) -> object:
        return None

    def visit_range_expr(self, node: RangeExpr) -> object:
        return None

    def visit_if_expr(self, node: IfExpr) -> object:
        return None

    def visit_block_expr(self, node: BlockExpr) -> object:
        return None

    def visit_cast_expr(self, node: CastExpr) -> object:
        return None

    def visit_closure_expr(self, node: "ClosureExpr") -> object:
        return None

    def visit_match_expr(self, node: "MatchExpr") -> object:
        return None

    # Patterns
    def visit_wildcard_pattern(self, node: "WildcardPattern") -> object:
        return None

    def visit_identifier_pattern(self, node: "IdentifierPattern") -> object:
        return None

    def visit_literal_pattern(self, node: "LiteralPattern") -> object:
        return None

    def visit_enum_pattern(self, node: "EnumPattern") -> object:
        return None

    # Statements
    def visit_let_statement(self, node: LetStatement) -> object:
        return None

    def visit_expression_statement(self, node: ExpressionStatement) -> object:
        return None

    def visit_return_statement(self, node: ReturnStatement) -> object:
        return None

    def visit_while_statement(self, node: WhileStatement) -> object:
        return None

    def visit_for_statement(self, node: ForStatement) -> object:
        return None

    # Top-level
    def visit_function_def(self, node: FunctionDef) -> object:
        return None

    def visit_extern_function_decl(self, node: "ExternFunctionDecl") -> object:
        return None

    def visit_struct_def(self, node: StructDef) -> object:
        return None

    def visit_enum_def(self, node: "EnumDef") -> object:
        return None

    def visit_trait_def(self, node: "TraitDef") -> object:
        return None

    def visit_impl_block(self, node: ImplBlock) -> object:
        return None

    def visit_use_statement(self, node: "UseStatement") -> object:
        return None

    def visit_module_def(self, node: "ModuleDef") -> object:
        return None

    def visit_program(self, node: Program) -> object:
        return None
