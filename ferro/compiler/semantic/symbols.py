"""Symbol table for the Ferro compiler."""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from ferro.compiler.ast import TypeNode
from ferro.compiler.lexer import SourceLocation


class SymbolKind(Enum):
    """Kind of symbol in the symbol table."""

    VARIABLE = auto()
    FUNCTION = auto()
    PARAMETER = auto()
    STRUCT = auto()
    STRUCT_FIELD = auto()
    METHOD = auto()
    ENUM = auto()
    ENUM_VARIANT = auto()
    TRAIT = auto()
    MODULE = auto()


@dataclass
class Symbol:
    """A symbol in the symbol table."""

    name: str
    kind: SymbolKind
    type_info: Optional["Type"]
    location: Optional[SourceLocation] = None
    mutable: bool = False
    is_public: bool = False


@dataclass
class FunctionSymbol(Symbol):
    """A function symbol with parameter and return type info."""

    param_types: list["Type"] = field(default_factory=list)
    return_type: Optional["Type"] = None
    is_method: bool = False
    self_param: Optional[str] = None  # None, "self", "&self", "&mut self"
    type_parameters: list[str] = field(default_factory=list)  # Generic type params


@dataclass
class StructSymbol(Symbol):
    """A struct symbol with field info."""

    fields: dict[str, "Type"] = field(default_factory=dict)
    methods: dict[str, FunctionSymbol] = field(default_factory=dict)
    type_parameters: list[str] = field(default_factory=list)  # Generic type params


@dataclass
class EnumVariantSymbol:
    """An enum variant symbol."""

    name: str
    fields: list["Type"] = field(default_factory=list)  # For tuple variants
    index: int = 0  # Discriminant value
    location: Optional[SourceLocation] = None


@dataclass
class EnumSymbol(Symbol):
    """An enum symbol with variant info."""

    variants: dict[str, EnumVariantSymbol] = field(default_factory=dict)
    methods: dict[str, FunctionSymbol] = field(default_factory=dict)


@dataclass
class TraitMethodSymbol:
    """A method signature in a trait definition."""

    name: str
    param_types: list["Type"] = field(default_factory=list)
    return_type: Optional["Type"] = None
    self_param: Optional[str] = None  # None, "self", "&self", "&mut self"
    type_parameters: list[str] = field(default_factory=list)
    location: Optional[SourceLocation] = None


@dataclass
class TraitSymbol(Symbol):
    """A trait symbol with method signatures."""

    methods: dict[str, TraitMethodSymbol] = field(default_factory=dict)
    type_parameters: list[str] = field(default_factory=list)


@dataclass
class ModuleSymbol(Symbol):
    """A module symbol containing its own scope of declarations."""

    # Fully qualified module path (e.g., ["std", "io"])
    path: list[str] = field(default_factory=list)
    # Child modules
    submodules: dict[str, "ModuleSymbol"] = field(default_factory=dict)
    # Items in this module (functions, structs, enums, traits)
    items: dict[str, Symbol] = field(default_factory=dict)
    is_external: bool = False  # True for `mod foo;` (external file)


class Scope:
    """A scope in the symbol table."""

    def __init__(self, parent: Optional["Scope"] = None, name: str = "") -> None:
        self.parent = parent
        self.name = name
        self.symbols: dict[str, Symbol] = {}

    def define(self, symbol: Symbol) -> bool:
        """Define a symbol in this scope. Returns False if already defined."""
        if symbol.name in self.symbols:
            return False
        self.symbols[symbol.name] = symbol
        return True

    def lookup(self, name: str) -> Optional[Symbol]:
        """Look up a symbol in this scope only."""
        return self.symbols.get(name)

    def resolve(self, name: str) -> Optional[Symbol]:
        """Resolve a symbol, checking parent scopes."""
        symbol = self.lookup(name)
        if symbol is not None:
            return symbol
        if self.parent is not None:
            return self.parent.resolve(name)
        return None


class SymbolTable:
    """Symbol table for semantic analysis."""

    def __init__(self) -> None:
        self.global_scope = Scope(name="global")
        self.current_scope = self.global_scope
        self._scope_stack: list[Scope] = [self.global_scope]

    def enter_scope(self, name: str = "") -> Scope:
        """Enter a new scope."""
        new_scope = Scope(parent=self.current_scope, name=name)
        self._scope_stack.append(new_scope)
        self.current_scope = new_scope
        return new_scope

    def exit_scope(self) -> Scope:
        """Exit the current scope and return to parent."""
        if len(self._scope_stack) > 1:
            old_scope = self._scope_stack.pop()
            self.current_scope = self._scope_stack[-1]
            return old_scope
        return self.current_scope

    def define(self, symbol: Symbol) -> bool:
        """Define a symbol in the current scope."""
        return self.current_scope.define(symbol)

    def lookup(self, name: str) -> Optional[Symbol]:
        """Look up a symbol in the current scope only."""
        return self.current_scope.lookup(name)

    def resolve(self, name: str) -> Optional[Symbol]:
        """Resolve a symbol, checking all parent scopes."""
        return self.current_scope.resolve(name)

    def resolve_struct(self, name: str) -> Optional[StructSymbol]:
        """Resolve a struct symbol."""
        symbol = self.global_scope.lookup(name)
        if symbol is not None and isinstance(symbol, StructSymbol):
            return symbol
        return None

    def resolve_enum(self, name: str) -> Optional["EnumSymbol"]:
        """Resolve an enum symbol."""
        symbol = self.global_scope.lookup(name)
        if symbol is not None and isinstance(symbol, EnumSymbol):
            return symbol
        return None

    def resolve_function(self, name: str) -> Optional[FunctionSymbol]:
        """Resolve a function symbol."""
        symbol = self.resolve(name)
        if symbol is not None and isinstance(symbol, FunctionSymbol):
            return symbol
        return None

    def resolve_trait(self, name: str) -> Optional["TraitSymbol"]:
        """Resolve a trait symbol."""
        symbol = self.global_scope.lookup(name)
        if symbol is not None and isinstance(symbol, TraitSymbol):
            return symbol
        return None


# Type representation


class TypeKind(Enum):
    """Kind of type."""

    PRIMITIVE = auto()
    ARRAY = auto()
    REFERENCE = auto()
    POINTER = auto()
    STRUCT = auto()
    ENUM = auto()
    FUNCTION = auto()
    RANGE = auto()
    VOID = auto()
    UNKNOWN = auto()
    TYPE_PARAM = auto()  # Generic type parameter (e.g., T in fn foo<T>)
    TRAIT = auto()  # Trait type


@dataclass(frozen=True)
class Type:
    """Type representation for semantic analysis."""

    kind: TypeKind
    name: str = ""
    element_type: Optional["Type"] = None  # For arrays, references, pointers
    size: int = 0  # For arrays
    mutable: bool = False  # For references and pointers
    param_types: tuple["Type", ...] = ()  # For functions
    return_type: Optional["Type"] = None  # For functions

    def __str__(self) -> str:
        if self.kind == TypeKind.PRIMITIVE:
            return self.name
        elif self.kind == TypeKind.ARRAY:
            return f"[{self.element_type}; {self.size}]"
        elif self.kind == TypeKind.REFERENCE:
            mut = "mut " if self.mutable else ""
            return f"&{mut}{self.element_type}"
        elif self.kind == TypeKind.POINTER:
            mut = "mut " if self.mutable else ""
            return f"*{mut}{self.element_type}"
        elif self.kind == TypeKind.STRUCT:
            return self.name
        elif self.kind == TypeKind.ENUM:
            return self.name
        elif self.kind == TypeKind.FUNCTION:
            params = ", ".join(str(p) for p in self.param_types)
            ret = f" -> {self.return_type}" if self.return_type else ""
            return f"fn({params}){ret}"
        elif self.kind == TypeKind.RANGE:
            return f"Range<{self.element_type}>"
        elif self.kind == TypeKind.VOID:
            return "()"
        else:
            return "unknown"

    def is_numeric(self) -> bool:
        """Check if this is a numeric type."""
        return self.kind == TypeKind.PRIMITIVE and self.name in {
            "i8",
            "i16",
            "i32",
            "i64",
            "u8",
            "u16",
            "u32",
            "u64",
            "f32",
            "f64",
        }

    def is_integer(self) -> bool:
        """Check if this is an integer type."""
        return self.kind == TypeKind.PRIMITIVE and self.name in {
            "i8",
            "i16",
            "i32",
            "i64",
            "u8",
            "u16",
            "u32",
            "u64",
        }

    def is_signed(self) -> bool:
        """Check if this is a signed integer type."""
        return self.kind == TypeKind.PRIMITIVE and self.name in {
            "i8",
            "i16",
            "i32",
            "i64",
        }

    def is_float(self) -> bool:
        """Check if this is a floating-point type."""
        return self.kind == TypeKind.PRIMITIVE and self.name in {"f32", "f64"}

    def is_bool(self) -> bool:
        """Check if this is a boolean type."""
        return self.kind == TypeKind.PRIMITIVE and self.name == "bool"


# Predefined types
VOID_TYPE = Type(kind=TypeKind.VOID)
BOOL_TYPE = Type(kind=TypeKind.PRIMITIVE, name="bool")
CHAR_TYPE = Type(kind=TypeKind.PRIMITIVE, name="char")
I8_TYPE = Type(kind=TypeKind.PRIMITIVE, name="i8")
I16_TYPE = Type(kind=TypeKind.PRIMITIVE, name="i16")
I32_TYPE = Type(kind=TypeKind.PRIMITIVE, name="i32")
I64_TYPE = Type(kind=TypeKind.PRIMITIVE, name="i64")
U8_TYPE = Type(kind=TypeKind.PRIMITIVE, name="u8")
U16_TYPE = Type(kind=TypeKind.PRIMITIVE, name="u16")
U32_TYPE = Type(kind=TypeKind.PRIMITIVE, name="u32")
U64_TYPE = Type(kind=TypeKind.PRIMITIVE, name="u64")
F32_TYPE = Type(kind=TypeKind.PRIMITIVE, name="f32")
F64_TYPE = Type(kind=TypeKind.PRIMITIVE, name="f64")
UNKNOWN_TYPE = Type(kind=TypeKind.UNKNOWN)

PRIMITIVE_TYPES: dict[str, Type] = {
    "bool": BOOL_TYPE,
    "char": CHAR_TYPE,
    "i8": I8_TYPE,
    "i16": I16_TYPE,
    "i32": I32_TYPE,
    "i64": I64_TYPE,
    "u8": U8_TYPE,
    "u16": U16_TYPE,
    "u32": U32_TYPE,
    "u64": U64_TYPE,
    "f32": F32_TYPE,
    "f64": F64_TYPE,
}


def type_from_node(node: TypeNode, symbol_table: SymbolTable) -> Type:
    """Convert a TypeNode AST to a Type."""
    from ferro.compiler.ast import (
        ArrayType,
        NamedType,
        PointerType,
        PrimitiveType,
        ReferenceType,
    )

    if isinstance(node, PrimitiveType):
        return PRIMITIVE_TYPES.get(node.name, UNKNOWN_TYPE)
    elif isinstance(node, ArrayType):
        element_type = type_from_node(node.element_type, symbol_table)
        return Type(
            kind=TypeKind.ARRAY,
            element_type=element_type,
            size=node.size,
        )
    elif isinstance(node, ReferenceType):
        inner_type = type_from_node(node.inner_type, symbol_table)
        return Type(
            kind=TypeKind.REFERENCE,
            element_type=inner_type,
            mutable=node.mutable,
        )
    elif isinstance(node, PointerType):
        inner_type = type_from_node(node.inner_type, symbol_table)
        return Type(
            kind=TypeKind.POINTER,
            element_type=inner_type,
            mutable=node.mutable,
        )
    elif isinstance(node, NamedType):
        # Check for type parameters first (in current scope)
        type_param = symbol_table.resolve(node.name)
        if type_param is not None and type_param.type_info is not None:
            if type_param.type_info.kind == TypeKind.TYPE_PARAM:
                return type_param.type_info
        # Check for struct
        struct = symbol_table.resolve_struct(node.name)
        if struct is not None:
            return Type(kind=TypeKind.STRUCT, name=node.name)
        # Check for enum
        enum = symbol_table.resolve_enum(node.name)
        if enum is not None:
            return Type(kind=TypeKind.ENUM, name=node.name)
        # Could be a type alias - for now return unknown
        return UNKNOWN_TYPE
    else:
        return UNKNOWN_TYPE
