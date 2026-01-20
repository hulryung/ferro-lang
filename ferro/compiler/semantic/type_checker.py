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
    ClosureExpr,
    EnumDef,
    EnumPattern,
    ExpressionStatement,
    ExternFunctionDecl,
    FieldAccess,
    FloatLiteral,
    ForStatement,
    FunctionDef,
    Identifier,
    IdentifierPattern,
    IfExpr,
    ImplBlock,
    IndexAccess,
    IntegerLiteral,
    LetStatement,
    LiteralPattern,
    MatchExpr,
    MethodCall,
    ModuleDef,
    PathExpression,
    Program,
    RangeExpr,
    ReturnStatement,
    StringLiteral,
    StructDef,
    StructExpr,
    TraitDef,
    UnaryOp,
    UseStatement,
    WhileStatement,
    WildcardPattern,
)
from ferro.compiler.lexer import SourceLocation

from .symbols import (
    BOOL_TYPE,
    F64_TYPE,
    I32_TYPE,
    PRIMITIVE_TYPES,
    UNKNOWN_TYPE,
    VOID_TYPE,
    EnumSymbol,
    EnumVariantSymbol,
    FunctionSymbol,
    ModuleSymbol,
    Scope,
    StructSymbol,
    Symbol,
    SymbolKind,
    SymbolTable,
    TraitMethodSymbol,
    TraitSymbol,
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
        """Collect top-level declarations (structs, enums, traits, functions, impl blocks, modules)."""
        for item in program.items:
            if isinstance(item, StructDef):
                self._declare_struct(item)
            elif isinstance(item, EnumDef):
                self._declare_enum(item)
            elif isinstance(item, TraitDef):
                self._declare_trait(item)
            elif isinstance(item, FunctionDef):
                self._declare_function(item)
            elif isinstance(item, ExternFunctionDecl):
                self._declare_extern_function(item)
            elif isinstance(item, ModuleDef):
                self._declare_module(item)
            elif isinstance(item, UseStatement):
                self._process_use_statement(item)

        # Process impl blocks after structs/enums/traits are declared
        for item in program.items:
            if isinstance(item, ImplBlock):
                self._process_impl_block(item)

    def _declare_struct(self, node: StructDef) -> None:
        """Declare a struct in the symbol table."""
        # Extract type parameter names
        type_param_names = [tp.name for tp in node.type_parameters]

        # Enter a temporary scope to register type parameters for field type resolution
        if type_param_names:
            self.symbol_table.enter_scope("type_params")
            for tp in node.type_parameters:
                type_param_type = Type(kind=TypeKind.TYPE_PARAM, name=tp.name)
                symbol = Symbol(
                    name=tp.name,
                    kind=SymbolKind.VARIABLE,
                    type_info=type_param_type,
                    location=tp.location,
                )
                self.symbol_table.define(symbol)

        fields: dict[str, Type] = {}
        for field_def in node.fields:
            field_type = type_from_node(field_def.type_annotation, self.symbol_table)
            fields[field_def.name] = field_type

        # Exit the temporary scope
        if type_param_names:
            self.symbol_table.exit_scope()

        struct_symbol = StructSymbol(
            name=node.name,
            kind=SymbolKind.STRUCT,
            type_info=Type(kind=TypeKind.STRUCT, name=node.name),
            location=node.location,
            fields=fields,
            type_parameters=type_param_names,
        )

        if not self.symbol_table.define(struct_symbol):
            self._error(f"Struct '{node.name}' is already defined", node.location)

    def _declare_enum(self, node: EnumDef) -> None:
        """Declare an enum in the symbol table."""
        variants: dict[str, EnumVariantSymbol] = {}
        for i, variant in enumerate(node.variants):
            field_types = [type_from_node(t, self.symbol_table) for t in variant.fields]
            variants[variant.name] = EnumVariantSymbol(
                name=variant.name,
                fields=field_types,
                index=i,
                location=variant.location,
            )

        enum_symbol = EnumSymbol(
            name=node.name,
            kind=SymbolKind.ENUM,
            type_info=Type(kind=TypeKind.ENUM, name=node.name),
            location=node.location,
            variants=variants,
        )

        if not self.symbol_table.define(enum_symbol):
            self._error(f"Enum '{node.name}' is already defined", node.location)

    def _declare_trait(self, node: TraitDef) -> None:
        """Declare a trait in the symbol table."""
        # Extract type parameter names
        type_param_names = [tp.name for tp in node.type_parameters]

        # Enter a temporary scope to register type parameters for method type resolution
        if type_param_names:
            self.symbol_table.enter_scope("type_params")
            for tp in node.type_parameters:
                type_param_type = Type(kind=TypeKind.TYPE_PARAM, name=tp.name)
                symbol = Symbol(
                    name=tp.name,
                    kind=SymbolKind.VARIABLE,
                    type_info=type_param_type,
                    location=tp.location,
                )
                self.symbol_table.define(symbol)

        methods: dict[str, TraitMethodSymbol] = {}
        for method_sig in node.methods:
            # Process method type parameters
            method_type_param_names = [tp.name for tp in method_sig.type_parameters]
            if method_type_param_names:
                self.symbol_table.enter_scope("method_type_params")
                for tp in method_sig.type_parameters:
                    type_param_type = Type(kind=TypeKind.TYPE_PARAM, name=tp.name)
                    symbol = Symbol(
                        name=tp.name,
                        kind=SymbolKind.VARIABLE,
                        type_info=type_param_type,
                        location=tp.location,
                    )
                    self.symbol_table.define(symbol)

            param_types = [
                type_from_node(param.type_annotation, self.symbol_table)
                for param in method_sig.parameters
            ]
            return_type = (
                type_from_node(method_sig.return_type, self.symbol_table)
                if method_sig.return_type
                else VOID_TYPE
            )

            if method_type_param_names:
                self.symbol_table.exit_scope()

            methods[method_sig.name] = TraitMethodSymbol(
                name=method_sig.name,
                param_types=param_types,
                return_type=return_type,
                self_param=method_sig.self_param,
                type_parameters=method_type_param_names,
                location=method_sig.location,
            )

        # Exit the trait type params scope
        if type_param_names:
            self.symbol_table.exit_scope()

        trait_symbol = TraitSymbol(
            name=node.name,
            kind=SymbolKind.TRAIT,
            type_info=Type(kind=TypeKind.TRAIT, name=node.name),
            location=node.location,
            methods=methods,
            type_parameters=type_param_names,
        )

        if not self.symbol_table.define(trait_symbol):
            self._error(f"Trait '{node.name}' is already defined", node.location)

    def _declare_module(self, node: ModuleDef) -> None:
        """Declare a module in the symbol table."""
        module_symbol = ModuleSymbol(
            name=node.name,
            kind=SymbolKind.MODULE,
            type_info=None,  # Modules don't have a type
            location=node.location,
            path=[node.name],
            is_external=node.items is None,
            is_public=node.is_public,
        )

        if not self.symbol_table.define(module_symbol):
            self._error(f"Module '{node.name}' is already defined", node.location)
            return

        # If this is an inline module with items, process them
        if node.items is not None:
            # Enter a new scope for the module
            self.symbol_table.enter_scope(f"module_{node.name}")

            # Recursively collect declarations in the module
            for item in node.items:
                if isinstance(item, StructDef):
                    self._declare_struct(item)
                elif isinstance(item, EnumDef):
                    self._declare_enum(item)
                elif isinstance(item, TraitDef):
                    self._declare_trait(item)
                elif isinstance(item, FunctionDef):
                    self._declare_function(item)
                elif isinstance(item, ModuleDef):
                    self._declare_module(item)
                elif isinstance(item, UseStatement):
                    self._process_use_statement(item)

            # Process impl blocks after type declarations
            for item in node.items:
                if isinstance(item, ImplBlock):
                    self._process_impl_block(item)

            self.symbol_table.exit_scope()

    def _process_use_statement(self, node: UseStatement) -> None:
        """Process a use statement to import items into the current scope."""
        # For now, we just validate the use statement syntax
        # Full import resolution requires a module resolver
        if node.is_glob:
            # Glob import: use foo::*
            pass  # Would import all public items from the module
        elif node.items:
            # Named imports: use foo::{A, B} or use foo::bar
            for item in node.items:
                # Record the alias or the original name as an import
                imported_name = item.alias if item.alias else item.name
                # In a full implementation, we would resolve the path and bind the symbol
                # For now, we just validate that the import is syntactically valid
                _ = imported_name  # Placeholder

    def _declare_function(self, node: FunctionDef) -> None:
        """Declare a function in the symbol table."""
        # Extract type parameter names
        type_param_names = [tp.name for tp in node.type_parameters]

        # Enter a temporary scope to register type parameters for type resolution
        if type_param_names:
            self.symbol_table.enter_scope("type_params")
            for tp in node.type_parameters:
                type_param_type = Type(kind=TypeKind.TYPE_PARAM, name=tp.name)
                symbol = Symbol(
                    name=tp.name,
                    kind=SymbolKind.VARIABLE,  # Reuse VARIABLE for type params
                    type_info=type_param_type,
                    location=tp.location,
                )
                self.symbol_table.define(symbol)

        param_types = []
        for param in node.parameters:
            param_type = type_from_node(param.type_annotation, self.symbol_table)
            param_types.append(param_type)

        return_type = VOID_TYPE
        if node.return_type is not None:
            return_type = type_from_node(node.return_type, self.symbol_table)

        # Exit the temporary scope
        if type_param_names:
            self.symbol_table.exit_scope()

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
            type_parameters=type_param_names,
        )

        if not self.symbol_table.define(func_symbol):
            self._error(f"Function '{node.name}' is already defined", node.location)

    def _declare_extern_function(self, node: ExternFunctionDecl) -> None:
        """Declare an extern function in the symbol table."""
        param_types = []
        for param in node.parameters:
            if param.type_annotation is not None:
                param_type = type_from_node(param.type_annotation, self.symbol_table)
            else:
                param_type = UNKNOWN_TYPE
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
            is_public=node.is_public,
        )

        if not self.symbol_table.define(func_symbol):
            self._error(f"Function '{node.name}' is already defined", node.location)

    def _process_impl_block(self, node: ImplBlock) -> None:
        """Process an impl block and add methods to the struct."""
        struct = self.symbol_table.resolve_struct(node.target_type)
        if struct is None:
            self._error(f"Struct '{node.target_type}' not found", node.location)
            return

        # If implementing a trait, validate against the trait definition
        trait = None
        if node.trait_name is not None:
            trait = self.symbol_table.resolve_trait(node.trait_name)
            if trait is None:
                self._error(f"Trait '{node.trait_name}' not found", node.location)
                return

        implemented_methods: set[str] = set()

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

            # Validate method signature against trait if implementing a trait
            if trait is not None:
                if method.name in trait.methods:
                    trait_method = trait.methods[method.name]
                    self._validate_trait_method(
                        method_symbol, trait_method, node.trait_name, method.location
                    )
                    implemented_methods.add(method.name)
                else:
                    self._error(
                        f"Method '{method.name}' is not declared in trait '{node.trait_name}'",
                        method.location,
                    )

            struct.methods[method.name] = method_symbol

        # Check that all trait methods are implemented
        if trait is not None:
            for method_name in trait.methods:
                if method_name not in implemented_methods:
                    self._error(
                        f"Missing implementation of method '{method_name}' from trait '{node.trait_name}'",
                        node.location,
                    )

    def _validate_trait_method(
        self,
        impl_method: FunctionSymbol,
        trait_method: TraitMethodSymbol,
        trait_name: str,
        location: Optional[SourceLocation],
    ) -> None:
        """Validate that an impl method matches the trait method signature."""
        # Check self_param
        if impl_method.self_param != trait_method.self_param:
            expected = trait_method.self_param or "no self"
            actual = impl_method.self_param or "no self"
            self._error(
                f"Method '{impl_method.name}' has wrong receiver: expected '{expected}', got '{actual}'",
                location,
            )

        # Check parameter count
        if len(impl_method.param_types) != len(trait_method.param_types):
            self._error(
                f"Method '{impl_method.name}' has wrong number of parameters: "
                f"expected {len(trait_method.param_types)}, got {len(impl_method.param_types)}",
                location,
            )
        else:
            # Check parameter types (allowing type parameter compatibility)
            for i, (impl_type, trait_type) in enumerate(
                zip(impl_method.param_types, trait_method.param_types)
            ):
                if trait_type.kind != TypeKind.TYPE_PARAM and impl_type != trait_type:
                    self._error(
                        f"Method '{impl_method.name}' parameter {i + 1} has wrong type: "
                        f"expected '{trait_type}', got '{impl_type}'",
                        location,
                    )

        # Check return type (allowing type parameter compatibility)
        if trait_method.return_type is not None:
            if trait_method.return_type.kind != TypeKind.TYPE_PARAM:
                if impl_method.return_type != trait_method.return_type:
                    self._error(
                        f"Method '{impl_method.name}' has wrong return type: "
                        f"expected '{trait_method.return_type}', got '{impl_method.return_type}'",
                        location,
                    )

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

        # Type parameters are compatible with any type (checked at instantiation)
        if expected.kind == TypeKind.TYPE_PARAM or actual.kind == TypeKind.TYPE_PARAM:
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

        # Register type parameters in the scope
        for tp in node.type_parameters:
            type_param_type = Type(kind=TypeKind.TYPE_PARAM, name=tp.name)
            symbol = Symbol(
                name=tp.name,
                kind=SymbolKind.VARIABLE,  # Reuse VARIABLE for type params
                type_info=type_param_type,
                location=tp.location,
            )
            self.symbol_table.define(symbol)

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

    def visit_extern_function_decl(self, node: ExternFunctionDecl) -> Type:
        """Visit an extern function declaration."""
        # Already processed in _collect_declarations, nothing to do
        return VOID_TYPE

    def visit_struct_def(self, node: StructDef) -> Type:
        # Already processed in _collect_declarations
        return VOID_TYPE

    def visit_enum_def(self, node: EnumDef) -> Type:
        # Already processed in _collect_declarations
        return VOID_TYPE

    def visit_trait_def(self, node: TraitDef) -> Type:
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

    def visit_module_def(self, node: ModuleDef) -> Type:
        """Visit a module definition."""
        # The module has already been declared in _collect_declarations
        # Now we just need to visit the items if it's an inline module
        if node.items is not None:
            # Enter the module scope
            self.symbol_table.enter_scope(f"module_{node.name}")

            # Visit all items in the module
            for item in node.items:
                item.accept(self)

            self.symbol_table.exit_scope()

        return VOID_TYPE

    def visit_use_statement(self, node: UseStatement) -> Type:
        """Visit a use statement."""
        # Use statements are already processed in _collect_declarations
        # In a full implementation, we would verify the imports resolve correctly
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

    def visit_match_expr(self, node: MatchExpr) -> Type:
        # Type check the scrutinee (value being matched)
        scrutinee_type = node.value.accept(self)  # type: ignore

        result_type: Optional[Type] = None

        for arm in node.arms:
            # Enter a new scope for pattern bindings
            self.symbol_table.enter_scope("match_arm")

            # Check the pattern and get any bindings
            self._check_pattern(arm.pattern, scrutinee_type)

            # Type check the arm body
            body_type = arm.body.accept(self)  # type: ignore

            # All arms should have compatible result types
            if result_type is None:
                result_type = body_type
            elif result_type != body_type and result_type != VOID_TYPE and body_type != VOID_TYPE:
                self._check_type_compatible(result_type, body_type, arm.location)

            self.symbol_table.exit_scope()

        return result_type or VOID_TYPE

    def _check_pattern(self, pattern: "Pattern", expected_type: Type) -> None:
        """Check a pattern and add any bindings to the current scope."""
        from ferro.compiler.ast import Pattern

        if isinstance(pattern, WildcardPattern):
            # Wildcard matches anything
            pass
        elif isinstance(pattern, IdentifierPattern):
            # Bind the identifier to the expected type
            symbol = Symbol(
                name=pattern.name,
                kind=SymbolKind.VARIABLE,
                type_info=expected_type,
                location=pattern.location,
            )
            self.symbol_table.define(symbol)
        elif isinstance(pattern, LiteralPattern):
            # Type check the literal
            literal_type = pattern.value.accept(self)  # type: ignore
            # For now, allow matching integers against enum discriminants
            if expected_type.kind == TypeKind.ENUM:
                # Literal patterns can match enum values (for simple enums)
                pass
            else:
                self._check_type_compatible(expected_type, literal_type, pattern.location)
        elif isinstance(pattern, EnumPattern):
            # Verify the enum and variant exist
            if expected_type.kind != TypeKind.ENUM:
                self._error(
                    f"Cannot match enum pattern against non-enum type {expected_type}",
                    pattern.location,
                )
                return

            enum = self.symbol_table.resolve_enum(pattern.enum_name)
            if enum is None:
                self._error(f"Unknown enum '{pattern.enum_name}'", pattern.location)
                return

            if enum.type_info and enum.type_info.name != expected_type.name:
                self._error(
                    f"Pattern enum '{pattern.enum_name}' doesn't match expected type '{expected_type.name}'",
                    pattern.location,
                )
                return

            variant = enum.variants.get(pattern.variant_name)
            if variant is None:
                self._error(
                    f"Enum '{pattern.enum_name}' has no variant '{pattern.variant_name}'",
                    pattern.location,
                )
                return

            # Check bindings match variant fields
            if len(pattern.bindings) != len(variant.fields):
                self._error(
                    f"Variant '{pattern.variant_name}' expects {len(variant.fields)} fields, "
                    f"got {len(pattern.bindings)}",
                    pattern.location,
                )
            else:
                for binding, field_type in zip(pattern.bindings, variant.fields):
                    self._check_pattern(binding, field_type)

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
        # Handle Type::variant or Type::method paths
        if len(node.segments) >= 2:
            type_name = node.segments[0]
            member_name = node.segments[1]

            # Check for struct static methods
            struct = self.symbol_table.resolve_struct(type_name)
            if struct is not None:
                method = struct.methods.get(member_name)
                if method is not None:
                    return method.type_info or UNKNOWN_TYPE

            # Check for enum variants
            enum = self.symbol_table.resolve_enum(type_name)
            if enum is not None:
                variant = enum.variants.get(member_name)
                if variant is not None:
                    # Unit variants (no fields) return the enum type directly
                    if len(variant.fields) == 0:
                        return Type(kind=TypeKind.ENUM, name=type_name)
                    # Tuple variants return a function type for construction
                    return Type(
                        kind=TypeKind.FUNCTION,
                        name=f"{type_name}::{member_name}",
                        param_types=tuple(variant.fields),
                        return_type=Type(kind=TypeKind.ENUM, name=type_name),
                    )
                self._error(f"Enum '{type_name}' has no variant '{member_name}'", node.location)
                return UNKNOWN_TYPE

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

        # Handle enum variant constructors (from path expressions returning function types)
        if callee_type.param_types:
            if len(node.arguments) != len(callee_type.param_types):
                self._error(
                    f"Enum variant expects {len(callee_type.param_types)} arguments, "
                    f"got {len(node.arguments)}",
                    node.location,
                )
            else:
                for arg, param_type in zip(node.arguments, callee_type.param_types):
                    arg_type = arg.accept(self)  # type: ignore
                    self._check_type_compatible(param_type, arg_type, arg.location)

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

    def visit_closure_expr(self, node: ClosureExpr) -> Type:
        # Enter a new scope for closure parameters
        self.symbol_table.enter_scope("closure")

        # Process parameters
        param_types: list[Type] = []
        for param in node.parameters:
            if param.type_annotation is not None:
                param_type = type_from_node(param.type_annotation, self.symbol_table)
            else:
                # Untyped parameter - use UNKNOWN for now (type inference needed)
                param_type = UNKNOWN_TYPE

            param_types.append(param_type)

            # Define parameter in closure scope
            param_symbol = Symbol(
                name=param.name,
                kind=SymbolKind.PARAMETER,
                type_info=param_type,
                location=param.location,
            )
            self.symbol_table.define(param_symbol)

        # Get return type
        if node.return_type is not None:
            return_type = type_from_node(node.return_type, self.symbol_table)
        else:
            # Infer return type from body (simplified: just visit body)
            return_type = node.body.accept(self)  # type: ignore

        self.symbol_table.exit_scope()

        # Return a function type representing the closure
        return Type(
            kind=TypeKind.FUNCTION,
            param_types=tuple(param_types),
            return_type=return_type,
        )

    def visit_range_expr(self, node: RangeExpr) -> Type:
        start_type = node.start.accept(self)  # type: ignore
        end_type = node.end.accept(self)  # type: ignore

        if not start_type.is_integer():
            self._error("Range start must be an integer", node.start.location)
        if not end_type.is_integer():
            self._error("Range end must be an integer", node.end.location)

        # Range is represented as an internal type
        return Type(kind=TypeKind.RANGE, element_type=start_type)


def type_check(program: Program) -> tuple[SymbolTable, list[TypeError]]:
    """Type check a program and return the symbol table and errors."""
    checker = TypeChecker()
    return checker.check(program)
