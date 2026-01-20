"""PLY-based parser for the Ferro language."""

from dataclasses import dataclass
from typing import Any, Optional

import ply.yacc as yacc

from ferro.compiler.ast import (
    ArrayExpr,
    ArrayType,
    AssignmentExpr,
    BinaryOp,
    BlockExpr,
    BoolLiteral,
    CallExpr,
    CastExpr,
    ClosureExpr,
    EnumDef,
    EnumPattern,
    EnumVariant,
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
    MatchArm,
    MatchExpr,
    MethodCall,
    ModuleDef,
    NamedType,
    Parameter,
    PathExpression,
    PointerType,
    PrimitiveType,
    Program,
    RangeExpr,
    ReferenceType,
    ReturnStatement,
    StringLiteral,
    StructDef,
    StructExpr,
    StructField,
    TraitDef,
    TraitMethodSig,
    TypeParameter,
    UnaryOp,
    UseItem,
    UseStatement,
    WhileStatement,
    WildcardPattern,
)
from ferro.compiler.lexer import FerroLexer, SourceLocation


@dataclass(frozen=True)
class ParseError:
    """Represents a parse error."""

    message: str
    location: Optional[SourceLocation]


class FerroParser:
    """Parser for the Ferro programming language."""

    # Get tokens from the lexer
    tokens = FerroLexer.tokens

    # Operator precedence (lowest to highest)
    precedence = (
        ("right", "CLOSURE"),  # Closure expressions (lowest)
        ("nonassoc", "DOTDOT"),  # Range operator (low precedence)
        ("left", "OR"),
        ("left", "AND"),
        ("left", "PIPE"),
        ("left", "CARET"),
        ("left", "AMPERSAND"),
        ("left", "EQ", "NE"),
        ("left", "LT", "LE", "GT", "GE"),
        ("left", "SHL", "SHR"),
        ("left", "PLUS", "MINUS"),
        ("left", "STAR", "SLASH", "PERCENT"),
        ("right", "UNARY"),  # For unary operators
        ("left", "AS"),  # Type cast
        ("left", "DOT"),  # Field access
        ("left", "LPAREN", "LBRACKET"),  # Call and index
    )

    def __init__(self, filename: str = "<unknown>") -> None:
        self.filename = filename
        self.errors: list[ParseError] = []
        self.lexer = FerroLexer(filename)
        self.lexer.build()
        self.parser: Any = None

    def build(self, **kwargs: Any) -> None:
        """Build the parser."""
        self.parser = yacc.yacc(module=self, **kwargs)

    def parse(self, source: str) -> Optional[Program]:
        """Parse source code and return AST."""
        if self.parser is None:
            self.build(debug=False, write_tables=False)
        result = self.parser.parse(source, lexer=self.lexer.lexer)
        # Also collect lexer errors
        self.errors.extend(
            ParseError(e.message, e.location) for e in self.lexer.errors
        )
        return result

    def _make_location(self, p: Any, index: int = 1) -> SourceLocation:
        """Create a source location from parser state."""
        return SourceLocation(
            line=p.lineno(index),
            column=0,  # PLY doesn't track columns easily
            filename=self.filename,
        )

    # Grammar rules

    # Program (entry point)

    def p_program(self, p: Any) -> None:
        """program : item_list"""
        p[0] = Program(items=p[1], location=self._make_location(p))

    def p_item_list_empty(self, p: Any) -> None:
        """item_list : empty"""
        p[0] = []

    def p_item_list(self, p: Any) -> None:
        """item_list : item_list item"""
        p[0] = p[1] + [p[2]]

    def p_item(self, p: Any) -> None:
        """item : function_def
        | struct_def
        | enum_def
        | trait_def
        | impl_block
        | module_def
        | use_statement
        | extern_function_decl"""
        p[0] = p[1]

    # Function definition

    def p_function_def(self, p: Any) -> None:
        """function_def : FN IDENTIFIER type_params LPAREN param_list RPAREN return_type block_expr"""
        p[0] = FunctionDef(
            name=p[2],
            parameters=p[5],
            return_type=p[7],
            body=p[8],
            type_parameters=p[3],
            location=self._make_location(p),
        )

    def p_function_def_no_return(self, p: Any) -> None:
        """function_def : FN IDENTIFIER type_params LPAREN param_list RPAREN block_expr"""
        p[0] = FunctionDef(
            name=p[2],
            parameters=p[5],
            return_type=None,
            body=p[7],
            type_parameters=p[3],
            location=self._make_location(p),
        )

    # Extern function declarations

    def p_extern_function_decl(self, p: Any) -> None:
        """extern_function_decl : EXTERN FN IDENTIFIER LPAREN param_list RPAREN return_type SEMICOLON"""
        p[0] = ExternFunctionDecl(
            name=p[3],
            parameters=p[5],
            return_type=p[7],
            location=self._make_location(p),
        )

    def p_extern_function_decl_no_return(self, p: Any) -> None:
        """extern_function_decl : EXTERN FN IDENTIFIER LPAREN param_list RPAREN SEMICOLON"""
        p[0] = ExternFunctionDecl(
            name=p[3],
            parameters=p[5],
            return_type=None,
            location=self._make_location(p),
        )

    def p_extern_function_decl_with_link_name(self, p: Any) -> None:
        """extern_function_decl : EXTERN STRING_LITERAL FN IDENTIFIER LPAREN param_list RPAREN return_type SEMICOLON"""
        p[0] = ExternFunctionDecl(
            name=p[4],
            parameters=p[6],
            return_type=p[8],
            link_name=p[2],
            location=self._make_location(p),
        )

    def p_extern_function_decl_with_link_name_no_return(self, p: Any) -> None:
        """extern_function_decl : EXTERN STRING_LITERAL FN IDENTIFIER LPAREN param_list RPAREN SEMICOLON"""
        p[0] = ExternFunctionDecl(
            name=p[4],
            parameters=p[6],
            return_type=None,
            link_name=p[2],
            location=self._make_location(p),
        )

    def p_return_type(self, p: Any) -> None:
        """return_type : ARROW type"""
        p[0] = p[2]

    def p_param_list_empty(self, p: Any) -> None:
        """param_list : empty"""
        p[0] = []

    def p_param_list_single(self, p: Any) -> None:
        """param_list : param"""
        p[0] = [p[1]]

    def p_param_list(self, p: Any) -> None:
        """param_list : param_list COMMA param"""
        p[0] = p[1] + [p[3]]

    def p_param(self, p: Any) -> None:
        """param : IDENTIFIER COLON type"""
        p[0] = Parameter(
            name=p[1],
            type_annotation=p[3],
            location=self._make_location(p),
        )

    def p_param_mut(self, p: Any) -> None:
        """param : MUT IDENTIFIER COLON type"""
        p[0] = Parameter(
            name=p[2],
            type_annotation=p[4],
            mutable=True,
            location=self._make_location(p),
        )

    # Type parameters (for generics)

    def p_type_params(self, p: Any) -> None:
        """type_params : LT type_param_list GT"""
        p[0] = p[2]

    def p_type_params_empty(self, p: Any) -> None:
        """type_params : empty"""
        p[0] = []

    def p_type_param_list_single(self, p: Any) -> None:
        """type_param_list : type_param"""
        p[0] = [p[1]]

    def p_type_param_list(self, p: Any) -> None:
        """type_param_list : type_param_list COMMA type_param"""
        p[1].append(p[3])
        p[0] = p[1]

    def p_type_param(self, p: Any) -> None:
        """type_param : IDENTIFIER"""
        p[0] = TypeParameter(
            name=p[1],
            location=self._make_location(p),
        )

    # Struct definition

    def p_struct_def(self, p: Any) -> None:
        """struct_def : STRUCT IDENTIFIER type_params LBRACE struct_field_list RBRACE"""
        p[0] = StructDef(
            name=p[2],
            fields=p[5],
            type_parameters=p[3],
            location=self._make_location(p),
        )

    def p_struct_field_list_empty(self, p: Any) -> None:
        """struct_field_list : empty"""
        p[0] = []

    def p_struct_field_list_single(self, p: Any) -> None:
        """struct_field_list : struct_field"""
        p[0] = [p[1]]

    def p_struct_field_list(self, p: Any) -> None:
        """struct_field_list : struct_field_list COMMA struct_field"""
        p[0] = p[1] + [p[3]]

    def p_struct_field_list_trailing(self, p: Any) -> None:
        """struct_field_list : struct_field_list COMMA"""
        p[0] = p[1]

    def p_struct_field(self, p: Any) -> None:
        """struct_field : IDENTIFIER COLON type"""
        p[0] = StructField(
            name=p[1],
            type_annotation=p[3],
            location=self._make_location(p),
        )

    # Enum definition

    def p_enum_def(self, p: Any) -> None:
        """enum_def : ENUM IDENTIFIER LBRACE enum_variant_list RBRACE"""
        p[0] = EnumDef(
            name=p[2],
            variants=p[4],
            location=self._make_location(p),
        )

    def p_enum_variant_list_empty(self, p: Any) -> None:
        """enum_variant_list : empty"""
        p[0] = []

    def p_enum_variant_list_single(self, p: Any) -> None:
        """enum_variant_list : enum_variant"""
        p[0] = [p[1]]

    def p_enum_variant_list(self, p: Any) -> None:
        """enum_variant_list : enum_variant_list COMMA enum_variant"""
        p[0] = p[1] + [p[3]]

    def p_enum_variant_list_trailing(self, p: Any) -> None:
        """enum_variant_list : enum_variant_list COMMA"""
        p[0] = p[1]

    def p_enum_variant_simple(self, p: Any) -> None:
        """enum_variant : IDENTIFIER"""
        p[0] = EnumVariant(
            name=p[1],
            fields=[],
            location=self._make_location(p),
        )

    def p_enum_variant_tuple(self, p: Any) -> None:
        """enum_variant : IDENTIFIER LPAREN type_list RPAREN"""
        p[0] = EnumVariant(
            name=p[1],
            fields=p[3],
            location=self._make_location(p),
        )

    def p_type_list_single(self, p: Any) -> None:
        """type_list : type"""
        p[0] = [p[1]]

    def p_type_list(self, p: Any) -> None:
        """type_list : type_list COMMA type"""
        p[0] = p[1] + [p[3]]

    # Trait definition

    def p_trait_def(self, p: Any) -> None:
        """trait_def : TRAIT IDENTIFIER type_params LBRACE trait_method_list RBRACE"""
        p[0] = TraitDef(
            name=p[2],
            methods=p[5],
            type_parameters=p[3],
            location=self._make_location(p),
        )

    def p_trait_method_list_empty(self, p: Any) -> None:
        """trait_method_list : empty"""
        p[0] = []

    def p_trait_method_list(self, p: Any) -> None:
        """trait_method_list : trait_method_list trait_method_sig"""
        p[1].append(p[2])
        p[0] = p[1]

    def p_trait_method_sig(self, p: Any) -> None:
        """trait_method_sig : FN IDENTIFIER type_params LPAREN trait_param_list RPAREN return_type SEMICOLON"""
        p[0] = TraitMethodSig(
            name=p[2],
            parameters=p[5],
            return_type=p[7],
            self_param=None,
            type_parameters=p[3],
            location=self._make_location(p),
        )

    def p_trait_method_sig_no_return(self, p: Any) -> None:
        """trait_method_sig : FN IDENTIFIER type_params LPAREN trait_param_list RPAREN SEMICOLON"""
        p[0] = TraitMethodSig(
            name=p[2],
            parameters=p[5],
            return_type=None,
            self_param=None,
            type_parameters=p[3],
            location=self._make_location(p),
        )

    def p_trait_method_sig_self(self, p: Any) -> None:
        """trait_method_sig : FN IDENTIFIER type_params LPAREN self_param RPAREN return_type SEMICOLON"""
        p[0] = TraitMethodSig(
            name=p[2],
            parameters=[],
            return_type=p[7],
            self_param=p[5].name,  # Extract string from Parameter
            type_parameters=p[3],
            location=self._make_location(p),
        )

    def p_trait_method_sig_self_no_return(self, p: Any) -> None:
        """trait_method_sig : FN IDENTIFIER type_params LPAREN self_param RPAREN SEMICOLON"""
        p[0] = TraitMethodSig(
            name=p[2],
            parameters=[],
            return_type=None,
            self_param=p[5].name,  # Extract string from Parameter
            type_parameters=p[3],
            location=self._make_location(p),
        )

    def p_trait_method_sig_self_params(self, p: Any) -> None:
        """trait_method_sig : FN IDENTIFIER type_params LPAREN self_param COMMA param_list RPAREN return_type SEMICOLON"""
        p[0] = TraitMethodSig(
            name=p[2],
            parameters=p[7],
            return_type=p[9],
            self_param=p[5].name,  # Extract string from Parameter
            type_parameters=p[3],
            location=self._make_location(p),
        )

    def p_trait_method_sig_self_params_no_return(self, p: Any) -> None:
        """trait_method_sig : FN IDENTIFIER type_params LPAREN self_param COMMA param_list RPAREN SEMICOLON"""
        p[0] = TraitMethodSig(
            name=p[2],
            parameters=p[7],
            return_type=None,
            self_param=p[5].name,  # Extract string from Parameter
            type_parameters=p[3],
            location=self._make_location(p),
        )

    def p_trait_param_list_empty(self, p: Any) -> None:
        """trait_param_list : empty"""
        p[0] = []

    def p_trait_param_list_params(self, p: Any) -> None:
        """trait_param_list : param_list"""
        p[0] = p[1]

    # Impl block

    def p_impl_block(self, p: Any) -> None:
        """impl_block : IMPL IDENTIFIER LBRACE method_list RBRACE"""
        p[0] = ImplBlock(
            target_type=p[2],
            trait_name=None,
            methods=p[4],
            location=self._make_location(p),
        )

    def p_impl_block_for_trait(self, p: Any) -> None:
        """impl_block : IMPL IDENTIFIER FOR IDENTIFIER LBRACE method_list RBRACE"""
        p[0] = ImplBlock(
            target_type=p[4],
            trait_name=p[2],
            methods=p[6],
            location=self._make_location(p),
        )

    def p_method_list_empty(self, p: Any) -> None:
        """method_list : empty"""
        p[0] = []

    def p_method_list(self, p: Any) -> None:
        """method_list : method_list method_def"""
        p[0] = p[1] + [p[2]]

    def p_method_def(self, p: Any) -> None:
        """method_def : FN IDENTIFIER LPAREN method_param_list RPAREN return_type block_expr"""
        params = p[4]
        self_param = None
        if params and params[0].name in ("self", "&self", "&mut self"):
            self_param = params[0].name
            params = params[1:]
        p[0] = FunctionDef(
            name=p[2],
            parameters=params,
            return_type=p[6],
            body=p[7],
            is_method=True,
            self_param=self_param,
            location=self._make_location(p),
        )

    def p_method_def_no_return(self, p: Any) -> None:
        """method_def : FN IDENTIFIER LPAREN method_param_list RPAREN block_expr"""
        params = p[4]
        self_param = None
        if params and params[0].name in ("self", "&self", "&mut self"):
            self_param = params[0].name
            params = params[1:]
        p[0] = FunctionDef(
            name=p[2],
            parameters=params,
            return_type=None,
            body=p[6],
            is_method=True,
            self_param=self_param,
            location=self._make_location(p),
        )

    def p_method_param_list_empty(self, p: Any) -> None:
        """method_param_list : empty"""
        p[0] = []

    def p_method_param_list_self(self, p: Any) -> None:
        """method_param_list : self_param"""
        p[0] = [p[1]]

    def p_method_param_list_self_more(self, p: Any) -> None:
        """method_param_list : self_param COMMA param_list"""
        p[0] = [p[1]] + p[3]

    def p_method_param_list_regular(self, p: Any) -> None:
        """method_param_list : param_list"""
        p[0] = p[1]

    def p_self_param_value(self, p: Any) -> None:
        """self_param : SELF"""
        p[0] = Parameter(
            name="self",
            type_annotation=NamedType(name="Self"),
            location=self._make_location(p),
        )

    def p_self_param_ref(self, p: Any) -> None:
        """self_param : AMPERSAND SELF"""
        p[0] = Parameter(
            name="&self",
            type_annotation=ReferenceType(inner_type=NamedType(name="Self")),
            location=self._make_location(p),
        )

    def p_self_param_mut_ref(self, p: Any) -> None:
        """self_param : AMPERSAND MUT SELF"""
        p[0] = Parameter(
            name="&mut self",
            type_annotation=ReferenceType(inner_type=NamedType(name="Self"), mutable=True),
            location=self._make_location(p),
        )

    # Module definitions

    def p_module_def_inline(self, p: Any) -> None:
        """module_def : MOD IDENTIFIER LBRACE item_list RBRACE"""
        p[0] = ModuleDef(
            name=p[2],
            items=p[4],
            is_public=False,
            location=self._make_location(p),
        )

    def p_module_def_inline_pub(self, p: Any) -> None:
        """module_def : PUB MOD IDENTIFIER LBRACE item_list RBRACE"""
        p[0] = ModuleDef(
            name=p[3],
            items=p[5],
            is_public=True,
            location=self._make_location(p),
        )

    def p_module_def_external(self, p: Any) -> None:
        """module_def : MOD IDENTIFIER SEMICOLON"""
        p[0] = ModuleDef(
            name=p[2],
            items=None,  # External module declaration
            is_public=False,
            location=self._make_location(p),
        )

    def p_module_def_external_pub(self, p: Any) -> None:
        """module_def : PUB MOD IDENTIFIER SEMICOLON"""
        p[0] = ModuleDef(
            name=p[3],
            items=None,  # External module declaration
            is_public=True,
            location=self._make_location(p),
        )

    # Use statements

    def p_use_statement_simple(self, p: Any) -> None:
        """use_statement : USE use_path SEMICOLON"""
        path = p[2]
        # The last segment becomes the imported item
        if len(path) > 0:
            items = [UseItem(name=path[-1], location=self._make_location(p))]
            path = path[:-1]
        else:
            items = []
        p[0] = UseStatement(
            path=path,
            items=items,
            location=self._make_location(p),
        )

    def p_use_statement_alias(self, p: Any) -> None:
        """use_statement : USE use_path AS IDENTIFIER SEMICOLON"""
        path = p[2]
        alias = p[4]
        if len(path) > 0:
            items = [UseItem(name=path[-1], alias=alias, location=self._make_location(p))]
            path = path[:-1]
        else:
            items = []
        p[0] = UseStatement(
            path=path,
            items=items,
            location=self._make_location(p),
        )

    def p_use_statement_glob(self, p: Any) -> None:
        """use_statement : USE use_path DOUBLE_COLON STAR SEMICOLON"""
        p[0] = UseStatement(
            path=p[2],
            items=[],
            is_glob=True,
            location=self._make_location(p),
        )

    def p_use_statement_multi(self, p: Any) -> None:
        """use_statement : USE use_path DOUBLE_COLON LBRACE use_item_list RBRACE SEMICOLON"""
        p[0] = UseStatement(
            path=p[2],
            items=p[5],
            location=self._make_location(p),
        )

    def p_use_path_single(self, p: Any) -> None:
        """use_path : IDENTIFIER"""
        p[0] = [p[1]]

    def p_use_path(self, p: Any) -> None:
        """use_path : use_path DOUBLE_COLON IDENTIFIER"""
        p[0] = p[1] + [p[3]]

    def p_use_item_list_single(self, p: Any) -> None:
        """use_item_list : use_item"""
        p[0] = [p[1]]

    def p_use_item_list(self, p: Any) -> None:
        """use_item_list : use_item_list COMMA use_item"""
        p[0] = p[1] + [p[3]]

    def p_use_item_simple(self, p: Any) -> None:
        """use_item : IDENTIFIER"""
        p[0] = UseItem(name=p[1], location=self._make_location(p))

    def p_use_item_alias(self, p: Any) -> None:
        """use_item : IDENTIFIER AS IDENTIFIER"""
        p[0] = UseItem(name=p[1], alias=p[3], location=self._make_location(p))

    # Types

    def p_type_primitive(self, p: Any) -> None:
        """type : I8
        | I16
        | I32
        | I64
        | U8
        | U16
        | U32
        | U64
        | F32
        | F64
        | BOOL
        | CHAR"""
        p[0] = PrimitiveType(name=p[1], location=self._make_location(p))

    def p_type_named(self, p: Any) -> None:
        """type : IDENTIFIER"""
        p[0] = NamedType(name=p[1], location=self._make_location(p))

    def p_type_reference(self, p: Any) -> None:
        """type : AMPERSAND type"""
        p[0] = ReferenceType(inner_type=p[2], location=self._make_location(p))

    def p_type_reference_mut(self, p: Any) -> None:
        """type : AMPERSAND MUT type"""
        p[0] = ReferenceType(inner_type=p[3], mutable=True, location=self._make_location(p))

    def p_type_pointer(self, p: Any) -> None:
        """type : STAR type"""
        p[0] = PointerType(inner_type=p[2], location=self._make_location(p))

    def p_type_pointer_mut(self, p: Any) -> None:
        """type : STAR MUT type"""
        p[0] = PointerType(inner_type=p[3], mutable=True, location=self._make_location(p))

    def p_type_array(self, p: Any) -> None:
        """type : LBRACKET type SEMICOLON INTEGER_LITERAL RBRACKET"""
        p[0] = ArrayType(element_type=p[2], size=p[4], location=self._make_location(p))

    # Statements

    def p_statement_let(self, p: Any) -> None:
        """statement : LET IDENTIFIER COLON type ASSIGN expr SEMICOLON"""
        p[0] = LetStatement(
            name=p[2],
            type_annotation=p[4],
            initializer=p[6],
            location=self._make_location(p),
        )

    def p_statement_let_infer(self, p: Any) -> None:
        """statement : LET IDENTIFIER ASSIGN expr SEMICOLON"""
        p[0] = LetStatement(
            name=p[2],
            type_annotation=None,
            initializer=p[4],
            location=self._make_location(p),
        )

    def p_statement_let_mut(self, p: Any) -> None:
        """statement : LET MUT IDENTIFIER COLON type ASSIGN expr SEMICOLON"""
        p[0] = LetStatement(
            name=p[3],
            type_annotation=p[5],
            initializer=p[7],
            mutable=True,
            location=self._make_location(p),
        )

    def p_statement_let_mut_infer(self, p: Any) -> None:
        """statement : LET MUT IDENTIFIER ASSIGN expr SEMICOLON"""
        p[0] = LetStatement(
            name=p[3],
            type_annotation=None,
            initializer=p[5],
            mutable=True,
            location=self._make_location(p),
        )

    def p_statement_return(self, p: Any) -> None:
        """statement : RETURN expr SEMICOLON"""
        p[0] = ReturnStatement(value=p[2], location=self._make_location(p))

    def p_statement_return_empty(self, p: Any) -> None:
        """statement : RETURN SEMICOLON"""
        p[0] = ReturnStatement(value=None, location=self._make_location(p))

    def p_statement_expr(self, p: Any) -> None:
        """statement : expr SEMICOLON"""
        p[0] = ExpressionStatement(expression=p[1], location=self._make_location(p))

    def p_statement_while(self, p: Any) -> None:
        """statement : WHILE cond_expr block_expr"""
        p[0] = WhileStatement(
            condition=p[2],
            body=p[3],
            location=self._make_location(p),
        )

    def p_statement_for(self, p: Any) -> None:
        """statement : FOR IDENTIFIER IN expr block_expr"""
        p[0] = ForStatement(
            variable=p[2],
            iterable=p[4],
            body=p[5],
            location=self._make_location(p),
        )

    def p_statement_assignment(self, p: Any) -> None:
        """statement : expr ASSIGN expr SEMICOLON
        | expr PLUS_ASSIGN expr SEMICOLON
        | expr MINUS_ASSIGN expr SEMICOLON
        | expr STAR_ASSIGN expr SEMICOLON
        | expr SLASH_ASSIGN expr SEMICOLON"""
        p[0] = ExpressionStatement(
            expression=AssignmentExpr(
                target=p[1],
                value=p[3],
                operator=p[2],
                location=self._make_location(p),
            ),
            location=self._make_location(p),
        )

    # If as statement (no trailing semicolon needed)
    # Use cond_expr to avoid ambiguity with struct expressions
    def p_statement_if(self, p: Any) -> None:
        """statement : IF cond_expr block_expr"""
        p[0] = ExpressionStatement(
            expression=IfExpr(
                condition=p[2],
                then_branch=p[3],
                else_branch=None,
                location=self._make_location(p),
            ),
            location=self._make_location(p),
        )

    def p_statement_if_else(self, p: Any) -> None:
        """statement : IF cond_expr block_expr ELSE block_expr"""
        p[0] = ExpressionStatement(
            expression=IfExpr(
                condition=p[2],
                then_branch=p[3],
                else_branch=p[5],
                location=self._make_location(p),
            ),
            location=self._make_location(p),
        )

    def p_statement_if_else_if(self, p: Any) -> None:
        """statement : IF cond_expr block_expr ELSE statement"""
        # Handle else-if chain: else { if ... } becomes else if ...
        p[0] = ExpressionStatement(
            expression=IfExpr(
                condition=p[2],
                then_branch=p[3],
                else_branch=p[5].expression if isinstance(p[5], ExpressionStatement) else None,
                location=self._make_location(p),
            ),
            location=self._make_location(p),
        )

    # Block expression

    def p_block_expr(self, p: Any) -> None:
        """block_expr : LBRACE statement_list RBRACE"""
        p[0] = BlockExpr(
            statements=p[2],
            final_expr=None,
            location=self._make_location(p),
        )

    def p_block_expr_with_expr(self, p: Any) -> None:
        """block_expr : LBRACE statement_list expr RBRACE"""
        p[0] = BlockExpr(
            statements=p[2],
            final_expr=p[3],
            location=self._make_location(p),
        )

    def p_statement_list_empty(self, p: Any) -> None:
        """statement_list : empty"""
        p[0] = []

    def p_statement_list(self, p: Any) -> None:
        """statement_list : statement_list statement"""
        p[0] = p[1] + [p[2]]

    # Condition expressions (no struct literals allowed to avoid ambiguity with blocks)
    # cond_expr is used in if/while conditions

    def p_cond_expr_literal_int(self, p: Any) -> None:
        """cond_expr : INTEGER_LITERAL"""
        p[0] = IntegerLiteral(value=p[1], location=self._make_location(p))

    def p_cond_expr_literal_float(self, p: Any) -> None:
        """cond_expr : FLOAT_LITERAL"""
        p[0] = FloatLiteral(value=p[1], location=self._make_location(p))

    def p_cond_expr_literal_bool_true(self, p: Any) -> None:
        """cond_expr : TRUE"""
        p[0] = BoolLiteral(value=True, location=self._make_location(p))

    def p_cond_expr_literal_bool_false(self, p: Any) -> None:
        """cond_expr : FALSE"""
        p[0] = BoolLiteral(value=False, location=self._make_location(p))

    def p_cond_expr_literal_string(self, p: Any) -> None:
        """cond_expr : STRING_LITERAL"""
        p[0] = StringLiteral(value=p[1], location=self._make_location(p))

    def p_cond_expr_identifier(self, p: Any) -> None:
        """cond_expr : IDENTIFIER"""
        p[0] = Identifier(name=p[1], location=self._make_location(p))

    def p_cond_expr_self(self, p: Any) -> None:
        """cond_expr : SELF"""
        p[0] = Identifier(name="self", location=self._make_location(p))

    def p_cond_expr_paren(self, p: Any) -> None:
        """cond_expr : LPAREN expr RPAREN"""
        p[0] = p[2]

    def p_cond_expr_binop(self, p: Any) -> None:
        """cond_expr : cond_expr PLUS cond_expr
        | cond_expr MINUS cond_expr
        | cond_expr STAR cond_expr
        | cond_expr SLASH cond_expr
        | cond_expr PERCENT cond_expr
        | cond_expr EQ cond_expr
        | cond_expr NE cond_expr
        | cond_expr LT cond_expr
        | cond_expr LE cond_expr
        | cond_expr GT cond_expr
        | cond_expr GE cond_expr
        | cond_expr AND cond_expr
        | cond_expr OR cond_expr
        | cond_expr AMPERSAND cond_expr
        | cond_expr PIPE cond_expr
        | cond_expr CARET cond_expr
        | cond_expr SHL cond_expr
        | cond_expr SHR cond_expr"""
        p[0] = BinaryOp(
            operator=p[2],
            left=p[1],
            right=p[3],
            location=self._make_location(p),
        )

    def p_cond_expr_unary(self, p: Any) -> None:
        """cond_expr : MINUS cond_expr %prec UNARY
        | NOT cond_expr %prec UNARY
        | TILDE cond_expr %prec UNARY"""
        p[0] = UnaryOp(operator=p[1], operand=p[2], location=self._make_location(p))

    def p_cond_expr_field_access(self, p: Any) -> None:
        """cond_expr : cond_expr DOT IDENTIFIER"""
        p[0] = FieldAccess(object=p[1], field=p[3], location=self._make_location(p))

    def p_cond_expr_method_call(self, p: Any) -> None:
        """cond_expr : cond_expr DOT IDENTIFIER LPAREN arg_list RPAREN"""
        p[0] = MethodCall(
            object=p[1],
            method=p[3],
            arguments=p[5],
            location=self._make_location(p),
        )

    def p_cond_expr_call(self, p: Any) -> None:
        """cond_expr : cond_expr LPAREN arg_list RPAREN"""
        p[0] = CallExpr(callee=p[1], arguments=p[3], location=self._make_location(p))

    def p_cond_expr_index(self, p: Any) -> None:
        """cond_expr : cond_expr LBRACKET expr RBRACKET"""
        p[0] = IndexAccess(object=p[1], index=p[3], location=self._make_location(p))

    # Expressions

    def p_expr_literal_int(self, p: Any) -> None:
        """expr : INTEGER_LITERAL"""
        p[0] = IntegerLiteral(value=p[1], location=self._make_location(p))

    def p_expr_literal_float(self, p: Any) -> None:
        """expr : FLOAT_LITERAL"""
        p[0] = FloatLiteral(value=p[1], location=self._make_location(p))

    def p_expr_literal_bool_true(self, p: Any) -> None:
        """expr : TRUE"""
        p[0] = BoolLiteral(value=True, location=self._make_location(p))

    def p_expr_literal_bool_false(self, p: Any) -> None:
        """expr : FALSE"""
        p[0] = BoolLiteral(value=False, location=self._make_location(p))

    def p_expr_literal_string(self, p: Any) -> None:
        """expr : STRING_LITERAL"""
        p[0] = StringLiteral(value=p[1], location=self._make_location(p))

    def p_expr_identifier(self, p: Any) -> None:
        """expr : IDENTIFIER"""
        p[0] = Identifier(name=p[1], location=self._make_location(p))

    def p_expr_self(self, p: Any) -> None:
        """expr : SELF"""
        p[0] = Identifier(name="self", location=self._make_location(p))

    def p_expr_path(self, p: Any) -> None:
        """expr : path"""
        p[0] = p[1]

    def p_path(self, p: Any) -> None:
        """path : IDENTIFIER DOUBLE_COLON IDENTIFIER"""
        p[0] = PathExpression(segments=[p[1], p[3]], location=self._make_location(p))

    def p_path_extended(self, p: Any) -> None:
        """path : path DOUBLE_COLON IDENTIFIER"""
        p[1].segments.append(p[3])
        p[0] = p[1]

    def p_expr_paren(self, p: Any) -> None:
        """expr : LPAREN expr RPAREN"""
        p[0] = p[2]

    # Binary operators

    def p_expr_binop(self, p: Any) -> None:
        """expr : expr PLUS expr
        | expr MINUS expr
        | expr STAR expr
        | expr SLASH expr
        | expr PERCENT expr
        | expr EQ expr
        | expr NE expr
        | expr LT expr
        | expr LE expr
        | expr GT expr
        | expr GE expr
        | expr AND expr
        | expr OR expr
        | expr AMPERSAND expr
        | expr PIPE expr
        | expr CARET expr
        | expr SHL expr
        | expr SHR expr"""
        p[0] = BinaryOp(
            operator=p[2],
            left=p[1],
            right=p[3],
            location=self._make_location(p),
        )

    # Unary operators

    def p_expr_unary(self, p: Any) -> None:
        """expr : MINUS expr %prec UNARY
        | NOT expr %prec UNARY
        | TILDE expr %prec UNARY"""
        p[0] = UnaryOp(operator=p[1], operand=p[2], location=self._make_location(p))

    def p_expr_ref(self, p: Any) -> None:
        """expr : AMPERSAND expr %prec UNARY"""
        p[0] = UnaryOp(operator="&", operand=p[2], location=self._make_location(p))

    def p_expr_ref_mut(self, p: Any) -> None:
        """expr : AMPERSAND MUT expr %prec UNARY"""
        p[0] = UnaryOp(operator="&mut", operand=p[3], location=self._make_location(p))

    def p_expr_deref(self, p: Any) -> None:
        """expr : STAR expr %prec UNARY"""
        p[0] = UnaryOp(operator="*", operand=p[2], location=self._make_location(p))

    # Field access and method call

    def p_expr_field_access(self, p: Any) -> None:
        """expr : expr DOT IDENTIFIER"""
        p[0] = FieldAccess(object=p[1], field=p[3], location=self._make_location(p))

    def p_expr_method_call(self, p: Any) -> None:
        """expr : expr DOT IDENTIFIER LPAREN arg_list RPAREN"""
        p[0] = MethodCall(
            object=p[1],
            method=p[3],
            arguments=p[5],
            location=self._make_location(p),
        )

    # Function call

    def p_expr_call(self, p: Any) -> None:
        """expr : expr LPAREN arg_list RPAREN"""
        p[0] = CallExpr(callee=p[1], arguments=p[3], location=self._make_location(p))

    def p_arg_list_empty(self, p: Any) -> None:
        """arg_list : empty"""
        p[0] = []

    def p_arg_list_single(self, p: Any) -> None:
        """arg_list : expr"""
        p[0] = [p[1]]

    def p_arg_list(self, p: Any) -> None:
        """arg_list : arg_list COMMA expr"""
        p[0] = p[1] + [p[3]]

    # Index access

    def p_expr_index(self, p: Any) -> None:
        """expr : expr LBRACKET expr RBRACKET"""
        p[0] = IndexAccess(object=p[1], index=p[3], location=self._make_location(p))

    # Type cast

    def p_expr_cast(self, p: Any) -> None:
        """expr : expr AS type"""
        p[0] = CastExpr(expr=p[1], target_type=p[3], location=self._make_location(p))

    # Closure expression

    def p_expr_closure_no_params(self, p: Any) -> None:
        """expr : OR expr %prec CLOSURE"""
        # OR token is || which represents empty closure params
        p[0] = ClosureExpr(
            parameters=[],
            return_type=None,
            body=p[2],
            location=self._make_location(p),
        )

    def p_expr_closure_no_params_block(self, p: Any) -> None:
        """expr : OR block_expr"""
        # OR token is || which represents empty closure params
        p[0] = ClosureExpr(
            parameters=[],
            return_type=None,
            body=p[2],
            location=self._make_location(p),
        )

    def p_expr_closure_no_params_typed(self, p: Any) -> None:
        """expr : OR ARROW type block_expr"""
        # OR token is || which represents empty closure params
        p[0] = ClosureExpr(
            parameters=[],
            return_type=p[3],
            body=p[4],
            location=self._make_location(p),
        )

    def p_expr_closure_params(self, p: Any) -> None:
        """expr : PIPE closure_param_list PIPE expr %prec CLOSURE"""
        p[0] = ClosureExpr(
            parameters=p[2],
            return_type=None,
            body=p[4],
            location=self._make_location(p),
        )

    def p_expr_closure_params_block(self, p: Any) -> None:
        """expr : PIPE closure_param_list PIPE block_expr"""
        p[0] = ClosureExpr(
            parameters=p[2],
            return_type=None,
            body=p[4],
            location=self._make_location(p),
        )

    def p_expr_closure_params_typed(self, p: Any) -> None:
        """expr : PIPE closure_param_list PIPE ARROW type block_expr"""
        p[0] = ClosureExpr(
            parameters=p[2],
            return_type=p[5],
            body=p[6],
            location=self._make_location(p),
        )

    def p_closure_param_list_single(self, p: Any) -> None:
        """closure_param_list : closure_param"""
        p[0] = [p[1]]

    def p_closure_param_list_multi(self, p: Any) -> None:
        """closure_param_list : closure_param_list COMMA closure_param"""
        p[0] = p[1] + [p[3]]

    def p_closure_param_typed(self, p: Any) -> None:
        """closure_param : IDENTIFIER COLON type"""
        p[0] = Parameter(
            name=p[1],
            type_annotation=p[3],
            location=self._make_location(p),
        )

    def p_closure_param_untyped(self, p: Any) -> None:
        """closure_param : IDENTIFIER"""
        # For untyped params, we use a placeholder type that will be inferred
        p[0] = Parameter(
            name=p[1],
            type_annotation=None,
            location=self._make_location(p),
        )

    # Range expression

    def p_expr_range(self, p: Any) -> None:
        """expr : expr DOTDOT expr"""
        p[0] = RangeExpr(start=p[1], end=p[3], inclusive=False, location=self._make_location(p))

    # Array expression

    def p_expr_array(self, p: Any) -> None:
        """expr : LBRACKET array_elements RBRACKET"""
        p[0] = ArrayExpr(elements=p[2], location=self._make_location(p))

    def p_expr_array_repeat(self, p: Any) -> None:
        """expr : LBRACKET expr SEMICOLON INTEGER_LITERAL RBRACKET"""
        p[0] = ArrayExpr(
            elements=[],
            repeat_value=p[2],
            repeat_count=p[4],
            location=self._make_location(p),
        )

    def p_array_elements_empty(self, p: Any) -> None:
        """array_elements : empty"""
        p[0] = []

    def p_array_elements_single(self, p: Any) -> None:
        """array_elements : expr"""
        p[0] = [p[1]]

    def p_array_elements(self, p: Any) -> None:
        """array_elements : array_elements COMMA expr"""
        p[0] = p[1] + [p[3]]

    # Struct expression

    def p_expr_struct(self, p: Any) -> None:
        """expr : IDENTIFIER LBRACE struct_init_list RBRACE"""
        p[0] = StructExpr(
            struct_name=p[1],
            fields=p[3],
            location=self._make_location(p),
        )

    def p_struct_init_list_empty(self, p: Any) -> None:
        """struct_init_list : empty"""
        p[0] = []

    def p_struct_init_list_single(self, p: Any) -> None:
        """struct_init_list : struct_init_field"""
        p[0] = [p[1]]

    def p_struct_init_list(self, p: Any) -> None:
        """struct_init_list : struct_init_list COMMA struct_init_field"""
        p[0] = p[1] + [p[3]]

    def p_struct_init_list_trailing(self, p: Any) -> None:
        """struct_init_list : struct_init_list COMMA"""
        p[0] = p[1]

    def p_struct_init_field(self, p: Any) -> None:
        """struct_init_field : IDENTIFIER COLON expr"""
        p[0] = (p[1], p[3])

    # If expression

    def p_expr_if(self, p: Any) -> None:
        """expr : IF cond_expr block_expr"""
        p[0] = IfExpr(
            condition=p[2],
            then_branch=p[3],
            else_branch=None,
            location=self._make_location(p),
        )

    def p_expr_if_else(self, p: Any) -> None:
        """expr : IF cond_expr block_expr ELSE block_expr"""
        p[0] = IfExpr(
            condition=p[2],
            then_branch=p[3],
            else_branch=p[5],
            location=self._make_location(p),
        )

    def p_expr_if_else_if(self, p: Any) -> None:
        """expr : IF cond_expr block_expr ELSE expr"""
        # The else branch is another if expression
        p[0] = IfExpr(
            condition=p[2],
            then_branch=p[3],
            else_branch=p[5],
            location=self._make_location(p),
        )

    # Match expression
    # Use cond_expr instead of expr to avoid ambiguity with struct literals
    def p_expr_match(self, p: Any) -> None:
        """expr : MATCH cond_expr LBRACE match_arm_list RBRACE"""
        p[0] = MatchExpr(
            value=p[2],
            arms=p[4],
            location=self._make_location(p),
        )

    def p_match_arm_list_empty(self, p: Any) -> None:
        """match_arm_list : empty"""
        p[0] = []

    def p_match_arm_list_single(self, p: Any) -> None:
        """match_arm_list : match_arm"""
        p[0] = [p[1]]

    def p_match_arm_list(self, p: Any) -> None:
        """match_arm_list : match_arm_list COMMA match_arm"""
        p[1].append(p[3])
        p[0] = p[1]

    def p_match_arm_list_trailing(self, p: Any) -> None:
        """match_arm_list : match_arm_list COMMA"""
        p[0] = p[1]

    def p_match_arm(self, p: Any) -> None:
        """match_arm : pattern FAT_ARROW expr"""
        p[0] = MatchArm(
            pattern=p[1],
            body=p[3],
            location=self._make_location(p),
        )

    # Patterns
    def p_pattern_wildcard(self, p: Any) -> None:
        """pattern : UNDERSCORE"""
        p[0] = WildcardPattern(location=self._make_location(p))

    def p_pattern_identifier(self, p: Any) -> None:
        """pattern : IDENTIFIER"""
        p[0] = IdentifierPattern(name=p[1], location=self._make_location(p))

    def p_pattern_literal_int(self, p: Any) -> None:
        """pattern : INTEGER_LITERAL"""
        p[0] = LiteralPattern(
            value=IntegerLiteral(value=p[1], location=self._make_location(p)),
            location=self._make_location(p),
        )

    def p_pattern_literal_bool_true(self, p: Any) -> None:
        """pattern : TRUE"""
        p[0] = LiteralPattern(
            value=BoolLiteral(value=True, location=self._make_location(p)),
            location=self._make_location(p),
        )

    def p_pattern_literal_bool_false(self, p: Any) -> None:
        """pattern : FALSE"""
        p[0] = LiteralPattern(
            value=BoolLiteral(value=False, location=self._make_location(p)),
            location=self._make_location(p),
        )

    def p_pattern_enum_unit(self, p: Any) -> None:
        """pattern : IDENTIFIER DOUBLE_COLON IDENTIFIER"""
        p[0] = EnumPattern(
            enum_name=p[1],
            variant_name=p[3],
            bindings=[],
            location=self._make_location(p),
        )

    def p_pattern_enum_tuple(self, p: Any) -> None:
        """pattern : IDENTIFIER DOUBLE_COLON IDENTIFIER LPAREN pattern_list RPAREN"""
        p[0] = EnumPattern(
            enum_name=p[1],
            variant_name=p[3],
            bindings=p[5],
            location=self._make_location(p),
        )

    def p_pattern_list_empty(self, p: Any) -> None:
        """pattern_list : empty"""
        p[0] = []

    def p_pattern_list_single(self, p: Any) -> None:
        """pattern_list : pattern"""
        p[0] = [p[1]]

    def p_pattern_list(self, p: Any) -> None:
        """pattern_list : pattern_list COMMA pattern"""
        p[1].append(p[3])
        p[0] = p[1]

    # Block as expression
    def p_expr_block(self, p: Any) -> None:
        """expr : block_expr"""
        p[0] = p[1]

    # Empty rule

    def p_empty(self, p: Any) -> None:
        """empty :"""
        pass

    # Error handling

    def p_error(self, p: Any) -> None:
        """Handle parser errors."""
        if p:
            self.errors.append(
                ParseError(
                    f"Syntax error at '{p.value}'",
                    SourceLocation(line=p.lineno, column=0, filename=self.filename),
                )
            )
        else:
            self.errors.append(
                ParseError(
                    "Syntax error at end of file",
                    None,
                )
            )


def parse(source: str, filename: str = "<unknown>") -> tuple[Optional[Program], list[ParseError]]:
    """Parse source code and return AST and errors."""
    parser = FerroParser(filename)
    ast = parser.parse(source)
    return ast, parser.errors
