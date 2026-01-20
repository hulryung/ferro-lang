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
    NamedType,
    Parameter,
    PathExpression,
    PointerType,
    PrimitiveType,
    Program,
    ReferenceType,
    ReturnStatement,
    StringLiteral,
    StructDef,
    StructExpr,
    StructField,
    UnaryOp,
    WhileStatement,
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
        | impl_block"""
        p[0] = p[1]

    # Function definition

    def p_function_def(self, p: Any) -> None:
        """function_def : FN IDENTIFIER LPAREN param_list RPAREN return_type block_expr"""
        p[0] = FunctionDef(
            name=p[2],
            parameters=p[4],
            return_type=p[6],
            body=p[7],
            location=self._make_location(p),
        )

    def p_function_def_no_return(self, p: Any) -> None:
        """function_def : FN IDENTIFIER LPAREN param_list RPAREN block_expr"""
        p[0] = FunctionDef(
            name=p[2],
            parameters=p[4],
            return_type=None,
            body=p[6],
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

    # Struct definition

    def p_struct_def(self, p: Any) -> None:
        """struct_def : STRUCT IDENTIFIER LBRACE struct_field_list RBRACE"""
        p[0] = StructDef(
            name=p[2],
            fields=p[4],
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

    # Impl block

    def p_impl_block(self, p: Any) -> None:
        """impl_block : IMPL IDENTIFIER LBRACE method_list RBRACE"""
        p[0] = ImplBlock(
            target_type=p[2],
            trait_name=None,
            methods=p[4],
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
        """statement : WHILE expr block_expr"""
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
        """expr : IF expr block_expr"""
        p[0] = IfExpr(
            condition=p[2],
            then_branch=p[3],
            else_branch=None,
            location=self._make_location(p),
        )

    def p_expr_if_else(self, p: Any) -> None:
        """expr : IF expr block_expr ELSE block_expr"""
        p[0] = IfExpr(
            condition=p[2],
            then_branch=p[3],
            else_branch=p[5],
            location=self._make_location(p),
        )

    def p_expr_if_else_if(self, p: Any) -> None:
        """expr : IF expr block_expr ELSE expr"""
        # The else branch is another if expression
        p[0] = IfExpr(
            condition=p[2],
            then_branch=p[3],
            else_branch=p[5],
            location=self._make_location(p),
        )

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
