"""Token definitions for the Ferro language."""

from typing import Final

# Keywords
KEYWORDS: Final[dict[str, str]] = {
    "fn": "FN",
    "let": "LET",
    "mut": "MUT",
    "if": "IF",
    "else": "ELSE",
    "while": "WHILE",
    "for": "FOR",
    "in": "IN",
    "return": "RETURN",
    "struct": "STRUCT",
    "impl": "IMPL",
    "trait": "TRAIT",
    "enum": "ENUM",
    "match": "MATCH",
    "true": "TRUE",
    "false": "FALSE",
    "self": "SELF",
    "Self": "SELF_TYPE",
    "pub": "PUB",
    "mod": "MOD",
    "use": "USE",
    "as": "AS",
    "unsafe": "UNSAFE",
    "extern": "EXTERN",
}

# Primitive types (also keywords)
PRIMITIVE_TYPES: Final[dict[str, str]] = {
    "i8": "I8",
    "i16": "I16",
    "i32": "I32",
    "i64": "I64",
    "u8": "U8",
    "u16": "U16",
    "u32": "U32",
    "u64": "U64",
    "f32": "F32",
    "f64": "F64",
    "bool": "BOOL",
    "char": "CHAR",
}

# Operators and delimiters
tokens: Final[tuple[str, ...]] = (
    # Identifiers and literals
    "IDENTIFIER",
    "INTEGER_LITERAL",
    "FLOAT_LITERAL",
    "STRING_LITERAL",
    "CHAR_LITERAL",
    # Arithmetic operators
    "PLUS",
    "MINUS",
    "STAR",
    "SLASH",
    "PERCENT",
    # Comparison operators
    "EQ",
    "NE",
    "LT",
    "LE",
    "GT",
    "GE",
    # Logical operators
    "AND",
    "OR",
    "NOT",
    # Bitwise operators
    "AMPERSAND",
    "PIPE",
    "CARET",
    "TILDE",
    "SHL",
    "SHR",
    # Assignment
    "ASSIGN",
    "PLUS_ASSIGN",
    "MINUS_ASSIGN",
    "STAR_ASSIGN",
    "SLASH_ASSIGN",
    # Delimiters
    "LPAREN",
    "RPAREN",
    "LBRACE",
    "RBRACE",
    "LBRACKET",
    "RBRACKET",
    "COMMA",
    "DOT",
    "DOTDOT",
    "COLON",
    "SEMICOLON",
    "ARROW",
    "FAT_ARROW",
    "DOUBLE_COLON",
    "UNDERSCORE",
    # Keywords (added from KEYWORDS and PRIMITIVE_TYPES)
    *KEYWORDS.values(),
    *PRIMITIVE_TYPES.values(),
)

# Map from operator strings to token names (for reference)
OPERATORS: Final[dict[str, str]] = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "==": "EQ",
    "!=": "NE",
    "<": "LT",
    "<=": "LE",
    ">": "GT",
    ">=": "GE",
    "&&": "AND",
    "||": "OR",
    "!": "NOT",
    "&": "AMPERSAND",
    "|": "PIPE",
    "^": "CARET",
    "~": "TILDE",
    "<<": "SHL",
    ">>": "SHR",
    "=": "ASSIGN",
    "+=": "PLUS_ASSIGN",
    "-=": "MINUS_ASSIGN",
    "*=": "STAR_ASSIGN",
    "/=": "SLASH_ASSIGN",
}

DELIMITERS: Final[dict[str, str]] = {
    "(": "LPAREN",
    ")": "RPAREN",
    "{": "LBRACE",
    "}": "RBRACE",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ",": "COMMA",
    ".": "DOT",
    ":": "COLON",
    ";": "SEMICOLON",
    "->": "ARROW",
    "=>": "FAT_ARROW",
    "::": "DOUBLE_COLON",
}
