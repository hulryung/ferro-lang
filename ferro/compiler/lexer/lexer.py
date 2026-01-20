"""PLY-based lexer for the Ferro language."""

from dataclasses import dataclass
from typing import Any

import ply.lex as lex

from .tokens import KEYWORDS, PRIMITIVE_TYPES, tokens as token_tuple


@dataclass(frozen=True)
class SourceLocation:
    """Represents a location in the source code."""

    line: int
    column: int
    filename: str = "<unknown>"

    def __str__(self) -> str:
        return f"{self.filename}:{self.line}:{self.column}"


@dataclass(frozen=True)
class LexerError:
    """Represents a lexical error."""

    message: str
    location: SourceLocation


class FerroLexer:
    """Lexer for the Ferro programming language."""

    # Token list (required by PLY)
    tokens = token_tuple

    # Reserved words (keywords + primitive types)
    reserved = {**KEYWORDS, **PRIMITIVE_TYPES}

    # Simple tokens (single characters)
    t_PLUS = r"\+"
    t_MINUS = r"-"
    t_STAR = r"\*"
    t_SLASH = r"/"
    t_PERCENT = r"%"
    t_NOT = r"!"
    t_CARET = r"\^"
    t_TILDE = r"~"
    t_LPAREN = r"\("
    t_RPAREN = r"\)"
    t_LBRACE = r"\{"
    t_RBRACE = r"\}"
    t_LBRACKET = r"\["
    t_RBRACKET = r"\]"
    t_COMMA = r","
    t_DOTDOT = r"\.\."
    t_DOT = r"\."
    t_SEMICOLON = r";"

    # Ignored characters (spaces, tabs)
    t_ignore = " \t"

    def __init__(self, filename: str = "<unknown>") -> None:
        self.filename = filename
        self.errors: list[LexerError] = []
        self.lexer: Any = None

    def build(self, **kwargs: Any) -> None:
        """Build the lexer."""
        self.lexer = lex.lex(module=self, **kwargs)

    def input(self, data: str) -> None:
        """Feed input to the lexer."""
        if self.lexer is None:
            self.build()
        self.lexer.input(data)

    def token(self) -> Any:
        """Get the next token."""
        return self.lexer.token()

    def __iter__(self) -> "FerroLexer":
        return self

    def __next__(self) -> Any:
        tok = self.token()
        if tok is None:
            raise StopIteration
        return tok

    def _find_column(self, token: Any) -> int:
        """Find the column of a token."""
        line_start = self.lexer.lexdata.rfind("\n", 0, token.lexpos) + 1
        return (token.lexpos - line_start) + 1

    def _make_location(self, token: Any) -> SourceLocation:
        """Create a source location from a token."""
        return SourceLocation(
            line=token.lineno,
            column=self._find_column(token),
            filename=self.filename,
        )

    # Multi-character operators (order matters - longer patterns first)

    def t_FAT_ARROW(self, t: Any) -> Any:
        r"=>"
        return t

    def t_ARROW(self, t: Any) -> Any:
        r"->"
        return t

    def t_DOUBLE_COLON(self, t: Any) -> Any:
        r"::"
        return t

    def t_EQ(self, t: Any) -> Any:
        r"=="
        return t

    def t_NE(self, t: Any) -> Any:
        r"!="
        return t

    def t_LE(self, t: Any) -> Any:
        r"<="
        return t

    def t_GE(self, t: Any) -> Any:
        r">="
        return t

    def t_SHL(self, t: Any) -> Any:
        r"<<"
        return t

    def t_SHR(self, t: Any) -> Any:
        r">>"
        return t

    def t_AND(self, t: Any) -> Any:
        r"&&"
        return t

    def t_OR(self, t: Any) -> Any:
        r"\|\|"
        return t

    def t_PLUS_ASSIGN(self, t: Any) -> Any:
        r"\+="
        return t

    def t_MINUS_ASSIGN(self, t: Any) -> Any:
        r"-="
        return t

    def t_STAR_ASSIGN(self, t: Any) -> Any:
        r"\*="
        return t

    def t_SLASH_ASSIGN(self, t: Any) -> Any:
        r"/="
        return t

    # Single character operators that need functions (to avoid conflicts)

    def t_LT(self, t: Any) -> Any:
        r"<"
        return t

    def t_GT(self, t: Any) -> Any:
        r">"
        return t

    def t_ASSIGN(self, t: Any) -> Any:
        r"="
        return t

    def t_AMPERSAND(self, t: Any) -> Any:
        r"&"
        return t

    def t_PIPE(self, t: Any) -> Any:
        r"\|"
        return t

    def t_COLON(self, t: Any) -> Any:
        r":"
        return t

    # Literals

    def t_FLOAT_LITERAL(self, t: Any) -> Any:
        r"\d+\.\d+([eE][+-]?\d+)?|\d+[eE][+-]?\d+"
        t.value = float(t.value)
        return t

    def t_INTEGER_LITERAL(self, t: Any) -> Any:
        r"0x[0-9a-fA-F]+|0b[01]+|0o[0-7]+|\d+"
        if t.value.startswith("0x"):
            t.value = int(t.value, 16)
        elif t.value.startswith("0b"):
            t.value = int(t.value, 2)
        elif t.value.startswith("0o"):
            t.value = int(t.value, 8)
        else:
            t.value = int(t.value)
        return t

    def t_STRING_LITERAL(self, t: Any) -> Any:
        r'"([^"\\]|\\.)*"'
        # Process escape sequences
        t.value = self._process_string_escapes(t.value[1:-1])
        return t

    def t_CHAR_LITERAL(self, t: Any) -> Any:
        r"'([^'\\]|\\.)'"
        # Process escape sequences
        char_content = t.value[1:-1]
        t.value = self._process_string_escapes(char_content)
        if len(t.value) != 1:
            self.errors.append(
                LexerError(
                    f"Invalid character literal: '{t.value}'",
                    self._make_location(t),
                )
            )
        return t

    def _process_string_escapes(self, s: str) -> str:
        """Process escape sequences in a string."""
        result = []
        i = 0
        while i < len(s):
            if s[i] == "\\" and i + 1 < len(s):
                next_char = s[i + 1]
                escape_map = {
                    "n": "\n",
                    "t": "\t",
                    "r": "\r",
                    "\\": "\\",
                    '"': '"',
                    "'": "'",
                    "0": "\0",
                }
                if next_char in escape_map:
                    result.append(escape_map[next_char])
                    i += 2
                else:
                    result.append(s[i])
                    i += 1
            else:
                result.append(s[i])
                i += 1
        return "".join(result)

    # Identifiers and keywords

    def t_IDENTIFIER(self, t: Any) -> Any:
        r"[a-zA-Z_][a-zA-Z0-9_]*"
        # Check for underscore wildcard pattern
        if t.value == "_":
            t.type = "UNDERSCORE"
            return t
        # Check if it's a keyword or primitive type
        t.type = self.reserved.get(t.value, "IDENTIFIER")
        return t

    # Comments

    def t_LINE_COMMENT(self, t: Any) -> None:
        r"//[^\n]*"
        pass  # Ignore comments

    def t_BLOCK_COMMENT(self, t: Any) -> None:
        r"/\*(.|\n)*?\*/"
        # Count newlines for line tracking
        t.lexer.lineno += t.value.count("\n")

    # Track line numbers

    def t_newline(self, t: Any) -> None:
        r"\n+"
        t.lexer.lineno += len(t.value)

    # Error handling

    def t_error(self, t: Any) -> None:
        """Handle lexer errors."""
        self.errors.append(
            LexerError(
                f"Illegal character '{t.value[0]}'",
                self._make_location(t),
            )
        )
        t.lexer.skip(1)


def tokenize(source: str, filename: str = "<unknown>") -> tuple[list[Any], list[LexerError]]:
    """Tokenize source code and return tokens and errors."""
    lexer = FerroLexer(filename)
    lexer.build()
    lexer.input(source)
    tokens_list = list(lexer)
    return tokens_list, lexer.errors
