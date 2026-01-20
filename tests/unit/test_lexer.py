"""Unit tests for the Ferro lexer."""

import pytest

from ferro.compiler.lexer import FerroLexer, tokenize


class TestLexer:
    """Test suite for the Ferro lexer."""

    def test_integer_literals(self) -> None:
        """Test parsing of integer literals."""
        source = "42 0xFF 0b1010 0o77"
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        assert len(tokens) == 4
        assert tokens[0].type == "INTEGER_LITERAL"
        assert tokens[0].value == 42
        assert tokens[1].value == 0xFF
        assert tokens[2].value == 0b1010
        assert tokens[3].value == 0o77

    def test_float_literals(self) -> None:
        """Test parsing of float literals."""
        source = "3.14 1e-10 2.5e3"
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        assert len(tokens) == 3
        assert tokens[0].type == "FLOAT_LITERAL"
        assert tokens[0].value == pytest.approx(3.14)
        assert tokens[1].value == pytest.approx(1e-10)
        assert tokens[2].value == pytest.approx(2.5e3)

    def test_string_literals(self) -> None:
        """Test parsing of string literals."""
        source = '"hello" "world\\n"'
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        assert len(tokens) == 2
        assert tokens[0].type == "STRING_LITERAL"
        assert tokens[0].value == "hello"
        assert tokens[1].value == "world\n"

    def test_keywords(self) -> None:
        """Test recognition of keywords."""
        source = "fn let mut if else while for return struct impl"
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        expected_types = ["FN", "LET", "MUT", "IF", "ELSE", "WHILE", "FOR", "RETURN", "STRUCT", "IMPL"]
        assert [t.type for t in tokens] == expected_types

    def test_primitive_types(self) -> None:
        """Test recognition of primitive type keywords."""
        source = "i32 i64 f64 bool"
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        expected_types = ["I32", "I64", "F64", "BOOL"]
        assert [t.type for t in tokens] == expected_types

    def test_operators(self) -> None:
        """Test recognition of operators."""
        source = "+ - * / == != < <= > >= && ||"
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        expected_types = [
            "PLUS", "MINUS", "STAR", "SLASH",
            "EQ", "NE", "LT", "LE", "GT", "GE",
            "AND", "OR"
        ]
        assert [t.type for t in tokens] == expected_types

    def test_delimiters(self) -> None:
        """Test recognition of delimiters."""
        source = "( ) { } [ ] , . ; : -> =>"
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        expected_types = [
            "LPAREN", "RPAREN", "LBRACE", "RBRACE",
            "LBRACKET", "RBRACKET", "COMMA", "DOT",
            "SEMICOLON", "COLON", "ARROW", "FAT_ARROW"
        ]
        assert [t.type for t in tokens] == expected_types

    def test_identifiers(self) -> None:
        """Test recognition of identifiers."""
        source = "foo bar_baz _private Camel123"
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        assert len(tokens) == 4
        for tok in tokens:
            assert tok.type == "IDENTIFIER"

    def test_comments(self) -> None:
        """Test that comments are ignored."""
        source = """
        // This is a line comment
        42
        /* This is a
           block comment */
        100
        """
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        assert len(tokens) == 2
        assert tokens[0].value == 42
        assert tokens[1].value == 100

    def test_line_tracking(self) -> None:
        """Test that line numbers are tracked correctly."""
        source = """
        fn
        main
        """
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        assert tokens[0].lineno == 2
        assert tokens[1].lineno == 3

    def test_assignment_operators(self) -> None:
        """Test compound assignment operators."""
        source = "= += -= *= /="
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        expected_types = ["ASSIGN", "PLUS_ASSIGN", "MINUS_ASSIGN", "STAR_ASSIGN", "SLASH_ASSIGN"]
        assert [t.type for t in tokens] == expected_types

    def test_bitwise_operators(self) -> None:
        """Test bitwise operators."""
        source = "& | ^ ~ << >>"
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        expected_types = ["AMPERSAND", "PIPE", "CARET", "TILDE", "SHL", "SHR"]
        assert [t.type for t in tokens] == expected_types

    def test_illegal_character(self) -> None:
        """Test that illegal characters are reported."""
        source = "42 @ 100"
        tokens, errors = tokenize(source)

        assert len(errors) == 1
        assert "@" in errors[0].message

    def test_function_declaration(self) -> None:
        """Test lexing a complete function declaration."""
        source = "fn add(a: i32, b: i32) -> i32 { return a + b; }"
        tokens, errors = tokenize(source)

        assert len(errors) == 0
        expected_types = [
            "FN", "IDENTIFIER", "LPAREN",
            "IDENTIFIER", "COLON", "I32", "COMMA",
            "IDENTIFIER", "COLON", "I32",
            "RPAREN", "ARROW", "I32",
            "LBRACE", "RETURN", "IDENTIFIER", "PLUS", "IDENTIFIER", "SEMICOLON", "RBRACE"
        ]
        assert [t.type for t in tokens] == expected_types
