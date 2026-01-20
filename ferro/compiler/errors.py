"""Error formatting and reporting for the Ferro compiler.

This module provides utilities for creating consistent, helpful error messages
with error codes, descriptions, and suggestions for fixes.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ferro.compiler.lexer import SourceLocation


class ErrorCode(Enum):
    """Error codes for the Ferro compiler."""

    # Parse errors (E0001-E0099)
    E0001 = "unexpected token"
    E0002 = "unexpected end of input"
    E0003 = "invalid literal"
    E0004 = "unclosed string"
    E0005 = "invalid escape sequence"

    # Type errors (E0100-E0199)
    E0100 = "type mismatch"
    E0101 = "undefined type"
    E0102 = "cannot infer type"
    E0103 = "type cycle detected"
    E0104 = "wrong number of type arguments"
    E0105 = "trait bound not satisfied"

    # Name resolution errors (E0200-E0299)
    E0200 = "undefined variable"
    E0201 = "undefined function"
    E0202 = "undefined struct"
    E0203 = "undefined enum"
    E0204 = "undefined trait"
    E0205 = "undefined module"
    E0206 = "duplicate definition"
    E0207 = "import not found"
    E0208 = "private item"

    # Borrow checker errors (E0300-E0399)
    E0300 = "use of moved value"
    E0301 = "cannot borrow as mutable"
    E0302 = "cannot borrow as immutable"
    E0303 = "value borrowed while mutable borrow exists"
    E0304 = "cannot move out of borrowed content"
    E0305 = "assignment to immutable variable"
    E0306 = "assignment to borrowed variable"
    E0307 = "cannot borrow immutable as mutable"

    # Function errors (E0400-E0499)
    E0400 = "wrong number of arguments"
    E0401 = "argument type mismatch"
    E0402 = "return type mismatch"
    E0403 = "missing return value"
    E0404 = "return outside function"

    # Struct/enum errors (E0500-E0599)
    E0500 = "missing struct field"
    E0501 = "unknown struct field"
    E0502 = "duplicate struct field"
    E0503 = "unknown enum variant"
    E0504 = "wrong variant data"
    E0505 = "non-exhaustive pattern"

    # Trait errors (E0600-E0699)
    E0600 = "missing trait method"
    E0601 = "method signature mismatch"
    E0602 = "wrong receiver type"
    E0603 = "trait not implemented"


@dataclass
class CompilerError:
    """A compiler error with rich information."""

    code: ErrorCode
    message: str
    location: Optional[SourceLocation]
    hint: Optional[str] = None
    note: Optional[str] = None
    help_text: Optional[str] = None

    def format(self, source_lines: Optional[list[str]] = None) -> str:
        """Format the error for display."""
        parts = []

        # Error header with code
        code_str = self.code.name
        parts.append(f"error[{code_str}]: {self.message}")

        # Location information
        if self.location:
            loc = self.location
            parts.append(f"  --> {loc.filename}:{loc.line}:{loc.column}")

            # Show source context if available
            if source_lines and 0 < loc.line <= len(source_lines):
                line_content = source_lines[loc.line - 1]
                parts.append(f"   |")
                parts.append(f"{loc.line:3} | {line_content}")
                # Underline the error location
                if loc.column > 0:
                    pointer = " " * (loc.column - 1) + "^"
                    parts.append(f"   | {pointer}")
                parts.append(f"   |")

        # Hint
        if self.hint:
            parts.append(f"   = hint: {self.hint}")

        # Note
        if self.note:
            parts.append(f"   = note: {self.note}")

        # Help text
        if self.help_text:
            parts.append(f"   = help: {self.help_text}")

        return "\n".join(parts)


class ErrorReporter:
    """Collects and reports compiler errors."""

    def __init__(self, source: str = "", filename: str = "<unknown>") -> None:
        self.errors: list[CompilerError] = []
        self.warnings: list[CompilerError] = []
        self.source_lines = source.split("\n") if source else []
        self.filename = filename

    def error(
        self,
        code: ErrorCode,
        message: str,
        location: Optional[SourceLocation] = None,
        hint: Optional[str] = None,
        note: Optional[str] = None,
        help_text: Optional[str] = None,
    ) -> None:
        """Report an error."""
        self.errors.append(
            CompilerError(
                code=code,
                message=message,
                location=location,
                hint=hint,
                note=note,
                help_text=help_text,
            )
        )

    def warn(
        self,
        code: ErrorCode,
        message: str,
        location: Optional[SourceLocation] = None,
        hint: Optional[str] = None,
    ) -> None:
        """Report a warning."""
        self.warnings.append(
            CompilerError(
                code=code,
                message=message,
                location=location,
                hint=hint,
            )
        )

    def has_errors(self) -> bool:
        """Check if any errors were reported."""
        return len(self.errors) > 0

    def format_errors(self) -> str:
        """Format all errors for display."""
        formatted = []
        for error in self.errors:
            formatted.append(error.format(self.source_lines))
        return "\n\n".join(formatted)

    def format_warnings(self) -> str:
        """Format all warnings for display."""
        formatted = []
        for warning in self.warnings:
            text = warning.format(self.source_lines)
            # Replace "error" with "warning" in the output
            text = text.replace("error[", "warning[", 1)
            formatted.append(text)
        return "\n\n".join(formatted)

    def print_report(self) -> None:
        """Print a complete error report."""
        if self.warnings:
            print(self.format_warnings())
            print()

        if self.errors:
            print(self.format_errors())
            print()
            print(f"error: aborting due to {len(self.errors)} previous error(s)")


# Helper functions for creating common errors

def type_mismatch(
    expected: str,
    actual: str,
    location: Optional[SourceLocation] = None,
) -> CompilerError:
    """Create a type mismatch error."""
    return CompilerError(
        code=ErrorCode.E0100,
        message=f"mismatched types: expected `{expected}`, found `{actual}`",
        location=location,
        note=f"expected type `{expected}` because of return type",
    )


def undefined_variable(
    name: str,
    location: Optional[SourceLocation] = None,
    similar: Optional[str] = None,
) -> CompilerError:
    """Create an undefined variable error."""
    hint = None
    if similar:
        hint = f"did you mean `{similar}`?"
    return CompilerError(
        code=ErrorCode.E0200,
        message=f"cannot find value `{name}` in this scope",
        location=location,
        hint=hint,
    )


def cannot_borrow_as_mutable(
    name: str,
    location: Optional[SourceLocation] = None,
    reason: str = "it is not declared as mutable",
) -> CompilerError:
    """Create a mutable borrow error."""
    return CompilerError(
        code=ErrorCode.E0307,
        message=f"cannot borrow `{name}` as mutable, as {reason}",
        location=location,
        help_text=f"consider changing this to be mutable: `let mut {name} = ...`",
    )


def use_of_moved_value(
    name: str,
    location: Optional[SourceLocation] = None,
    moved_at: Optional[SourceLocation] = None,
) -> CompilerError:
    """Create a use-after-move error."""
    note = None
    if moved_at:
        note = f"value moved here, in previous iteration of loop"
    return CompilerError(
        code=ErrorCode.E0300,
        message=f"use of moved value: `{name}`",
        location=location,
        note=note,
        help_text="consider cloning the value if you need to use it multiple times",
    )


def wrong_number_of_arguments(
    expected: int,
    actual: int,
    location: Optional[SourceLocation] = None,
) -> CompilerError:
    """Create a wrong argument count error."""
    return CompilerError(
        code=ErrorCode.E0400,
        message=f"this function takes {expected} argument(s) but {actual} argument(s) were supplied",
        location=location,
    )


def missing_struct_field(
    struct_name: str,
    field_name: str,
    location: Optional[SourceLocation] = None,
) -> CompilerError:
    """Create a missing struct field error."""
    return CompilerError(
        code=ErrorCode.E0500,
        message=f"missing field `{field_name}` in initializer of `{struct_name}`",
        location=location,
        help_text=f"add `{field_name}: <value>` to the struct initializer",
    )


def missing_trait_method(
    trait_name: str,
    method_name: str,
    type_name: str,
    location: Optional[SourceLocation] = None,
) -> CompilerError:
    """Create a missing trait method error."""
    return CompilerError(
        code=ErrorCode.E0600,
        message=f"not all trait items implemented, missing: `{method_name}`",
        location=location,
        note=f"`{method_name}` from trait `{trait_name}` is not implemented for `{type_name}`",
    )
