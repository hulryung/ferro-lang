"""Parser module for the Ferro compiler."""

from .grammar import FerroParser, ParseError, parse

__all__ = [
    "FerroParser",
    "ParseError",
    "parse",
]
