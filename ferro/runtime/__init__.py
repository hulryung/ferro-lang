"""Ferro runtime library."""

from .builtins import declare_builtins, get_runtime_c_source, RUNTIME_C_SOURCE

__all__ = [
    "declare_builtins",
    "get_runtime_c_source",
    "RUNTIME_C_SOURCE",
]
