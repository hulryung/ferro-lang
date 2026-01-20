"""Code generation module for the Ferro compiler."""

from .llvm_generator import LLVMCodeGenerator, generate_ir

__all__ = [
    "LLVMCodeGenerator",
    "generate_ir",
]
