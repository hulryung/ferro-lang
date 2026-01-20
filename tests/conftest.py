"""Pytest configuration and fixtures for Ferro tests."""

import pytest


@pytest.fixture
def simple_source() -> str:
    """Return a simple Ferro source code."""
    return """
    fn main() -> i32 {
        return 0;
    }
    """


@pytest.fixture
def arithmetic_source() -> str:
    """Return Ferro source code with arithmetic."""
    return """
    fn add(a: i32, b: i32) -> i32 {
        return a + b;
    }

    fn main() -> i32 {
        return add(20, 22);
    }
    """
