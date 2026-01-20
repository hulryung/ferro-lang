"""Unit tests for the Ferro borrow checker."""

import pytest

from ferro.compiler.parser import parse
from ferro.compiler.semantic import BorrowChecker


class TestBorrowChecker:
    """Test suite for the Ferro borrow checker."""

    def _check(self, source: str) -> list[str]:
        """Parse and borrow-check source code, returning error messages."""
        ast, parse_errors = parse(source)
        assert len(parse_errors) == 0, f"Parse errors: {parse_errors}"
        assert ast is not None

        checker = BorrowChecker()
        errors = checker.check(ast)
        return [e.message for e in errors]

    # Basic ownership tests

    def test_simple_variable_use(self) -> None:
        """Test that using a variable works."""
        source = """
        fn main() -> i32 {
            let x = 42;
            return x;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    def test_mutable_variable_assignment(self) -> None:
        """Test that mutable variables can be assigned to."""
        source = """
        fn main() -> i32 {
            let mut x = 1;
            x = 2;
            return x;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    def test_immutable_variable_assignment_error(self) -> None:
        """Test that immutable variables cannot be assigned to."""
        source = """
        fn main() -> i32 {
            let x = 1;
            x = 2;
            return x;
        }
        """
        errors = self._check(source)
        assert len(errors) == 1
        assert "cannot assign to `x`" in errors[0]
        assert "not declared as mutable" in errors[0]

    # Borrow tests

    def test_immutable_borrow(self) -> None:
        """Test taking an immutable borrow."""
        source = """
        fn main() -> i32 {
            let x = 42;
            let y = &x;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    def test_multiple_immutable_borrows(self) -> None:
        """Test taking multiple immutable borrows."""
        source = """
        fn main() -> i32 {
            let x = 42;
            let y = &x;
            let z = &x;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    def test_mutable_borrow(self) -> None:
        """Test taking a mutable borrow of a mutable variable."""
        source = """
        fn main() -> i32 {
            let mut x = 42;
            let y = &mut x;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    def test_mutable_borrow_of_immutable_error(self) -> None:
        """Test that mutable borrows of immutable variables fail."""
        source = """
        fn main() -> i32 {
            let x = 42;
            let y = &mut x;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 1
        assert "cannot borrow `x` as mutable" in errors[0]
        assert "not declared as mutable" in errors[0]

    def test_multiple_mutable_borrows_error(self) -> None:
        """Test that multiple mutable borrows fail."""
        source = """
        fn main() -> i32 {
            let mut x = 42;
            let y = &mut x;
            let z = &mut x;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 1
        assert "cannot borrow `x` as mutable more than once" in errors[0]

    def test_mutable_and_immutable_borrow_error(self) -> None:
        """Test that mixing mutable and immutable borrows fails."""
        source = """
        fn main() -> i32 {
            let mut x = 42;
            let y = &x;
            let z = &mut x;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 1
        assert "cannot borrow `x` as mutable" in errors[0]
        assert "borrowed as immutable" in errors[0]

    def test_immutable_borrow_after_mutable_error(self) -> None:
        """Test that taking immutable borrow after mutable borrow fails."""
        source = """
        fn main() -> i32 {
            let mut x = 42;
            let y = &mut x;
            let z = &x;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 1
        assert "cannot borrow `x` as immutable" in errors[0]
        assert "borrowed as mutable" in errors[0]

    def test_assign_while_borrowed_error(self) -> None:
        """Test that assigning to a borrowed variable fails."""
        source = """
        fn main() -> i32 {
            let mut x = 42;
            let y = &x;
            x = 10;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 1
        assert "cannot assign to `x` because it is borrowed" in errors[0]

    # Scope tests

    def test_borrow_released_after_scope(self) -> None:
        """Test that borrows are released when scope ends."""
        source = """
        fn main() -> i32 {
            let mut x = 42;
            if true {
                let y = &x;
            }
            x = 10;
            return x;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    def test_mutable_borrow_released_after_scope(self) -> None:
        """Test that mutable borrows are released when scope ends."""
        source = """
        fn main() -> i32 {
            let mut x = 42;
            if true {
                let y = &mut x;
            }
            let z = &mut x;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    # Control flow tests

    def test_borrow_in_if(self) -> None:
        """Test borrowing in if expressions."""
        source = """
        fn main() -> i32 {
            let x = 42;
            if true {
                let y = &x;
            }
            return x;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    def test_borrow_in_while(self) -> None:
        """Test borrowing in while loops."""
        source = """
        fn main() -> i32 {
            let x = 42;
            while false {
                let y = &x;
            }
            return x;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    # Function parameter tests

    def test_function_parameters(self) -> None:
        """Test that function parameters are tracked."""
        source = """
        fn foo(x: i32) -> i32 {
            return x;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    def test_mutable_parameter_assignment(self) -> None:
        """Test that mutable parameters can be assigned."""
        source = """
        fn foo(mut x: i32) -> i32 {
            x = 10;
            return x;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    def test_immutable_parameter_assignment_error(self) -> None:
        """Test that immutable parameters cannot be assigned."""
        source = """
        fn foo(x: i32) -> i32 {
            x = 10;
            return x;
        }
        """
        errors = self._check(source)
        assert len(errors) == 1
        assert "cannot assign to `x`" in errors[0]

    # Closure tests

    def test_closure_parameters(self) -> None:
        """Test that closure parameters are tracked."""
        source = """
        fn main() -> i32 {
            let f = |x: i32| x;
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0

    # For loop tests

    def test_for_loop_variable(self) -> None:
        """Test that for loop variables are tracked."""
        source = """
        fn main() -> i32 {
            for i in 0..10 {
                let x = i;
            }
            return 0;
        }
        """
        errors = self._check(source)
        assert len(errors) == 0
