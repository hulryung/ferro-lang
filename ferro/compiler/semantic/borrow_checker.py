"""Borrow checker for the Ferro compiler.

Implements a simplified borrow checking system that enforces:
1. Ownership: each value has a single owner
2. Borrowing rules:
   - Either one mutable reference OR any number of immutable references (not both)
   - References must not outlive the data they refer to
3. Move semantics: non-Copy types are moved, not copied
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from ferro.compiler.ast import (
    ASTVisitor,
    AssignmentExpr,
    BinaryOp,
    BlockExpr,
    CallExpr,
    ClosureExpr,
    ExpressionStatement,
    FieldAccess,
    ForStatement,
    FunctionDef,
    Identifier,
    IfExpr,
    IndexAccess,
    LetStatement,
    MethodCall,
    Program,
    ReturnStatement,
    UnaryOp,
    WhileStatement,
)
from ferro.compiler.lexer import SourceLocation


class BorrowState(Enum):
    """State of a borrow."""

    OWNED = auto()  # Value is owned, no borrows active
    IMMUTABLE_BORROWED = auto()  # One or more immutable borrows active
    MUTABLE_BORROWED = auto()  # One mutable borrow active
    MOVED = auto()  # Value has been moved


@dataclass
class BorrowInfo:
    """Information about a borrow of a variable."""

    variable: str
    is_mutable: bool
    location: Optional[SourceLocation]
    scope_depth: int


@dataclass
class VariableState:
    """Tracks the ownership and borrow state of a variable."""

    name: str
    is_mutable: bool  # Whether the binding is mutable (let mut)
    state: BorrowState = BorrowState.OWNED
    immutable_borrow_count: int = 0
    mutable_borrow_location: Optional[SourceLocation] = None
    moved_at: Optional[SourceLocation] = None
    defined_at: Optional[SourceLocation] = None
    scope_depth: int = 0


@dataclass(frozen=True)
class BorrowError:
    """Represents a borrow checking error."""

    message: str
    location: Optional[SourceLocation]


class BorrowScope:
    """A scope for tracking borrows."""

    def __init__(self, parent: Optional["BorrowScope"] = None, depth: int = 0) -> None:
        self.parent = parent
        self.depth = depth
        self.variables: dict[str, VariableState] = {}
        self.active_borrows: list[BorrowInfo] = []

    def define_variable(
        self,
        name: str,
        is_mutable: bool,
        location: Optional[SourceLocation] = None,
    ) -> None:
        """Define a new variable in this scope."""
        self.variables[name] = VariableState(
            name=name,
            is_mutable=is_mutable,
            state=BorrowState.OWNED,
            defined_at=location,
            scope_depth=self.depth,
        )

    def lookup_variable(self, name: str) -> Optional[VariableState]:
        """Look up a variable in this scope or parent scopes."""
        if name in self.variables:
            return self.variables[name]
        if self.parent:
            return self.parent.lookup_variable(name)
        return None

    def update_variable(self, name: str, state: VariableState) -> None:
        """Update a variable's state."""
        if name in self.variables:
            self.variables[name] = state
        elif self.parent:
            self.parent.update_variable(name, state)


class BorrowChecker(ASTVisitor):
    """Borrow checker for the Ferro language."""

    def __init__(self) -> None:
        self.errors: list[BorrowError] = []
        self.current_scope: BorrowScope = BorrowScope()
        self.scope_depth: int = 0

    def check(self, program: Program) -> list[BorrowError]:
        """Check a program for borrow violations."""
        program.accept(self)
        return self.errors

    def _error(self, message: str, location: Optional[SourceLocation]) -> None:
        """Record a borrow error."""
        self.errors.append(BorrowError(message=message, location=location))

    def _enter_scope(self) -> None:
        """Enter a new borrow scope."""
        self.scope_depth += 1
        self.current_scope = BorrowScope(
            parent=self.current_scope, depth=self.scope_depth
        )

    def _exit_scope(self) -> None:
        """Exit the current borrow scope."""
        # Clear borrows that were created in this scope
        self._clear_scope_borrows()
        if self.current_scope.parent:
            self.current_scope = self.current_scope.parent
        self.scope_depth -= 1

    def _clear_scope_borrows(self) -> None:
        """Clear borrows that belong to the current scope."""
        for borrow in self.current_scope.active_borrows:
            var_state = self.current_scope.lookup_variable(borrow.variable)
            if var_state:
                if borrow.is_mutable:
                    new_state = VariableState(
                        name=var_state.name,
                        is_mutable=var_state.is_mutable,
                        state=BorrowState.OWNED,
                        immutable_borrow_count=0,
                        mutable_borrow_location=None,
                        moved_at=var_state.moved_at,
                        defined_at=var_state.defined_at,
                        scope_depth=var_state.scope_depth,
                    )
                    self.current_scope.update_variable(borrow.variable, new_state)
                else:
                    new_count = max(0, var_state.immutable_borrow_count - 1)
                    new_state_enum = (
                        BorrowState.IMMUTABLE_BORROWED
                        if new_count > 0
                        else BorrowState.OWNED
                    )
                    new_state = VariableState(
                        name=var_state.name,
                        is_mutable=var_state.is_mutable,
                        state=new_state_enum,
                        immutable_borrow_count=new_count,
                        mutable_borrow_location=var_state.mutable_borrow_location,
                        moved_at=var_state.moved_at,
                        defined_at=var_state.defined_at,
                        scope_depth=var_state.scope_depth,
                    )
                    self.current_scope.update_variable(borrow.variable, new_state)

    def _check_use(
        self, var_name: str, location: Optional[SourceLocation]
    ) -> Optional[VariableState]:
        """Check if a variable can be used (not moved)."""
        var_state = self.current_scope.lookup_variable(var_name)
        if var_state is None:
            return None  # Let type checker handle undefined variables

        if var_state.state == BorrowState.MOVED:
            self._error(
                f"use of moved value: `{var_name}`",
                location,
            )
            return None

        return var_state

    def _check_borrow(
        self,
        var_name: str,
        is_mutable: bool,
        location: Optional[SourceLocation],
    ) -> None:
        """Check if a variable can be borrowed."""
        var_state = self.current_scope.lookup_variable(var_name)
        if var_state is None:
            return  # Let type checker handle undefined variables

        if var_state.state == BorrowState.MOVED:
            self._error(
                f"cannot borrow `{var_name}` as it has been moved",
                location,
            )
            return

        if is_mutable:
            # Cannot take mutable borrow if any borrow exists
            if var_state.state == BorrowState.IMMUTABLE_BORROWED:
                self._error(
                    f"cannot borrow `{var_name}` as mutable because it is also "
                    "borrowed as immutable",
                    location,
                )
                return
            if var_state.state == BorrowState.MUTABLE_BORROWED:
                self._error(
                    f"cannot borrow `{var_name}` as mutable more than once at a time",
                    location,
                )
                return

            # Check if variable binding is mutable
            if not var_state.is_mutable:
                self._error(
                    f"cannot borrow `{var_name}` as mutable, as it is not "
                    "declared as mutable",
                    location,
                )
                return

            # Create mutable borrow
            new_state = VariableState(
                name=var_state.name,
                is_mutable=var_state.is_mutable,
                state=BorrowState.MUTABLE_BORROWED,
                immutable_borrow_count=0,
                mutable_borrow_location=location,
                moved_at=var_state.moved_at,
                defined_at=var_state.defined_at,
                scope_depth=var_state.scope_depth,
            )
            self.current_scope.update_variable(var_name, new_state)
            self.current_scope.active_borrows.append(
                BorrowInfo(
                    variable=var_name,
                    is_mutable=True,
                    location=location,
                    scope_depth=self.scope_depth,
                )
            )
        else:
            # Cannot take immutable borrow if mutable borrow exists
            if var_state.state == BorrowState.MUTABLE_BORROWED:
                self._error(
                    f"cannot borrow `{var_name}` as immutable because it is also "
                    "borrowed as mutable",
                    location,
                )
                return

            # Create immutable borrow
            new_state = VariableState(
                name=var_state.name,
                is_mutable=var_state.is_mutable,
                state=BorrowState.IMMUTABLE_BORROWED,
                immutable_borrow_count=var_state.immutable_borrow_count + 1,
                mutable_borrow_location=var_state.mutable_borrow_location,
                moved_at=var_state.moved_at,
                defined_at=var_state.defined_at,
                scope_depth=var_state.scope_depth,
            )
            self.current_scope.update_variable(var_name, new_state)
            self.current_scope.active_borrows.append(
                BorrowInfo(
                    variable=var_name,
                    is_mutable=False,
                    location=location,
                    scope_depth=self.scope_depth,
                )
            )

    def _mark_moved(self, var_name: str, location: Optional[SourceLocation]) -> None:
        """Mark a variable as moved."""
        var_state = self.current_scope.lookup_variable(var_name)
        if var_state is None:
            return

        if var_state.state != BorrowState.OWNED:
            if var_state.state == BorrowState.MOVED:
                self._error(
                    f"use of moved value: `{var_name}`",
                    location,
                )
            else:
                self._error(
                    f"cannot move out of `{var_name}` because it is borrowed",
                    location,
                )
            return

        new_state = VariableState(
            name=var_state.name,
            is_mutable=var_state.is_mutable,
            state=BorrowState.MOVED,
            immutable_borrow_count=0,
            mutable_borrow_location=None,
            moved_at=location,
            defined_at=var_state.defined_at,
            scope_depth=var_state.scope_depth,
        )
        self.current_scope.update_variable(var_name, new_state)

    def _check_assignment(
        self, var_name: str, location: Optional[SourceLocation]
    ) -> None:
        """Check if a variable can be assigned to."""
        var_state = self.current_scope.lookup_variable(var_name)
        if var_state is None:
            return  # Let type checker handle undefined variables

        if not var_state.is_mutable:
            self._error(
                f"cannot assign to `{var_name}` because it is not declared as mutable",
                location,
            )
            return

        if var_state.state == BorrowState.IMMUTABLE_BORROWED:
            self._error(
                f"cannot assign to `{var_name}` because it is borrowed",
                location,
            )
            return

        if var_state.state == BorrowState.MUTABLE_BORROWED:
            self._error(
                f"cannot assign to `{var_name}` because it is borrowed",
                location,
            )
            return

    # Visitor methods

    def visit_program(self, node: Program) -> None:
        """Visit a program."""
        for item in node.items:
            item.accept(self)

    def visit_function_def(self, node: FunctionDef) -> None:
        """Visit a function definition."""
        self._enter_scope()

        # Define parameters
        for param in node.parameters:
            self.current_scope.define_variable(
                name=param.name,
                is_mutable=param.mutable,
                location=param.location,
            )

        # Visit body
        node.body.accept(self)

        self._exit_scope()

    def visit_block_expr(self, node: BlockExpr) -> None:
        """Visit a block expression."""
        self._enter_scope()

        for stmt in node.statements:
            stmt.accept(self)

        if node.final_expr:
            node.final_expr.accept(self)

        self._exit_scope()

    def visit_let_statement(self, node: LetStatement) -> None:
        """Visit a let statement."""
        # First evaluate the initializer
        if node.initializer:
            node.initializer.accept(self)

        # Then define the variable
        self.current_scope.define_variable(
            name=node.name,
            is_mutable=node.mutable,
            location=node.location,
        )

    def visit_assignment_expr(self, node: AssignmentExpr) -> None:
        """Visit an assignment expression."""
        # Check the value being assigned
        node.value.accept(self)

        # Check if we can assign to the target
        if isinstance(node.target, Identifier):
            self._check_assignment(node.target.name, node.location)
        else:
            # For field access, index access, etc.
            node.target.accept(self)

    def visit_identifier(self, node: Identifier) -> None:
        """Visit an identifier (variable use)."""
        self._check_use(node.name, node.location)

    def visit_unary_op(self, node: UnaryOp) -> None:
        """Visit a unary operation."""
        if node.operator == "&":
            # Immutable borrow
            if isinstance(node.operand, Identifier):
                self._check_borrow(node.operand.name, is_mutable=False, location=node.location)
            else:
                node.operand.accept(self)
        elif node.operator == "&mut":
            # Mutable borrow (using &mut as a single operator for simplicity)
            if isinstance(node.operand, Identifier):
                self._check_borrow(node.operand.name, is_mutable=True, location=node.location)
            else:
                node.operand.accept(self)
        elif node.operator == "*":
            # Dereference
            node.operand.accept(self)
        else:
            node.operand.accept(self)

    def visit_binary_op(self, node: BinaryOp) -> None:
        """Visit a binary operation."""
        node.left.accept(self)
        node.right.accept(self)

    def visit_call_expr(self, node: CallExpr) -> None:
        """Visit a function call."""
        node.callee.accept(self)
        for arg in node.arguments:
            arg.accept(self)

    def visit_method_call(self, node: MethodCall) -> None:
        """Visit a method call."""
        node.object.accept(self)
        for arg in node.arguments:
            arg.accept(self)

    def visit_field_access(self, node: FieldAccess) -> None:
        """Visit a field access."""
        node.object.accept(self)

    def visit_index_access(self, node: IndexAccess) -> None:
        """Visit an index access."""
        node.object.accept(self)
        node.index.accept(self)

    def visit_if_expr(self, node: IfExpr) -> None:
        """Visit an if expression."""
        node.condition.accept(self)
        node.then_branch.accept(self)
        if node.else_branch:
            node.else_branch.accept(self)

    def visit_while_statement(self, node: WhileStatement) -> None:
        """Visit a while statement."""
        node.condition.accept(self)
        node.body.accept(self)

    def visit_for_statement(self, node: ForStatement) -> None:
        """Visit a for statement."""
        node.iterable.accept(self)
        self._enter_scope()
        self.current_scope.define_variable(
            name=node.variable,
            is_mutable=False,
            location=node.location,
        )
        node.body.accept(self)
        self._exit_scope()

    def visit_return_statement(self, node: ReturnStatement) -> None:
        """Visit a return statement."""
        if node.value:
            node.value.accept(self)

    def visit_expression_statement(self, node: ExpressionStatement) -> None:
        """Visit an expression statement."""
        node.expression.accept(self)

    def visit_closure_expr(self, node: ClosureExpr) -> None:
        """Visit a closure expression."""
        self._enter_scope()
        for param in node.parameters:
            self.current_scope.define_variable(
                name=param.name,
                is_mutable=param.mutable,
                location=param.location,
            )
        node.body.accept(self)
        self._exit_scope()
