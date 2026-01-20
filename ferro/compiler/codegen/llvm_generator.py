"""LLVM IR code generator for the Ferro compiler."""

from typing import Optional

from llvmlite import ir

from ferro.compiler.ast import (
    ASTVisitor,
    ArrayExpr,
    AssignmentExpr,
    BinaryOp,
    BlockExpr,
    BoolLiteral,
    CallExpr,
    CastExpr,
    ExpressionStatement,
    FieldAccess,
    FloatLiteral,
    ForStatement,
    FunctionDef,
    Identifier,
    IfExpr,
    ImplBlock,
    IndexAccess,
    IntegerLiteral,
    LetStatement,
    MethodCall,
    PathExpression,
    Program,
    ReturnStatement,
    StringLiteral,
    StructDef,
    StructExpr,
    UnaryOp,
    WhileStatement,
)
from ferro.compiler.semantic import (
    BOOL_TYPE,
    F32_TYPE,
    F64_TYPE,
    I8_TYPE,
    I16_TYPE,
    I32_TYPE,
    I64_TYPE,
    U8_TYPE,
    U16_TYPE,
    U32_TYPE,
    U64_TYPE,
    VOID_TYPE,
    StructSymbol,
    SymbolTable,
    Type,
    TypeKind,
)


class LLVMCodeGenerator(ASTVisitor):
    """Generates LLVM IR from the Ferro AST."""

    def __init__(self, symbol_table: SymbolTable, module_name: str = "ferro_module") -> None:
        self.symbol_table = symbol_table
        self.module = ir.Module(name=module_name)
        self.module.triple = "x86_64-unknown-linux-gnu"  # Default target

        # Current function being compiled
        self.current_function: Optional[ir.Function] = None
        self.builder: Optional[ir.IRBuilder] = None

        # Variable storage (name -> alloca instruction)
        self.variables: dict[str, ir.AllocaInstr] = {}

        # Struct type cache
        self.struct_types: dict[str, ir.IdentifiedStructType] = {}

        # Function cache
        self.functions: dict[str, ir.Function] = {}

        # String literals cache
        self.string_literals: dict[str, ir.GlobalVariable] = {}
        self._string_counter = 0

    def generate(self, program: Program) -> ir.Module:
        """Generate LLVM IR for the program."""
        # First pass: declare structs
        self._declare_structs(program)

        # Second pass: declare functions
        self._declare_functions(program)

        # Third pass: generate function bodies
        program.accept(self)

        return self.module

    def _declare_structs(self, program: Program) -> None:
        """Declare all struct types."""
        for item in program.items:
            if isinstance(item, StructDef):
                struct = self.symbol_table.resolve_struct(item.name)
                if struct is not None:
                    self._create_struct_type(item.name, struct)

    def _create_struct_type(self, name: str, struct: StructSymbol) -> ir.IdentifiedStructType:
        """Create an LLVM struct type."""
        if name in self.struct_types:
            return self.struct_types[name]

        struct_type = self.module.context.get_identified_type(name)
        field_types = [self._get_llvm_type(t) for t in struct.fields.values()]
        struct_type.set_body(*field_types)
        self.struct_types[name] = struct_type
        return struct_type

    def _declare_functions(self, program: Program) -> None:
        """Declare all functions."""
        for item in program.items:
            if isinstance(item, FunctionDef):
                self._declare_function(item)
            elif isinstance(item, ImplBlock):
                for method in item.methods:
                    self._declare_method(item.target_type, method)

    def _declare_function(self, node: FunctionDef) -> ir.Function:
        """Declare a function."""
        func_symbol = self.symbol_table.resolve_function(node.name)
        if func_symbol is None:
            raise RuntimeError(f"Function '{node.name}' not found in symbol table")

        # Get parameter types
        param_types = [self._get_llvm_type(t) for t in func_symbol.param_types]

        # Get return type
        return_type = self._get_llvm_type(func_symbol.return_type or VOID_TYPE)

        # Create function type
        func_type = ir.FunctionType(return_type, param_types)

        # Create function
        func = ir.Function(self.module, func_type, name=node.name)

        # Set parameter names
        for i, param in enumerate(node.parameters):
            func.args[i].name = param.name

        self.functions[node.name] = func
        return func

    def _declare_method(self, struct_name: str, node: FunctionDef) -> ir.Function:
        """Declare a method."""
        struct = self.symbol_table.resolve_struct(struct_name)
        if struct is None:
            raise RuntimeError(f"Struct '{struct_name}' not found")

        method = struct.methods.get(node.name)
        if method is None:
            raise RuntimeError(f"Method '{node.name}' not found")

        # Build parameter types (including self if present)
        param_types: list[ir.Type] = []

        if method.self_param is not None:
            struct_type = self.struct_types.get(struct_name)
            if struct_type is None:
                raise RuntimeError(f"Struct type '{struct_name}' not created")

            if method.self_param == "self":
                # Pass by value (copy)
                param_types.append(struct_type)
            else:
                # Pass by reference (&self or &mut self)
                param_types.append(struct_type.as_pointer())

        for t in method.param_types:
            param_types.append(self._get_llvm_type(t))

        # Get return type
        return_type = self._get_llvm_type(method.return_type or VOID_TYPE)

        # Create function type
        func_type = ir.FunctionType(return_type, param_types)

        # Create function with mangled name
        mangled_name = f"{struct_name}_{node.name}"
        func = ir.Function(self.module, func_type, name=mangled_name)

        # Set parameter names
        arg_index = 0
        if method.self_param is not None:
            func.args[arg_index].name = "self"
            arg_index += 1

        for param in node.parameters:
            func.args[arg_index].name = param.name
            arg_index += 1

        self.functions[mangled_name] = func
        return func

    def _get_llvm_type(self, ferro_type: Type) -> ir.Type:
        """Convert a Ferro type to an LLVM type."""
        if ferro_type.kind == TypeKind.VOID:
            return ir.VoidType()
        elif ferro_type.kind == TypeKind.PRIMITIVE:
            return self._get_primitive_type(ferro_type.name)
        elif ferro_type.kind == TypeKind.ARRAY:
            elem_type = self._get_llvm_type(ferro_type.element_type or I32_TYPE)
            return ir.ArrayType(elem_type, ferro_type.size)
        elif ferro_type.kind == TypeKind.REFERENCE:
            elem_type = self._get_llvm_type(ferro_type.element_type or I32_TYPE)
            return elem_type.as_pointer()
        elif ferro_type.kind == TypeKind.POINTER:
            elem_type = self._get_llvm_type(ferro_type.element_type or I8_TYPE)
            return elem_type.as_pointer()
        elif ferro_type.kind == TypeKind.STRUCT:
            struct_type = self.struct_types.get(ferro_type.name)
            if struct_type is not None:
                return struct_type
            # Fallback: create opaque struct
            return self.module.context.get_identified_type(ferro_type.name)
        else:
            # Default to i32
            return ir.IntType(32)

    def _get_primitive_type(self, name: str) -> ir.Type:
        """Get LLVM type for a primitive type name."""
        type_map: dict[str, ir.Type] = {
            "bool": ir.IntType(1),
            "char": ir.IntType(8),
            "i8": ir.IntType(8),
            "i16": ir.IntType(16),
            "i32": ir.IntType(32),
            "i64": ir.IntType(64),
            "u8": ir.IntType(8),
            "u16": ir.IntType(16),
            "u32": ir.IntType(32),
            "u64": ir.IntType(64),
            "f32": ir.FloatType(),
            "f64": ir.DoubleType(),
        }
        return type_map.get(name, ir.IntType(32))

    def _create_entry_block_alloca(self, name: str, llvm_type: ir.Type) -> ir.AllocaInstr:
        """Create an alloca in the entry block of the current function."""
        if self.current_function is None or self.builder is None:
            raise RuntimeError("No current function")

        # Save current position
        current_block = self.builder.block

        # Go to entry block
        entry_block = self.current_function.entry_basic_block
        if entry_block.instructions:
            # Insert before first instruction
            self.builder.position_before(entry_block.instructions[0])
        else:
            self.builder.position_at_end(entry_block)

        # Create alloca
        alloca = self.builder.alloca(llvm_type, name=name)

        # Restore position
        self.builder.position_at_end(current_block)

        return alloca

    # Visitor methods

    def visit_program(self, node: Program) -> None:
        for item in node.items:
            item.accept(self)

    def visit_function_def(self, node: FunctionDef) -> None:
        func = self.functions.get(node.name)
        if func is None:
            return

        # Create entry block
        entry_block = func.append_basic_block(name="entry")
        self.builder = ir.IRBuilder(entry_block)
        self.current_function = func
        self.variables = {}

        # Allocate parameters
        func_symbol = self.symbol_table.resolve_function(node.name)
        if func_symbol is not None:
            for i, param in enumerate(node.parameters):
                param_type = func_symbol.param_types[i] if i < len(func_symbol.param_types) else I32_TYPE
                llvm_type = self._get_llvm_type(param_type)
                alloca = self._create_entry_block_alloca(param.name, llvm_type)
                self.builder.store(func.args[i], alloca)
                self.variables[param.name] = alloca

        # Generate body
        node.body.accept(self)

        # Add implicit return if needed
        if not self.builder.block.is_terminated:
            if func.return_value.type == ir.VoidType():
                self.builder.ret_void()
            else:
                # Return zero/default value
                self.builder.ret(ir.Constant(func.return_value.type, 0))

        self.current_function = None
        self.builder = None

    def visit_struct_def(self, node: StructDef) -> None:
        # Already handled in _declare_structs
        pass

    def visit_impl_block(self, node: ImplBlock) -> None:
        struct = self.symbol_table.resolve_struct(node.target_type)
        if struct is None:
            return

        for method in node.methods:
            self._generate_method(node.target_type, method)

    def _generate_method(self, struct_name: str, node: FunctionDef) -> None:
        """Generate code for a method."""
        mangled_name = f"{struct_name}_{node.name}"
        func = self.functions.get(mangled_name)
        if func is None:
            return

        struct = self.symbol_table.resolve_struct(struct_name)
        if struct is None:
            return

        method = struct.methods.get(node.name)
        if method is None:
            return

        # Create entry block
        entry_block = func.append_basic_block(name="entry")
        self.builder = ir.IRBuilder(entry_block)
        self.current_function = func
        self.variables = {}

        # Handle self parameter
        arg_index = 0
        if method.self_param is not None:
            self_type = self.struct_types.get(struct_name)
            if self_type is not None:
                if method.self_param == "self":
                    # Value self - allocate and copy
                    alloca = self._create_entry_block_alloca("self", self_type)
                    self.builder.store(func.args[arg_index], alloca)
                    self.variables["self"] = alloca
                else:
                    # Reference self - store pointer directly
                    alloca = self._create_entry_block_alloca("self", self_type.as_pointer())
                    self.builder.store(func.args[arg_index], alloca)
                    self.variables["self"] = alloca
                arg_index += 1

        # Allocate other parameters
        for i, param in enumerate(node.parameters):
            param_type = method.param_types[i] if i < len(method.param_types) else I32_TYPE
            llvm_type = self._get_llvm_type(param_type)
            alloca = self._create_entry_block_alloca(param.name, llvm_type)
            self.builder.store(func.args[arg_index], alloca)
            self.variables[param.name] = alloca
            arg_index += 1

        # Generate body
        node.body.accept(self)

        # Add implicit return if needed
        if not self.builder.block.is_terminated:
            if func.return_value.type == ir.VoidType():
                self.builder.ret_void()
            else:
                self.builder.ret(ir.Constant(func.return_value.type, 0))

        self.current_function = None
        self.builder = None

    def visit_block_expr(self, node: BlockExpr) -> ir.Value:
        result: ir.Value = ir.Constant(ir.IntType(32), 0)

        for stmt in node.statements:
            stmt.accept(self)

        if node.final_expr is not None:
            result = node.final_expr.accept(self)  # type: ignore

        return result

    def visit_let_statement(self, node: LetStatement) -> None:
        if self.builder is None:
            return

        # Determine type
        if node.initializer is not None:
            init_value = node.initializer.accept(self)  # type: ignore
            llvm_type = init_value.type
        else:
            # Use type annotation
            from ferro.compiler.semantic import type_from_node

            ferro_type = type_from_node(node.type_annotation, self.symbol_table) if node.type_annotation else I32_TYPE
            llvm_type = self._get_llvm_type(ferro_type)
            init_value = ir.Constant(llvm_type, 0)

        # Allocate variable
        alloca = self._create_entry_block_alloca(node.name, llvm_type)
        self.builder.store(init_value, alloca)
        self.variables[node.name] = alloca

    def visit_return_statement(self, node: ReturnStatement) -> None:
        if self.builder is None:
            return

        if node.value is not None:
            value = node.value.accept(self)  # type: ignore
            self.builder.ret(value)
        else:
            self.builder.ret_void()

    def visit_expression_statement(self, node: ExpressionStatement) -> None:
        node.expression.accept(self)

    def visit_while_statement(self, node: WhileStatement) -> None:
        if self.builder is None or self.current_function is None:
            return

        # Create blocks
        cond_block = self.current_function.append_basic_block(name="while.cond")
        body_block = self.current_function.append_basic_block(name="while.body")
        end_block = self.current_function.append_basic_block(name="while.end")

        # Jump to condition
        self.builder.branch(cond_block)

        # Condition block
        self.builder.position_at_end(cond_block)
        cond_value = node.condition.accept(self)  # type: ignore
        self.builder.cbranch(cond_value, body_block, end_block)

        # Body block
        self.builder.position_at_end(body_block)
        node.body.accept(self)
        if not self.builder.block.is_terminated:
            self.builder.branch(cond_block)

        # End block
        self.builder.position_at_end(end_block)

    def visit_for_statement(self, node: ForStatement) -> None:
        # For now, simplified implementation
        # TODO: Implement proper iterator support
        pass

    def visit_if_expr(self, node: IfExpr) -> ir.Value:
        if self.builder is None or self.current_function is None:
            return ir.Constant(ir.IntType(32), 0)

        # Evaluate condition
        cond_value = node.condition.accept(self)  # type: ignore

        # Create blocks
        then_block = self.current_function.append_basic_block(name="if.then")
        else_block = self.current_function.append_basic_block(name="if.else")
        merge_block = self.current_function.append_basic_block(name="if.merge")

        self.builder.cbranch(cond_value, then_block, else_block)

        # Then block
        self.builder.position_at_end(then_block)
        then_value = node.then_branch.accept(self)  # type: ignore
        then_terminated = self.builder.block.is_terminated
        if not then_terminated:
            self.builder.branch(merge_block)
        then_block = self.builder.block

        # Else block
        self.builder.position_at_end(else_block)
        if node.else_branch is not None:
            else_value = node.else_branch.accept(self)  # type: ignore
        else:
            else_value = ir.Constant(ir.IntType(32), 0)
        else_terminated = self.builder.block.is_terminated
        if not else_terminated:
            self.builder.branch(merge_block)
        else_block = self.builder.block

        # Merge block
        self.builder.position_at_end(merge_block)

        # If both branches return values, create a phi node
        if not then_terminated and not else_terminated and then_value.type != ir.VoidType():
            phi = self.builder.phi(then_value.type, name="if.result")
            phi.add_incoming(then_value, then_block)
            phi.add_incoming(else_value, else_block)
            return phi

        return ir.Constant(ir.IntType(32), 0)

    # Expression visitors

    def visit_integer_literal(self, node: IntegerLiteral) -> ir.Value:
        return ir.Constant(ir.IntType(32), node.value)

    def visit_float_literal(self, node: FloatLiteral) -> ir.Value:
        return ir.Constant(ir.DoubleType(), node.value)

    def visit_bool_literal(self, node: BoolLiteral) -> ir.Value:
        return ir.Constant(ir.IntType(1), 1 if node.value else 0)

    def visit_string_literal(self, node: StringLiteral) -> ir.Value:
        # Create a global string constant
        string_val = node.value + "\0"
        string_type = ir.ArrayType(ir.IntType(8), len(string_val))

        if node.value in self.string_literals:
            global_str = self.string_literals[node.value]
        else:
            global_str = ir.GlobalVariable(self.module, string_type, name=f".str.{self._string_counter}")
            global_str.global_constant = True
            global_str.initializer = ir.Constant(string_type, bytearray(string_val.encode("utf-8")))
            self.string_literals[node.value] = global_str
            self._string_counter += 1

        # Return pointer to first element
        if self.builder is not None:
            return self.builder.gep(
                global_str,
                [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), 0)],
                name="str.ptr",
            )
        return global_str

    def visit_identifier(self, node: Identifier) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        alloca = self.variables.get(node.name)
        if alloca is not None:
            return self.builder.load(alloca, name=node.name)

        # Could be a function
        func = self.functions.get(node.name)
        if func is not None:
            return func

        return ir.Constant(ir.IntType(32), 0)

    def visit_path_expression(self, node: PathExpression) -> ir.Value:
        # Handle Type::method paths
        if len(node.segments) >= 2:
            mangled_name = f"{node.segments[0]}_{node.segments[1]}"
            func = self.functions.get(mangled_name)
            if func is not None:
                return func

        return ir.Constant(ir.IntType(32), 0)

    def visit_binary_op(self, node: BinaryOp) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        left = node.left.accept(self)  # type: ignore
        right = node.right.accept(self)  # type: ignore

        # Handle different operator types
        if node.operator == "+":
            if isinstance(left.type, ir.IntType):
                return self.builder.add(left, right, name="addtmp")
            else:
                return self.builder.fadd(left, right, name="addtmp")
        elif node.operator == "-":
            if isinstance(left.type, ir.IntType):
                return self.builder.sub(left, right, name="subtmp")
            else:
                return self.builder.fsub(left, right, name="subtmp")
        elif node.operator == "*":
            if isinstance(left.type, ir.IntType):
                return self.builder.mul(left, right, name="multmp")
            else:
                return self.builder.fmul(left, right, name="multmp")
        elif node.operator == "/":
            if isinstance(left.type, ir.IntType):
                return self.builder.sdiv(left, right, name="divtmp")
            else:
                return self.builder.fdiv(left, right, name="divtmp")
        elif node.operator == "%":
            return self.builder.srem(left, right, name="modtmp")
        elif node.operator == "==":
            if isinstance(left.type, ir.IntType):
                return self.builder.icmp_signed("==", left, right, name="eqtmp")
            else:
                return self.builder.fcmp_ordered("==", left, right, name="eqtmp")
        elif node.operator == "!=":
            if isinstance(left.type, ir.IntType):
                return self.builder.icmp_signed("!=", left, right, name="netmp")
            else:
                return self.builder.fcmp_ordered("!=", left, right, name="netmp")
        elif node.operator == "<":
            if isinstance(left.type, ir.IntType):
                return self.builder.icmp_signed("<", left, right, name="lttmp")
            else:
                return self.builder.fcmp_ordered("<", left, right, name="lttmp")
        elif node.operator == "<=":
            if isinstance(left.type, ir.IntType):
                return self.builder.icmp_signed("<=", left, right, name="letmp")
            else:
                return self.builder.fcmp_ordered("<=", left, right, name="letmp")
        elif node.operator == ">":
            if isinstance(left.type, ir.IntType):
                return self.builder.icmp_signed(">", left, right, name="gttmp")
            else:
                return self.builder.fcmp_ordered(">", left, right, name="gttmp")
        elif node.operator == ">=":
            if isinstance(left.type, ir.IntType):
                return self.builder.icmp_signed(">=", left, right, name="getmp")
            else:
                return self.builder.fcmp_ordered(">=", left, right, name="getmp")
        elif node.operator == "&&":
            return self.builder.and_(left, right, name="andtmp")
        elif node.operator == "||":
            return self.builder.or_(left, right, name="ortmp")
        elif node.operator == "&":
            return self.builder.and_(left, right, name="bitandtmp")
        elif node.operator == "|":
            return self.builder.or_(left, right, name="bitortmp")
        elif node.operator == "^":
            return self.builder.xor(left, right, name="xortmp")
        elif node.operator == "<<":
            return self.builder.shl(left, right, name="shltmp")
        elif node.operator == ">>":
            return self.builder.ashr(left, right, name="shrtmp")

        return ir.Constant(ir.IntType(32), 0)

    def visit_unary_op(self, node: UnaryOp) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        operand = node.operand.accept(self)  # type: ignore

        if node.operator == "-":
            if isinstance(operand.type, ir.IntType):
                return self.builder.neg(operand, name="negtmp")
            else:
                return self.builder.fneg(operand, name="negtmp")
        elif node.operator == "!":
            return self.builder.not_(operand, name="nottmp")
        elif node.operator == "~":
            return self.builder.not_(operand, name="bitnottmp")
        elif node.operator == "&" or node.operator == "&mut":
            # Get address of operand
            if isinstance(node.operand, Identifier):
                alloca = self.variables.get(node.operand.name)
                if alloca is not None:
                    return alloca
        elif node.operator == "*":
            # Dereference
            return self.builder.load(operand, name="dereftmp")

        return operand

    def visit_assignment_expr(self, node: AssignmentExpr) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        value = node.value.accept(self)  # type: ignore

        if isinstance(node.target, Identifier):
            alloca = self.variables.get(node.target.name)
            if alloca is not None:
                if node.operator == "=":
                    self.builder.store(value, alloca)
                elif node.operator == "+=":
                    old_val = self.builder.load(alloca)
                    new_val = self.builder.add(old_val, value)
                    self.builder.store(new_val, alloca)
                elif node.operator == "-=":
                    old_val = self.builder.load(alloca)
                    new_val = self.builder.sub(old_val, value)
                    self.builder.store(new_val, alloca)
                elif node.operator == "*=":
                    old_val = self.builder.load(alloca)
                    new_val = self.builder.mul(old_val, value)
                    self.builder.store(new_val, alloca)
                elif node.operator == "/=":
                    old_val = self.builder.load(alloca)
                    new_val = self.builder.sdiv(old_val, value)
                    self.builder.store(new_val, alloca)

        return value

    def visit_field_access(self, node: FieldAccess) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        obj = node.object.accept(self)  # type: ignore

        # Get struct type
        if isinstance(obj.type, ir.PointerType):
            struct_type = obj.type.pointee
        else:
            struct_type = obj.type

        if not isinstance(struct_type, ir.IdentifiedStructType):
            return ir.Constant(ir.IntType(32), 0)

        # Get field index
        struct_symbol = self.symbol_table.resolve_struct(struct_type.name)
        if struct_symbol is None:
            return ir.Constant(ir.IntType(32), 0)

        field_names = list(struct_symbol.fields.keys())
        if node.field not in field_names:
            return ir.Constant(ir.IntType(32), 0)

        field_index = field_names.index(node.field)

        # If obj is a pointer, use GEP
        if isinstance(obj.type, ir.PointerType):
            ptr = self.builder.gep(
                obj,
                [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), field_index)],
                name=f"{node.field}.ptr",
            )
            return self.builder.load(ptr, name=node.field)
        else:
            # Extract from value
            return self.builder.extract_value(obj, field_index, name=node.field)

    def visit_index_access(self, node: IndexAccess) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        array = node.object.accept(self)  # type: ignore
        index = node.index.accept(self)  # type: ignore

        # GEP into array
        if isinstance(array.type, ir.PointerType):
            ptr = self.builder.gep(array, [index], name="idx.ptr")
            return self.builder.load(ptr, name="idx.val")

        return ir.Constant(ir.IntType(32), 0)

    def visit_call_expr(self, node: CallExpr) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        callee = node.callee.accept(self)  # type: ignore
        args = [arg.accept(self) for arg in node.arguments]  # type: ignore

        if isinstance(callee, ir.Function):
            return self.builder.call(callee, args, name="calltmp")

        return ir.Constant(ir.IntType(32), 0)

    def visit_method_call(self, node: MethodCall) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        obj = node.object.accept(self)  # type: ignore

        # Determine struct type
        if isinstance(obj.type, ir.PointerType):
            struct_type = obj.type.pointee
        else:
            struct_type = obj.type

        if not isinstance(struct_type, ir.IdentifiedStructType):
            return ir.Constant(ir.IntType(32), 0)

        # Get method
        mangled_name = f"{struct_type.name}_{node.method}"
        func = self.functions.get(mangled_name)
        if func is None:
            return ir.Constant(ir.IntType(32), 0)

        # Build arguments (self + others)
        args: list[ir.Value] = []

        # Handle self
        struct_symbol = self.symbol_table.resolve_struct(struct_type.name)
        if struct_symbol is not None:
            method = struct_symbol.methods.get(node.method)
            if method is not None and method.self_param is not None:
                if method.self_param == "self":
                    # Pass by value - need to load if pointer
                    if isinstance(obj.type, ir.PointerType):
                        args.append(self.builder.load(obj))
                    else:
                        args.append(obj)
                else:
                    # Pass by reference - need pointer
                    if isinstance(obj.type, ir.PointerType):
                        args.append(obj)
                    else:
                        # Need to create temporary alloca
                        alloca = self._create_entry_block_alloca("tmp", obj.type)
                        self.builder.store(obj, alloca)
                        args.append(alloca)

        # Add other arguments
        for arg in node.arguments:
            args.append(arg.accept(self))  # type: ignore

        return self.builder.call(func, args, name="methodcall")

    def visit_array_expr(self, node: ArrayExpr) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        if node.repeat_value is not None and node.repeat_count is not None:
            elem_value = node.repeat_value.accept(self)  # type: ignore
            elements = [elem_value] * node.repeat_count
            array_type = ir.ArrayType(elem_value.type, node.repeat_count)
            return ir.Constant(array_type, elements)

        if not node.elements:
            return ir.Constant(ir.ArrayType(ir.IntType(32), 0), [])

        elements = [elem.accept(self) for elem in node.elements]  # type: ignore
        array_type = ir.ArrayType(elements[0].type, len(elements))
        return ir.Constant(array_type, elements)

    def visit_struct_expr(self, node: StructExpr) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        struct_type = self.struct_types.get(node.struct_name)
        if struct_type is None:
            return ir.Constant(ir.IntType(32), 0)

        struct_symbol = self.symbol_table.resolve_struct(node.struct_name)
        if struct_symbol is None:
            return ir.Constant(ir.IntType(32), 0)

        # Allocate struct
        alloca = self._create_entry_block_alloca(f"{node.struct_name}.tmp", struct_type)

        # Initialize fields
        field_names = list(struct_symbol.fields.keys())
        for field_name, value_expr in node.fields:
            if field_name in field_names:
                field_index = field_names.index(field_name)
                value = value_expr.accept(self)  # type: ignore
                ptr = self.builder.gep(
                    alloca,
                    [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), field_index)],
                )
                self.builder.store(value, ptr)

        return self.builder.load(alloca, name=node.struct_name)

    def visit_cast_expr(self, node: CastExpr) -> ir.Value:
        if self.builder is None:
            return ir.Constant(ir.IntType(32), 0)

        value = node.expr.accept(self)  # type: ignore

        from ferro.compiler.semantic import type_from_node

        target_type = type_from_node(node.target_type, self.symbol_table)
        llvm_target = self._get_llvm_type(target_type)

        # Integer to integer
        if isinstance(value.type, ir.IntType) and isinstance(llvm_target, ir.IntType):
            if value.type.width < llvm_target.width:
                return self.builder.sext(value, llvm_target, name="casttmp")
            elif value.type.width > llvm_target.width:
                return self.builder.trunc(value, llvm_target, name="casttmp")
            return value

        # Integer to float
        if isinstance(value.type, ir.IntType) and isinstance(llvm_target, (ir.FloatType, ir.DoubleType)):
            return self.builder.sitofp(value, llvm_target, name="casttmp")

        # Float to integer
        if isinstance(value.type, (ir.FloatType, ir.DoubleType)) and isinstance(llvm_target, ir.IntType):
            return self.builder.fptosi(value, llvm_target, name="casttmp")

        # Float to float
        if isinstance(value.type, ir.FloatType) and isinstance(llvm_target, ir.DoubleType):
            return self.builder.fpext(value, llvm_target, name="casttmp")
        if isinstance(value.type, ir.DoubleType) and isinstance(llvm_target, ir.FloatType):
            return self.builder.fptrunc(value, llvm_target, name="casttmp")

        return value


def generate_ir(program: Program, symbol_table: SymbolTable, module_name: str = "ferro_module") -> ir.Module:
    """Generate LLVM IR for a program."""
    generator = LLVMCodeGenerator(symbol_table, module_name)
    return generator.generate(program)
