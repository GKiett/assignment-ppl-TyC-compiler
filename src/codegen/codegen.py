"""
Code generator for TyC.
AST -> Jasmin code generator.
"""

import os
from typing import Any, Optional

from ..utils.nodes import *
from ..utils.visitor import BaseVisitor
from .emitter import *
from .frame import *
from .io import IO_SYMBOL_LIST
from .utils import *


class StringArrayType:
    """Marker type for JVM main(String[] args)."""
    pass


class CodeGenerator(BaseVisitor):
    def __init__(self):
        self.emit: Optional[Emitter] = None
        self.functions: dict[str, Symbol] = {}
        self.structs: dict[str, StructDecl] = {}
        self.struct_fields: dict[str, list[MemberDecl]] = {}
        self.class_name = "TyC"
        self.current_return_type = VoidType()

    # ============================================================
    # Basic helpers
    # ============================================================

    def _same_type(self, a, b) -> bool:
        if type(a) is type(b):
            if isinstance(a, StructType):
                return a.struct_name == b.struct_name
            return True
        return False

    def _is_numeric(self, typ) -> bool:
        return is_int_type(typ) or is_float_type(typ)

    def _lookup_symbol(self, name: str, sym_list: list[Symbol]) -> Symbol:
        for sym in reversed(sym_list):
            if sym.name == name:
                return sym
        raise RuntimeError(f"Undeclared symbol: {name}")

    def _lookup_symbol_or_none(self, name: str, sym_list: list[Symbol]):
        for sym in reversed(sym_list):
            if sym.name == name:
                return sym
        return None

    def _get_struct_name(self, typ) -> str:
        if isinstance(typ, StructType):
            return typ.struct_name
        if hasattr(typ, "struct_name"):
            return typ.struct_name
        raise RuntimeError(f"Not a struct type: {typ}")

    def _get_member_type(self, struct_type, member_name: str):
        struct_name = self._get_struct_name(struct_type)
        for mem in self.struct_fields.get(struct_name, []):
            if mem.name == member_name:
                return mem.member_type
        raise RuntimeError(f"Unknown member {member_name} in struct {struct_name}")

    def _infer_type(self, node: Expr, o: Access):
        if isinstance(node, IntLiteral):
            return IntType()

        if isinstance(node, FloatLiteral):
            return FloatType()

        if isinstance(node, StringLiteral):
            return StringType()

        if isinstance(node, Identifier):
            sym = self._lookup_symbol(node.name, o.sym)
            return sym.type

        if isinstance(node, AssignExpr):
            if isinstance(node.lhs, Identifier):
                lhs_sym = self._lookup_symbol_or_none(node.lhs.name, o.sym)
                rhs_type = self._infer_type(node.rhs, o)
                if lhs_sym is not None and lhs_sym.type is None:
                    lhs_sym.type = rhs_type
                return lhs_sym.type if lhs_sym else rhs_type

            if isinstance(node.lhs, MemberAccess):
                return self._infer_type(node.lhs, o)

            return self._infer_type(node.rhs, o)

        if isinstance(node, FuncCall):
            fn_sym = self.functions[node.name]
            fn_type = fn_sym.type
            return fn_type.return_type

        if isinstance(node, BinaryOp):
            if node.operator in ["+", "-", "*", "/", "%"]:
                lt = self._infer_type(node.left, o)
                rt = self._infer_type(node.right, o)
                if is_float_type(lt) or is_float_type(rt):
                    return FloatType()
                return IntType()

            if node.operator in ["<", "<=", ">", ">=", "==", "!=", "&&", "||"]:
                return IntType()

        if isinstance(node, PrefixOp):
            if node.operator == "!":
                return IntType()
            return self._infer_type(node.operand, o)

        if isinstance(node, PostfixOp):
            return self._infer_type(node.operand, o)

        if isinstance(node, MemberAccess):
            obj_type = self._infer_type(node.obj, o)
            return self._get_member_type(obj_type, node.member)

        if isinstance(node, StructLiteral):
            raise RuntimeError("Cannot infer struct literal type without expected struct type")

        return IntType()

    def _ensure_type(self, code: str, from_type, to_type, frame: Frame) -> str:
        if from_type is None or to_type is None:
            return code

        if is_int_type(from_type) and is_float_type(to_type):
            return code + self.emit.emit_i2f(frame)

        return code

    def _default_value_code(self, typ, frame: Frame) -> str:
        if typ is None:
            typ = IntType()

        if is_int_type(typ):
            return self.emit.emit_push_iconst(0, frame)

        if is_float_type(typ):
            return self.emit.emit_push_fconst("0.0", frame)

        if is_string_type(typ):
            return self.emit.emit_push_const("", StringType(), frame)

        if is_struct_type(typ):
            return self.emit.emit_new_instance(self._get_struct_name(typ), frame)

        return self.emit.emit_push_iconst(0, frame)

    def _raw(self, s: str) -> str:
        return s

    def _stmt_guaranteed_return(self, stmt: Stmt) -> bool:
        if isinstance(stmt, ReturnStmt):
            return True

        if isinstance(stmt, BlockStmt):
            for s in stmt.statements:
                if self._stmt_guaranteed_return(s):
                    return True
            return False

        if isinstance(stmt, IfStmt):
            return (
                stmt.else_stmt is not None
                and self._stmt_guaranteed_return(stmt.then_stmt)
                and self._stmt_guaranteed_return(stmt.else_stmt)
            )

        return False
    
    def _gen_struct_copy(self, src_code: str, struct_type, frame: Frame):
        struct_name = self._get_struct_name(struct_type)

        code = ""
        code += self.emit.emit_new(struct_name, frame)      # stack: newobj
        code += self.emit.emit_dup(frame)                   # stack: newobj newobj
        code += src_code                                    # stack: newobj newobj src
        code += f"\tinvokespecial {struct_name}/<init>(L{struct_name};)V\n"

        # invokespecial consumes: objectref-for-init + arg
        # stack còn lại: newobj
        frame.pop()
        frame.pop()

        return code
    
    def _gen_struct_copy_inline(self, src_code: str, src_type, frame: Frame):
        """
        Generate code that evaluates src_code once, then creates a fresh struct object
        and copies fields from source into target.

        Final stack: copied struct object
        """
        struct_name = self._get_struct_name(src_type)
        fields = self.struct_fields[struct_name]

        src_idx = frame.get_new_index()

        code = ""

        # Evaluate source once, save it to a hidden local.
        # src_code leaves source object on stack.
        code += src_code
        code += self.emit.emit_write_var(
            f"__src_{src_idx}",
            src_type,
            src_idx,
            frame,
        )

        # Create fresh target object using default constructor.
        code += self.emit.emit_new_instance(struct_name, frame)

        for field in fields:
            field_type = field.member_type
            field_lexeme = f"{struct_name}/{field.name}"

            code += self.emit.emit_dup(frame)  # keep target object for final result

            if is_struct_type(field_type):
                # Load source.field, then recursively copy that nested struct.
                code += self.emit.emit_read_var(
                    f"__src_{src_idx}",
                    src_type,
                    src_idx,
                    frame,
                )
                code += self.emit.emit_get_field(field_lexeme, field_type, frame)
                code += self._gen_struct_copy_inline_from_stack(field_type, frame)
            else:
                # Primitive/string field: direct value copy.
                code += self.emit.emit_read_var(
                    f"__src_{src_idx}",
                    src_type,
                    src_idx,
                    frame,
                )
                code += self.emit.emit_get_field(field_lexeme, field_type, frame)

            code += self.emit.emit_put_field(field_lexeme, field_type, frame)

        return code, src_type


    def _gen_struct_copy_inline_from_stack(self, src_type, frame: Frame):
        """
        Source struct object is already on stack.
        Final stack: copied struct object
        """
        struct_name = self._get_struct_name(src_type)
        fields = self.struct_fields[struct_name]

        src_idx = frame.get_new_index()

        code = ""

        code += self.emit.emit_write_var(
            f"__src_{src_idx}",
            src_type,
            src_idx,
            frame,
        )

        code += self.emit.emit_new_instance(struct_name, frame)

        for field in fields:
            field_type = field.member_type
            field_lexeme = f"{struct_name}/{field.name}"

            code += self.emit.emit_dup(frame)

            if is_struct_type(field_type):
                code += self.emit.emit_read_var(
                    f"__src_{src_idx}",
                    src_type,
                    src_idx,
                    frame,
                )
                code += self.emit.emit_get_field(field_lexeme, field_type, frame)
                code += self._gen_struct_copy_inline_from_stack(field_type, frame)
            else:
                code += self.emit.emit_read_var(
                    f"__src_{src_idx}",
                    src_type,
                    src_idx,
                    frame,
                )
                code += self.emit.emit_get_field(field_lexeme, field_type, frame)

            code += self.emit.emit_put_field(field_lexeme, field_type, frame)

        return code
    # ============================================================
    # Pre-inference pass
    # ============================================================

    def _lookup_env(self, env_stack: list[dict[str, Any]], name: str):
        for scope in reversed(env_stack):
            if name in scope:
                val = scope[name]
                if isinstance(val, tuple):
                    return val[0]
                return val
        return None

    def _assign_env(self, env_stack: list[dict[str, Any]], name: str, typ):
        for scope in reversed(env_stack):
            if name in scope:
                val = scope[name]

                if isinstance(val, tuple):
                    _, decl_node = val
                    scope[name] = (typ, decl_node)

                    if decl_node is not None and decl_node.var_type is None:
                        decl_node.var_type = typ
                else:
                    scope[name] = typ
                return

        env_stack[-1][name] = (typ, None)

    def _infer_expr_pre(self, expr: Expr, env_stack: list[dict[str, Any]]):
        if isinstance(expr, IntLiteral):
            return IntType()

        if isinstance(expr, FloatLiteral):
            return FloatType()

        if isinstance(expr, StringLiteral):
            return StringType()

        if isinstance(expr, Identifier):
            typ = self._lookup_env(env_stack, expr.name)
            return typ if typ is not None else IntType()

        if isinstance(expr, FuncCall):
            fn = self.functions.get(expr.name)
            if fn:
                fn_type = fn.type
                for i, arg in enumerate(expr.args):
                    if i < len(fn_type.param_types):
                        expected = fn_type.param_types[i]
                        if isinstance(arg, Identifier) and self._lookup_env(env_stack, arg.name) is None:
                            self._assign_env(env_stack, arg.name, expected)
                        else:
                            self._infer_expr_pre(arg, env_stack)
                return fn_type.return_type
            return IntType()

        if isinstance(expr, BinaryOp):
            lt = self._infer_expr_pre(expr.left, env_stack)
            rt = self._infer_expr_pre(expr.right, env_stack)

            if expr.operator in ["+", "-", "*", "/", "%"]:
                if is_float_type(lt) or is_float_type(rt):
                    return FloatType()
                return IntType()

            if expr.operator in ["<", "<=", ">", ">=", "==", "!=", "&&", "||"]:
                return IntType()

            return IntType()

        if isinstance(expr, PrefixOp):
            return self._infer_expr_pre(expr.operand, env_stack)

        if isinstance(expr, PostfixOp):
            return self._infer_expr_pre(expr.operand, env_stack)

        if isinstance(expr, MemberAccess):
            obj_type = self._infer_expr_pre(expr.obj, env_stack)
            return self._get_member_type(obj_type, expr.member)

        if isinstance(expr, AssignExpr):
            rhs_type = self._infer_expr_pre(expr.rhs, env_stack)

            if isinstance(expr.lhs, Identifier):
                old = self._lookup_env(env_stack, expr.lhs.name)
                if old is None:
                    self._assign_env(env_stack, expr.lhs.name, rhs_type)
                return self._lookup_env(env_stack, expr.lhs.name)

            if isinstance(expr.lhs, MemberAccess):
                return self._infer_expr_pre(expr.lhs, env_stack)

            return rhs_type

        if isinstance(expr, StructLiteral):
            return None

        return IntType()

    def _infer_stmt_pre(self, stmt: Stmt, env_stack: list[dict[str, Any]]):
        if isinstance(stmt, VarDecl):
            if stmt.var_type is not None:
                typ = stmt.var_type

                if stmt.init_value is not None:
                    self._infer_expr_pre(stmt.init_value, env_stack)

            elif stmt.init_value is not None:
                typ = self._infer_expr_pre(stmt.init_value, env_stack)
            else:
                typ = None

            stmt.var_type = typ
            env_stack[-1][stmt.name] = (typ, stmt)
            return

        if isinstance(stmt, ExprStmt):
            self._infer_expr_pre(stmt.expr, env_stack)
            return

        if isinstance(stmt, BlockStmt):
            env_stack.append({})
            for s in stmt.statements:
                self._infer_stmt_pre(s, env_stack)
            env_stack.pop()
            return

        if isinstance(stmt, IfStmt):
            self._infer_expr_pre(stmt.condition, env_stack)
            self._infer_stmt_pre(stmt.then_stmt, env_stack)
            if stmt.else_stmt:
                self._infer_stmt_pre(stmt.else_stmt, env_stack)
            return

        if isinstance(stmt, WhileStmt):
            self._infer_expr_pre(stmt.condition, env_stack)
            self._infer_stmt_pre(stmt.body, env_stack)
            return

        if isinstance(stmt, ForStmt):
            env_stack.append({})
            if stmt.init:
                self._infer_stmt_pre(stmt.init, env_stack)
            if stmt.condition:
                self._infer_expr_pre(stmt.condition, env_stack)
            if stmt.update:
                self._infer_expr_pre(stmt.update, env_stack)
            self._infer_stmt_pre(stmt.body, env_stack)
            env_stack.pop()
            return

        if isinstance(stmt, SwitchStmt):
            self._infer_expr_pre(stmt.expr, env_stack)
            env_stack.append({})
            for c in stmt.cases:
                self._infer_expr_pre(c.expr, env_stack)
                for s in c.statements:
                    self._infer_stmt_pre(s, env_stack)
            if stmt.default_case:
                for s in stmt.default_case.statements:
                    self._infer_stmt_pre(s, env_stack)
            env_stack.pop()
            return

        if isinstance(stmt, ReturnStmt):
            if stmt.expr:
                return self._infer_expr_pre(stmt.expr, env_stack)
            return VoidType()

        return None

    def _infer_function_return(self, func: FuncDecl):
        if func.return_type is not None:
            return func.return_type

        env_stack = [{}]
        for p in func.params:
            env_stack[-1][p.name] = p.param_type

        found = self._find_return_type(func.body, env_stack)
        return found if found is not None else VoidType()

    def _find_return_type(self, stmt: Stmt, env_stack: list[dict[str, Any]]):
        if isinstance(stmt, ReturnStmt):
            if stmt.expr is None:
                return VoidType()
            return self._infer_expr_pre(stmt.expr, env_stack)

        if isinstance(stmt, BlockStmt):
            env_stack.append({})
            for s in stmt.statements:
                t = self._find_return_type(s, env_stack)
                if t is not None:
                    env_stack.pop()
                    return t
            env_stack.pop()

        if isinstance(stmt, IfStmt):
            t = self._find_return_type(stmt.then_stmt, env_stack)
            if t is not None:
                return t
            if stmt.else_stmt:
                return self._find_return_type(stmt.else_stmt, env_stack)

        if isinstance(stmt, WhileStmt):
            return self._find_return_type(stmt.body, env_stack)

        return None

    def _pre_infer_program(self, node: Program):
        for decl in node.decls:
            if isinstance(decl, StructDecl):
                self.structs[decl.name] = decl
                self.struct_fields[decl.name] = decl.members

        for io_sym in IO_SYMBOL_LIST:
            self.functions[io_sym.name] = io_sym

        for decl in node.decls:
            if isinstance(decl, FuncDecl):
                ret = decl.return_type if decl.return_type is not None else VoidType()
                param_types = [p.param_type for p in decl.params]
                self.functions[decl.name] = Symbol(
                    decl.name,
                    FunctionType(param_types, ret),
                    CName(self.class_name),
                )

        changed = True
        while changed:
            changed = False
            for decl in node.decls:
                if isinstance(decl, FuncDecl):
                    old_ret = self.functions[decl.name].type.return_type
                    new_ret = self._infer_function_return(decl)
                    if not self._same_type(old_ret, new_ret):
                        self.functions[decl.name].type.return_type = new_ret
                        decl.return_type = new_ret
                        changed = True

        for decl in node.decls:
            if isinstance(decl, FuncDecl):
                env_stack = [{}]
                for p in decl.params:
                    env_stack[-1][p.name] = p.param_type

                for stmt in decl.body.statements:
                    self._infer_stmt_pre(stmt, env_stack)

    # ============================================================
    # Struct class generation
    # ============================================================

    def _jvm_type(self, typ) -> str:
        return self.emit.get_jvm_type(typ)

    def _emit_struct_class(self, decl: StructDecl):
        path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "runtime",
            f"{decl.name}.j",
        )

        lines = []
        lines.append(f".source {decl.name}.java\n")
        lines.append(f".class public {decl.name}\n")
        lines.append(".super java/lang/Object\n\n")

        for mem in decl.members:
            lines.append(f".field public {mem.name} {self._jvm_type(mem.member_type)}\n")

        lines.append("\n.method public <init>()V\n")
        lines.append(".limit stack 10\n")
        lines.append(".limit locals 1\n")
        lines.append("\taload_0\n")
        lines.append("\tinvokespecial java/lang/Object/<init>()V\n")

        for mem in decl.members:
            if is_string_type(mem.member_type):
                lines.append("\taload_0\n")
                lines.append('\tldc ""\n')
                lines.append(
                    f"\tputfield {decl.name}/{mem.name} {self._jvm_type(mem.member_type)}\n"
                )

            elif is_struct_type(mem.member_type):
                struct_name = self._get_struct_name(mem.member_type)
                lines.append("\taload_0\n")
                lines.append(f"\tnew {struct_name}\n")
                lines.append("\tdup\n")
                lines.append(f"\tinvokespecial {struct_name}/<init>()V\n")
                lines.append(
                    f"\tputfield {decl.name}/{mem.name} {self._jvm_type(mem.member_type)}\n"
                )

        lines.append("\treturn\n")
        lines.append(".end method\n")

        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(lines))

    # ============================================================
    # Program / declarations
    # ============================================================

    def visit_program(self, node: Program, o: Any = None):
        self.emit = Emitter(f"{self.class_name}.j")

        self._pre_infer_program(node)

        for decl in node.decls:
            if isinstance(decl, StructDecl):
                self._emit_struct_class(decl)

        self.emit.print_out(self.emit.emit_prolog(self.class_name))

        for decl in node.decls:
            if isinstance(decl, FuncDecl):
                self.visit(decl, None)

        self.emit.emit_epilog()

    def visit_func_decl(self, node: FuncDecl, o: Any = None):
        self.current_return_type = node.return_type if node.return_type else VoidType()

        frame = Frame(node.name, self.current_return_type)
        frame.enter_scope(True)

        if node.name == "main":
            mtype = FunctionType([StringArrayType()], VoidType())
        else:
            mtype = FunctionType([p.param_type for p in node.params], self.current_return_type)

        self.emit.print_out(self.emit.emit_method(node.name, mtype, True))

        start_label = frame.get_start_label()
        end_label = frame.get_end_label()

        self.emit.print_out(self.emit.emit_label(start_label, frame))

        local_syms: list[Symbol] = []

        if node.name == "main":
            args_idx = frame.get_new_index()
            self.emit.print_out(
                self.emit.emit_var(args_idx, "args", StringArrayType(), start_label, end_label)
            )

        for param in node.params:
            idx = frame.get_new_index()
            self.emit.print_out(
                self.emit.emit_var(idx, param.name, param.param_type, start_label, end_label)
            )
            local_syms.append(Symbol(param.name, param.param_type, Index(idx)))

        sub_body = SubBody(frame, local_syms)

        for stmt in node.body.statements:
            sub_body = self.visit(stmt, sub_body)

        if is_void_type(self.current_return_type):
            self.emit.print_out(self.emit.emit_return(VoidType(), frame))

        self.emit.print_out(self.emit.emit_label(end_label, frame))
        frame.exit_scope()
        self.emit.print_out(self.emit.emit_end_method(frame))

    def visit_struct_decl(self, node: StructDecl, o: Any = None):
        return None

    def visit_member_decl(self, node: MemberDecl, o: Any = None):
        return None

    def visit_param(self, node: Param, o: Any = None):
        return None

    # ============================================================
    # Statements
    # ============================================================

    def visit_block_stmt(self, node: BlockStmt, o: SubBody = None):
        frame = o.frame
        frame.enter_scope(False)

        start = frame.get_start_label()
        end = frame.get_end_label()
        self.emit.print_out(self.emit.emit_label(start, frame))

        local_body = SubBody(frame, list(o.sym))

        for stmt in node.statements:
            local_body = self.visit(stmt, local_body)

        self.emit.print_out(self.emit.emit_label(end, frame))
        frame.exit_scope()

        return o

    def visit_var_decl(self, node: VarDecl, o: SubBody = None):
        frame = o.frame
        idx = frame.get_new_index()

        var_type = node.var_type
        if var_type is None:
            if node.init_value is not None:
                var_type = self._infer_type(node.init_value, Access(frame, o.sym))
            else:
                var_type = IntType()
            node.var_type = var_type

        self.emit.print_out(
            self.emit.emit_var(
                idx,
                node.name,
                var_type,
                frame.get_start_label(),
                frame.get_end_label(),
            )
        )

        if node.init_value is not None:
            if isinstance(node.init_value, StructLiteral):
                rhs_code, rhs_type = self._gen_struct_literal(
                    node.init_value,
                    var_type,
                    Access(frame, o.sym),
                )
            else:
                rhs_code, rhs_type = self.visit(node.init_value, Access(frame, o.sym))
                rhs_code = self._ensure_type(rhs_code, rhs_type, var_type, frame)

                if is_struct_type(var_type) and is_struct_type(rhs_type):
                    rhs_code, rhs_type = self._gen_struct_copy_inline(
                        rhs_code,
                        var_type,
                        frame,
                    )

            rhs_code = self._ensure_type(rhs_code, rhs_type, var_type, frame)
            self.emit.print_out(rhs_code)
            self.emit.print_out(self.emit.emit_write_var(node.name, var_type, idx, frame))
        else:
            self.emit.print_out(self._default_value_code(var_type, frame))
            self.emit.print_out(self.emit.emit_write_var(node.name, var_type, idx, frame))

        o.sym.append(Symbol(node.name, var_type, Index(idx)))
        return o

    def visit_expr_stmt(self, node: ExprStmt, o: SubBody = None):
        code, expr_type = self.visit(node.expr, Access(o.frame, o.sym))
        self.emit.print_out(code)

        if not is_void_type(expr_type):
            self.emit.print_out(self.emit.emit_pop(o.frame))

        return o

    def visit_if_stmt(self, node: IfStmt, o: SubBody = None):
        frame = o.frame

        cond_code, _ = self.visit(node.condition, Access(frame, o.sym))

        else_label = frame.get_new_label()

        then_returns = self._stmt_guaranteed_return(node.then_stmt)
        else_returns = (
            self._stmt_guaranteed_return(node.else_stmt)
            if node.else_stmt is not None
            else False
        )

        need_end_label = node.else_stmt is None or not then_returns or not else_returns
        end_label = frame.get_new_label() if need_end_label else None

        self.emit.print_out(cond_code)
        self.emit.print_out(self.emit.emit_if_false(else_label, frame))

        self.visit(node.then_stmt, o)

        if not then_returns and end_label is not None:
            self.emit.print_out(self.emit.emit_goto(end_label, frame))

        self.emit.print_out(self.emit.emit_label(else_label, frame))

        if node.else_stmt:
            self.visit(node.else_stmt, o)

        if end_label is not None:
            self.emit.print_out(self.emit.emit_label(end_label, frame))

        return o

    def visit_while_stmt(self, node: WhileStmt, o: SubBody = None):
        frame = o.frame

        start_label = frame.get_new_label()

        frame.enter_loop()
        continue_label = frame.get_continue_label()
        break_label = frame.get_break_label()

        self.emit.print_out(self.emit.emit_label(start_label, frame))

        cond_code, _ = self.visit(node.condition, Access(frame, o.sym))
        self.emit.print_out(cond_code)
        self.emit.print_out(self.emit.emit_if_false(break_label, frame))

        self.visit(node.body, o)

        self.emit.print_out(self.emit.emit_label(continue_label, frame))
        self.emit.print_out(self.emit.emit_goto(start_label, frame))
        self.emit.print_out(self.emit.emit_label(break_label, frame))

        frame.exit_loop()

        return o

    def visit_for_stmt(self, node: ForStmt, o: SubBody = None):
        frame = o.frame

        if node.init:
            o = self.visit(node.init, o)

        start_label = frame.get_new_label()

        frame.enter_loop()
        continue_label = frame.get_continue_label()
        break_label = frame.get_break_label()

        self.emit.print_out(self.emit.emit_label(start_label, frame))

        if node.condition:
            cond_code, _ = self.visit(node.condition, Access(frame, o.sym))
            self.emit.print_out(cond_code)
            self.emit.print_out(self.emit.emit_if_false(break_label, frame))

        self.visit(node.body, o)

        self.emit.print_out(self.emit.emit_label(continue_label, frame))

        if node.update:
            update_code, update_type = self.visit(node.update, Access(frame, o.sym))
            self.emit.print_out(update_code)

            if not is_void_type(update_type):
                self.emit.print_out(self.emit.emit_pop(frame))

        self.emit.print_out(self.emit.emit_goto(start_label, frame))
        self.emit.print_out(self.emit.emit_label(break_label, frame))

        frame.exit_loop()

        return o

    def visit_break_stmt(self, node: BreakStmt, o: SubBody = None):
        self.emit.print_out(self.emit.emit_goto(o.frame.get_break_label(), o.frame))
        return o

    def visit_continue_stmt(self, node: ContinueStmt, o: SubBody = None):
        self.emit.print_out(self.emit.emit_goto(o.frame.get_continue_label(), o.frame))
        return o

    def visit_return_stmt(self, node: ReturnStmt, o: SubBody = None):
        if node.expr is None:
            self.emit.print_out(self.emit.emit_return(VoidType(), o.frame))
            return o

        code, ret_type = self.visit(node.expr, Access(o.frame, o.sym))
        code = self._ensure_type(code, ret_type, self.current_return_type, o.frame)

        self.emit.print_out(code)
        self.emit.print_out(self.emit.emit_return(self.current_return_type, o.frame))

        return o

    def visit_switch_stmt(self, node: SwitchStmt, o: SubBody = None):
        frame = o.frame

        switch_type = self._infer_type(node.expr, Access(frame, o.sym))

        break_label = frame.get_new_label()

        case_labels = [frame.get_new_label() for _ in node.cases]
        default_label = frame.get_new_label() if node.default_case else break_label

        for i, case in enumerate(node.cases):
            expr_code, expr_type = self.visit(node.expr, Access(frame, o.sym))
            case_code, case_type = self.visit(case.expr, Access(frame, o.sym))

            if is_float_type(switch_type) or is_float_type(case_type):
                expr_code = self._ensure_type(expr_code, switch_type, FloatType(), frame)
                case_code = self._ensure_type(case_code, case_type, FloatType(), frame)
                op_type = FloatType()
            else:
                op_type = IntType()

            self.emit.print_out(expr_code)
            self.emit.print_out(case_code)

            rel_code = self.emit.emit_re_op("==", op_type, frame)
            self.emit.print_out(rel_code)
            self.emit.print_out(self.emit.emit_if_true(case_labels[i], frame))

        self.emit.print_out(self.emit.emit_goto(default_label, frame))

        local_body = SubBody(frame, list(o.sym))

        for i, case in enumerate(node.cases):
            self.emit.print_out(self.emit.emit_label(case_labels[i], frame))

            for stmt in case.statements:
                if isinstance(stmt, BreakStmt):
                    self.emit.print_out(self.emit.emit_goto(break_label, frame))

                elif isinstance(stmt, ContinueStmt):
                    local_body = self.visit(stmt, local_body)

                else:
                    local_body = self.visit(stmt, local_body)

        if node.default_case:
            self.emit.print_out(self.emit.emit_label(default_label, frame))

            for stmt in node.default_case.statements:
                if isinstance(stmt, BreakStmt):
                    self.emit.print_out(self.emit.emit_goto(break_label, frame))
                elif isinstance(stmt, ContinueStmt):
                    local_body = self.visit(stmt, local_body)
                else:
                    local_body = self.visit(stmt, local_body)

        self.emit.print_out(self.emit.emit_label(break_label, frame))

        return o

    # ============================================================
    # Expressions
    # ============================================================

    def visit_binary_op(self, node: BinaryOp, o: Access = None):
        frame = o.frame

        if node.operator == "&&":
            false_label = frame.get_new_label()
            end_label = frame.get_new_label()

            left_code, _ = self.visit(node.left, o)
            right_code, _ = self.visit(node.right, o)

            code = ""
            code += left_code
            code += self.emit.emit_if_false(false_label, frame)
            code += right_code
            code += self.emit.emit_if_false(false_label, frame)
            code += self.emit.emit_push_iconst(1, frame)
            code += self.emit.emit_goto(end_label, frame)
            code += self.emit.emit_label(false_label, frame)
            code += self.emit.emit_push_iconst(0, frame)
            code += self.emit.emit_label(end_label, frame)

            return code, IntType()

        if node.operator == "||":
            true_label = frame.get_new_label()
            end_label = frame.get_new_label()

            left_code, _ = self.visit(node.left, o)
            right_code, _ = self.visit(node.right, o)

            code = ""
            code += left_code
            code += self.emit.emit_if_true(true_label, frame)
            code += right_code
            code += self.emit.emit_if_true(true_label, frame)
            code += self.emit.emit_push_iconst(0, frame)
            code += self.emit.emit_goto(end_label, frame)
            code += self.emit.emit_label(true_label, frame)
            code += self.emit.emit_push_iconst(1, frame)
            code += self.emit.emit_label(end_label, frame)

            return code, IntType()

        left_code, left_type = self.visit(node.left, o)
        right_code, right_type = self.visit(node.right, o)

        if node.operator in ["+", "-", "*", "/"]:
            result_type = FloatType() if is_float_type(left_type) or is_float_type(right_type) else IntType()

            left_code = self._ensure_type(left_code, left_type, result_type, frame)
            right_code = self._ensure_type(right_code, right_type, result_type, frame)

            if node.operator in ["+", "-"]:
                return (
                    left_code + right_code + self.emit.emit_add_op(node.operator, result_type, frame),
                    result_type,
                )

            return (
                left_code + right_code + self.emit.emit_mul_op(node.operator, result_type, frame),
                result_type,
            )

        if node.operator == "%":
            return left_code + right_code + self.emit.emit_mod(frame), IntType()

        if node.operator in ["<", "<=", ">", ">=", "==", "!="]:
            op_type = FloatType() if is_float_type(left_type) or is_float_type(right_type) else IntType()

            left_code = self._ensure_type(left_code, left_type, op_type, frame)
            right_code = self._ensure_type(right_code, right_type, op_type, frame)

            code = left_code + right_code + self.emit.emit_re_op(node.operator, op_type, frame)
            frame.pop()

            return code, IntType()

        raise RuntimeError(f"Unsupported operator: {node.operator}")

    def visit_prefix_op(self, node: PrefixOp, o: Access = None):
        frame = o.frame

        if node.operator == "+":
            return self.visit(node.operand, o)

        if node.operator == "-":
            code, typ = self.visit(node.operand, o)
            return code + self.emit.emit_neg_op(typ, frame), typ

        if node.operator == "!":
            operand_code, _ = self.visit(node.operand, o)

            false_label = frame.get_new_label()
            end_label = frame.get_new_label()

            code = ""
            code += operand_code
            code += self.emit.emit_if_false(false_label, frame)
            code += self.emit.emit_push_iconst(0, frame)
            code += self.emit.emit_goto(end_label, frame)
            code += self.emit.emit_label(false_label, frame)
            code += self.emit.emit_push_iconst(1, frame)
            code += self.emit.emit_label(end_label, frame)

            return code, IntType()

        if node.operator in ["++", "--"]:
            if not isinstance(node.operand, Identifier):
                raise RuntimeError("Prefix ++/-- only supports identifier")

            sym = self._lookup_symbol(node.operand.name, o.sym)
            typ = sym.type
            idx = sym.value.value

            delta_op = "+" if node.operator == "++" else "-"

            code = ""
            code += self.emit.emit_read_var(node.operand.name, typ, idx, frame)
            code += self.emit.emit_push_iconst(1, frame)
            code += self.emit.emit_add_op(delta_op, typ, frame)
            code += self.emit.emit_dup(frame)
            code += self.emit.emit_write_var(node.operand.name, typ, idx, frame)

            return code, typ

        raise RuntimeError(f"Unsupported prefix operator: {node.operator}")

    def visit_postfix_op(self, node: PostfixOp, o: Access = None):
        frame = o.frame

        if node.operator not in ["++", "--"]:
            raise RuntimeError(f"Unsupported postfix operator: {node.operator}")

        if not isinstance(node.operand, Identifier):
            raise RuntimeError("Postfix ++/-- only supports identifier")

        sym = self._lookup_symbol(node.operand.name, o.sym)
        typ = sym.type
        idx = sym.value.value

        delta_op = "+" if node.operator == "++" else "-"

        code = ""
        code += self.emit.emit_read_var(node.operand.name, typ, idx, frame)
        code += self.emit.emit_dup(frame)
        code += self.emit.emit_push_iconst(1, frame)
        code += self.emit.emit_add_op(delta_op, typ, frame)
        code += self.emit.emit_write_var(node.operand.name, typ, idx, frame)

        return code, typ

    def visit_assign_expr(self, node: AssignExpr, o: Access = None):
        frame = o.frame

        if isinstance(node.lhs, Identifier):
            lhs_sym = self._lookup_symbol(node.lhs.name, o.sym)

            if isinstance(node.rhs, StructLiteral):
                rhs_code, rhs_type = self._gen_struct_literal(node.rhs, lhs_sym.type, o)
            else:
                rhs_code, rhs_type = self.visit(node.rhs, o)
                rhs_code = self._ensure_type(rhs_code, rhs_type, lhs_sym.type, frame)

                if is_struct_type(lhs_sym.type) and is_struct_type(rhs_type):
                    rhs_code, rhs_type = self._gen_struct_copy_inline(
                        rhs_code,
                        lhs_sym.type,
                        frame,
                    )

            rhs_code = self._ensure_type(rhs_code, rhs_type, lhs_sym.type, frame)

            code = ""
            code += rhs_code
            code += self.emit.emit_dup(frame)
            code += self.emit.emit_write_var(
                node.lhs.name,
                lhs_sym.type,
                lhs_sym.value.value,
                frame
            )

            return code, lhs_sym.type

        if isinstance(node.lhs, MemberAccess):
            obj_code, field_type, lexeme = self._gen_member_lhs(node.lhs, o)
            rhs_code, rhs_type = self.visit(node.rhs, o)
            rhs_code = self._ensure_type(rhs_code, rhs_type, field_type, frame)

            code = ""
            code += obj_code
            code += rhs_code
            code += self.emit.emit_dup_x1(frame)
            code += self.emit.emit_put_field(lexeme, field_type, frame)

            return code, field_type

        raise RuntimeError("Unsupported assignment lhs")

    def visit_func_call(self, node: FuncCall, o: Access = None):
        frame = o.frame

        fn_sym = self.functions[node.name]
        fn_type = fn_sym.type

        code = ""

        for i, arg in enumerate(node.args):
            arg_code, arg_type = self.visit(arg, o)

            if i < len(fn_type.param_types):
                param_type = fn_type.param_types[i]

                arg_code = self._ensure_type(arg_code, arg_type, param_type, frame)

                # Struct arguments are passed by value, so clone before call.
                if is_struct_type(param_type) and is_struct_type(arg_type):
                    arg_code, arg_type = self._gen_struct_copy_inline(
                        arg_code,
                        param_type,
                        frame,
                    )

            code += arg_code

        code += self.emit.emit_invoke_static(f"{fn_sym.value.value}/{node.name}", fn_type, frame)

        return code, fn_type.return_type

    def visit_identifier(self, node: Identifier, o: Access = None):
        sym = self._lookup_symbol(node.name, o.sym)
        return self.emit.emit_read_var(node.name, sym.type, sym.value.value, o.frame), sym.type

    def visit_member_access(self, node: MemberAccess, o: Access = None):
        obj_code, obj_type = self.visit(node.obj, o)
        field_type = self._get_member_type(obj_type, node.member)
        struct_name = self._get_struct_name(obj_type)
        lexeme = f"{struct_name}/{node.member}"

        return obj_code + self.emit.emit_get_field(lexeme, field_type, o.frame), field_type

    def _gen_member_lhs(self, node: MemberAccess, o: Access):
        obj_code, obj_type = self.visit(node.obj, o)
        field_type = self._get_member_type(obj_type, node.member)
        struct_name = self._get_struct_name(obj_type)
        lexeme = f"{struct_name}/{node.member}"

        return obj_code, field_type, lexeme

    def _gen_struct_literal(self, node: StructLiteral, expected_type, o: Access):
        frame = o.frame
        struct_name = self._get_struct_name(expected_type)

        code = self.emit.emit_new_instance(struct_name, frame)

        fields = self.struct_fields[struct_name]

        for i, value in enumerate(node.values):
            if i >= len(fields):
                break

            field = fields[i]
            field_type = field.member_type

            value_code, value_type = self.visit(value, o)
            value_code = self._ensure_type(value_code, value_type, field_type, frame)

            code += self.emit.emit_dup(frame)
            code += value_code
            code += self.emit.emit_put_field(f"{struct_name}/{field.name}", field_type, frame)

        return code, expected_type

    def visit_struct_literal(self, node: StructLiteral, o: Access = None):
        raise RuntimeError("StructLiteral needs expected struct type")

    # ============================================================
    # Literals
    # ============================================================

    def visit_int_literal(self, node: IntLiteral, o: Access = None):
        return self.emit.emit_push_iconst(node.value, o.frame), IntType()

    def visit_float_literal(self, node: FloatLiteral, o: Access = None):
        return self.emit.emit_push_fconst(str(node.value), o.frame), FloatType()

    def visit_string_literal(self, node: StringLiteral, o: Access = None):
        return self.emit.emit_push_const(node.value, StringType(), o.frame), StringType()

    # ============================================================
    # Types
    # ============================================================

    def visit_int_type(self, node: IntType, o: Any = None):
        return node

    def visit_float_type(self, node: FloatType, o: Any = None):
        return node

    def visit_string_type(self, node: StringType, o: Any = None):
        return node

    def visit_void_type(self, node: VoidType, o: Any = None):
        return node

    def visit_struct_type(self, node: StructType, o: Any = None):
        return node