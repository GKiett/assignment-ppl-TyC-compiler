"""
Static Semantic Checker for TyC Programming Language

This module implements a comprehensive static semantic checker using visitor pattern
for the TyC procedural programming language. It performs type checking,
scope management, type inference, and detects all semantic errors as
specified in the TyC language specification.
"""

from typing import Dict, List, Set, Optional, Any, NamedTuple, Union
from ..utils.visitor import ASTVisitor
from ..utils.nodes import (
    ASTNode,
    Program,
    StructDecl,
    MemberDecl,
    FuncDecl,
    Param,
    VarDecl,
    IfStmt,
    WhileStmt,
    ForStmt,
    BreakStmt,
    ContinueStmt,
    ReturnStmt,
    BlockStmt,
    SwitchStmt,
    CaseStmt,
    DefaultStmt,
    Type,
    IntType,
    FloatType,
    StringType,
    VoidType,
    StructType,
    BinaryOp,
    PrefixOp,
    PostfixOp,
    AssignExpr,
    MemberAccess,
    FuncCall,
    Identifier,
    StructLiteral,
    IntLiteral,
    FloatLiteral,
    StringLiteral,
    ExprStmt,
    Expr,
    Stmt,
    Decl,
)

TyCType = Union[IntType, FloatType, StringType, VoidType, StructType]

from .static_error import (
    StaticError,
    Redeclared,
    UndeclaredIdentifier,
    UndeclaredFunction,
    UndeclaredStruct,
    TypeCannotBeInferred,
    TypeMismatchInStatement,
    TypeMismatchInExpression,
    MustInLoop,
)


class _UnknownType:
    _counter = 0

    def __init__(self, label: str = ""):
        self.label = label
        self.instance = None
        self.id = _UnknownType._counter
        self.used = False
        _UnknownType._counter += 1

    def __repr__(self):
        if self.instance is not None:
            return repr(self.instance)
        return f"UnknownType({self.id},{self.label})"


class VarSymbol(NamedTuple):
    name: str
    typ: Any
    decl: Optional[VarDecl]
    is_param: bool


class FuncSymbol(NamedTuple):
    name: str
    param_types: List[Any]
    return_type: Any
    decl: Optional[FuncDecl]
    builtin: bool


class StaticChecker(ASTVisitor):

    def __init__(self):
        self.structs: Dict[str, Dict[str, Any]] = {}
        self.struct_member_order: Dict[str, List[str]] = {}
        self.functions: Dict[str, FuncSymbol] = {}
        self.scopes: List[Dict[str, VarSymbol]] = []
        self.current_function: Optional[FuncSymbol] = None
        self.current_param_names: Set[str] = set()
        self.loop_depth: int = 0
        self.switch_depth: int = 0
        self.user_functions_in_order: List[FuncSymbol] = []

    # =========================================================
    # helpers
    # =========================================================
    
    def _has_return_stmt(self, stmt):
        if isinstance(stmt, ReturnStmt):
            return True

        if isinstance(stmt, BlockStmt):
            return any(self._has_return_stmt(s) for s in stmt.statements)

        if isinstance(stmt, IfStmt):
            return (
                self._has_return_stmt(stmt.then_stmt)
                or (stmt.else_stmt is not None and self._has_return_stmt(stmt.else_stmt))
            )

        if isinstance(stmt, WhileStmt):
            return self._has_return_stmt(stmt.body)

        if isinstance(stmt, ForStmt):
            return self._has_return_stmt(stmt.body)

        if isinstance(stmt, SwitchStmt):
            return (
                any(self._has_return_stmt(c) for c in stmt.cases)
                or (stmt.default_case is not None and self._has_return_stmt(stmt.default_case))
            )

        if isinstance(stmt, CaseStmt):
            return any(self._has_return_stmt(s) for s in stmt.statements)

        if isinstance(stmt, DefaultStmt):
            return any(self._has_return_stmt(s) for s in stmt.statements)

        return False
    
    def _fresh_unknown(self, label: str = ""):
        return _UnknownType(label)

    def _resolve_type(self, typ):
        while isinstance(typ, _UnknownType) and typ.instance is not None:
            typ.instance = self._resolve_type(typ.instance)
            typ = typ.instance
        return typ

    def _is_unknown(self, typ) -> bool:
        return isinstance(self._resolve_type(typ), _UnknownType)

    def _is_type(self, typ, cls) -> bool:
        return isinstance(self._resolve_type(typ), cls)

    def _is_numeric(self, typ) -> bool:
        typ = self._resolve_type(typ)
        return isinstance(typ, (IntType, FloatType))

    def _same_type(self, t1, t2) -> bool:
        t1 = self._resolve_type(t1)
        t2 = self._resolve_type(t2)

        if isinstance(t1, _UnknownType) or isinstance(t2, _UnknownType):
            return t1 is t2

        if type(t1) is not type(t2):
            return False

        if isinstance(t1, StructType):
            return t1.struct_name == t2.struct_name

        return True

    def _normalize_declared_type(self, typ, allow_auto: bool = False):
        if typ is None:
            if allow_auto:
                return self._fresh_unknown("auto")
            return None

        if isinstance(typ, StructType):
            if typ.struct_name not in self.structs:
                raise UndeclaredStruct(typ.struct_name)

        return typ

    def _bind_unknown(self, unknown, concrete):
        unknown = self._resolve_type(unknown)
        concrete = self._resolve_type(concrete)

        if isinstance(unknown, _UnknownType):
            if isinstance(concrete, _UnknownType) and unknown is concrete:
                return unknown
            unknown.instance = concrete
            return concrete

        return unknown

    def _push_scope(self):
        self.scopes.append({})

    def _pop_scope(self):
        return self.scopes.pop()

    def _lookup_var(self, name: str):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def _declare_var(
        self,
        name: str,
        typ,
        decl: Optional[VarDecl],
        is_param: bool = False,
    ):
        cur = self.scopes[-1]

        if name in cur:
            raise Redeclared("Parameter" if is_param else "Variable", name)

        if (not is_param) and name in self.current_param_names:
            raise Redeclared("Variable", name)

        sym = VarSymbol(name, typ, decl, is_param)
        cur[name] = sym
        return sym

    def _is_lhs_expr(self, expr: Expr) -> bool:
        return isinstance(expr, (Identifier, MemberAccess))

    def _visit_stmt_with_own_scope(self, stmt: Stmt):
        if isinstance(stmt, BlockStmt):
            self.visit(stmt, None)
            return

        self._push_scope()
        self.visit(stmt, None)
        stmt_scope = self._pop_scope()
        self._ensure_scope_autos_resolved(stmt_scope, stmt)

    def _ensure_int_type(self, typ, ctx, stmt_context: bool):
        typ = self._resolve_type(typ)

        if isinstance(typ, _UnknownType):
            self._bind_unknown(typ, IntType())
            return IntType()

        if not isinstance(typ, IntType):
            if stmt_context:
                raise TypeMismatchInStatement(ctx)
            raise TypeMismatchInExpression(ctx)

        return IntType()

    def _coerce_int_stmt_type(self, typ, ctx, bind_unknown: bool = True):
        typ = self._resolve_type(typ)

        if isinstance(typ, _UnknownType):
            if not bind_unknown:
                raise TypeMismatchInStatement(ctx)
            self._bind_unknown(typ, IntType())
            typ = self._resolve_type(typ)

        if not isinstance(typ, IntType):
            raise TypeMismatchInStatement(ctx)

        return IntType()

    def _coerce_int_stmt_expr(self, expr, ctx, bind_unknown: bool = True):
        typ = self.visit(expr, None)
        return self._coerce_int_stmt_type(typ, ctx, bind_unknown)

    def _match_exact_types(
        self,
        expected,
        actual,
        ctx,
        stmt_context: bool,
        allow_both_unknown: bool = False,
    ):
        expected = self._resolve_type(expected)
        actual = self._resolve_type(actual)

        if isinstance(expected, _UnknownType) and isinstance(actual, _UnknownType):
            if allow_both_unknown:
                self._bind_unknown(expected, actual)
                return self._resolve_type(expected)
            raise TypeCannotBeInferred(ctx)

        if isinstance(expected, _UnknownType):
            self._bind_unknown(expected, actual)
            return self._resolve_type(actual)

        if isinstance(actual, _UnknownType):
            self._bind_unknown(actual, expected)
            return self._resolve_type(expected)

        if not self._same_type(expected, actual):
            if stmt_context:
                raise TypeMismatchInStatement(ctx)
            raise TypeMismatchInExpression(ctx)

        return self._resolve_type(expected)

    def _check_numeric_binary(self, left, right, node, relational: bool = False):
        left = self._resolve_type(left)
        right = self._resolve_type(right)

        if relational:
            if isinstance(left, _UnknownType) or isinstance(right, _UnknownType):
                raise TypeCannotBeInferred(node)

            if not (self._is_numeric(left) and self._is_numeric(right)):
                raise TypeMismatchInExpression(node)

            return IntType()

        if isinstance(left, _UnknownType) or isinstance(right, _UnknownType):
            raise TypeCannotBeInferred(node)

        if not (self._is_numeric(left) and self._is_numeric(right)):
            raise TypeMismatchInExpression(node)

        if isinstance(left, FloatType) or isinstance(right, FloatType):
            return FloatType()

        return IntType()
    
    def _check_numeric_binary_with_expected(self, node: "BinaryOp", expected_type, ctx, stmt_context: bool):
        expected_type = self._resolve_type(expected_type)

        left_type = self.visit(node.left, None)
        right_type = self.visit(node.right, None)

        left_type = self._resolve_type(left_type)
        right_type = self._resolve_type(right_type)

        if not isinstance(expected_type, (IntType, FloatType)):
            if stmt_context:
                raise TypeMismatchInStatement(ctx)
            raise TypeMismatchInExpression(ctx)

        if isinstance(expected_type, IntType):
            if isinstance(left_type, _UnknownType) and isinstance(right_type, _UnknownType):
                raise TypeCannotBeInferred(node)

            if isinstance(left_type, _UnknownType):
                if isinstance(right_type, IntType):
                    self._bind_unknown(left_type, IntType())
                    return IntType()
                if isinstance(right_type, FloatType):
                    raise TypeCannotBeInferred(node)
                raise TypeMismatchInExpression(node)

            if isinstance(right_type, _UnknownType):
                if isinstance(left_type, IntType):
                    self._bind_unknown(right_type, IntType())
                    return IntType()
                if isinstance(left_type, FloatType):
                    raise TypeCannotBeInferred(node)
                raise TypeMismatchInExpression(node)

            if not (self._is_numeric(left_type) and self._is_numeric(right_type)):
                raise TypeMismatchInExpression(node)

            if isinstance(left_type, FloatType) or isinstance(right_type, FloatType):
                raise TypeMismatchInStatement(ctx) if stmt_context else TypeMismatchInExpression(ctx)

            return IntType()

        if isinstance(expected_type, FloatType):
            if isinstance(left_type, _UnknownType) and isinstance(right_type, _UnknownType):
                raise TypeCannotBeInferred(node)

            if isinstance(left_type, _UnknownType):
                if isinstance(right_type, (IntType, FloatType)):
                    raise TypeCannotBeInferred(node)
                raise TypeMismatchInExpression(node)

            if isinstance(right_type, _UnknownType):
                if isinstance(left_type, (IntType, FloatType)):
                    raise TypeCannotBeInferred(node)
                raise TypeMismatchInExpression(node)

            if not (self._is_numeric(left_type) and self._is_numeric(right_type)):
                raise TypeMismatchInExpression(node)

            if isinstance(left_type, IntType) and isinstance(right_type, IntType):
                raise TypeMismatchInStatement(ctx) if stmt_context else TypeMismatchInExpression(ctx)

            return FloatType()

    def _check_struct_literal_against(self, literal: StructLiteral, expected_type, ctx, stmt_context: bool):
        expected_type = self._resolve_type(expected_type)

        if isinstance(expected_type, _UnknownType):
            raise TypeCannotBeInferred(ctx)

        if not isinstance(expected_type, StructType):
            if stmt_context:
                raise TypeMismatchInStatement(ctx)
            raise TypeMismatchInExpression(ctx)

        if expected_type.struct_name not in self.structs:
            raise UndeclaredStruct(expected_type.struct_name)

        member_types = self.structs[expected_type.struct_name]
        member_order = self.struct_member_order[expected_type.struct_name]

        if len(literal.values) != len(member_order):
            if stmt_context:
                raise TypeMismatchInStatement(ctx)
            raise TypeMismatchInExpression(ctx)

        for expr, member_name in zip(literal.values, member_order):
            self._check_expr_with_expected_type(
                expr,
                member_types[member_name],
                ctx,
                stmt_context,
            )

        return expected_type

    def _check_expr_with_expected_type(self, expr: Expr, expected_type, ctx, stmt_context: bool):
        expected_type = self._resolve_type(expected_type)

        if isinstance(expr, StructLiteral):
            return self._check_struct_literal_against(expr, expected_type, ctx, stmt_context)

        if isinstance(expr, BinaryOp):
            if (
                expr.operator in ["+", "-", "*", "/"]
                and isinstance(expected_type, (IntType, FloatType))
            ):
                return self._check_numeric_binary_with_expected(expr, expected_type, ctx, stmt_context)

            if expr.operator in ["+", "-", "*", "/"] and isinstance(expected_type, _UnknownType):
                if isinstance(expr.left, StructLiteral) or isinstance(expr.right, StructLiteral):
                    raise TypeMismatchInExpression(expr)

                left_type = self.visit(expr.left, None)
                right_type = self.visit(expr.right, None)

                left_type = self._resolve_type(left_type)
                right_type = self._resolve_type(right_type)

                if isinstance(left_type, _UnknownType) and isinstance(right_type, _UnknownType):
                    raise TypeCannotBeInferred(expr)

                if isinstance(left_type, _UnknownType):
                    if isinstance(expr.right, IntLiteral):
                        self._bind_unknown(left_type, IntType())
                        self._bind_unknown(expected_type, IntType())
                        return IntType()
                    if isinstance(expr.right, FloatLiteral):
                        raise TypeCannotBeInferred(expr)
                    raise TypeCannotBeInferred(expr)

                if isinstance(right_type, _UnknownType):
                    if isinstance(expr.left, IntLiteral):
                        self._bind_unknown(right_type, IntType())
                        self._bind_unknown(expected_type, IntType())
                        return IntType()
                    if isinstance(expr.left, FloatLiteral):
                        raise TypeCannotBeInferred(expr)
                    raise TypeCannotBeInferred(expr)

                if not (self._is_numeric(left_type) and self._is_numeric(right_type)):
                    raise TypeMismatchInExpression(expr)

                result_type = FloatType() if isinstance(left_type, FloatType) or isinstance(right_type, FloatType) else IntType()
                self._bind_unknown(expected_type, result_type)
                return result_type

        actual_type = self.visit(expr, None)
        allow_both_unknown = isinstance(expr, (Identifier, FuncCall, MemberAccess))

        return self._match_exact_types(
            expected_type,
            actual_type,
            ctx,
            stmt_context,
            allow_both_unknown=allow_both_unknown,
        )

    def _ensure_scope_autos_resolved(self, scope_dict: Dict[str, VarSymbol], ctx):
        for sym in scope_dict.values():
            if sym.decl is None:
                continue
            if sym.decl.var_type is not None:
                continue
            if isinstance(self._resolve_type(sym.typ), _UnknownType) and not getattr(sym.typ, "used", False):
                raise TypeCannotBeInferred(ctx)

    def _install_builtins(self):
        self.functions["readInt"] = FuncSymbol("readInt", [], IntType(), None, True)
        self.functions["readFloat"] = FuncSymbol("readFloat", [], FloatType(), None, True)
        self.functions["readString"] = FuncSymbol("readString", [], StringType(), None, True)
        self.functions["printInt"] = FuncSymbol("printInt", [IntType()], VoidType(), None, True)
        self.functions["printFloat"] = FuncSymbol("printFloat", [FloatType()], VoidType(), None, True)
        self.functions["printString"] = FuncSymbol("printString", [StringType()], VoidType(), None, True)

    def _is_valid_case_expr(self, expr: Expr) -> bool:
        if isinstance(expr, IntLiteral):
            return True

        if isinstance(expr, PrefixOp) and expr.operator in ["+", "-", "!"]:
            return self._is_valid_case_expr(expr.operand)

        if isinstance(expr, BinaryOp) and expr.operator in [
            "+", "-", "*", "/", "%",
            "&&", "||",
            "==", "!=", "<", "<=", ">", ">="
        ]:
            return self._is_valid_case_expr(expr.left) and self._is_valid_case_expr(expr.right)

        return False

    def _validate_case_expr(self, expr: Expr, ctx):
        try:
            case_type = self.visit(expr, None)
            case_type = self._resolve_type(case_type)

            if not self._is_valid_case_expr(expr):
                raise TypeMismatchInStatement(ctx)

            if isinstance(case_type, _UnknownType):
                raise TypeMismatchInStatement(ctx)

            if not isinstance(case_type, IntType):
                raise TypeMismatchInStatement(ctx)

        except TypeCannotBeInferred:
            raise TypeMismatchInStatement(ctx)

    def _check_for_clause_int(self, clause, ctx):
        if clause is None:
            return

        if isinstance(clause, VarDecl):
            self.visit(clause, None)
            sym = self._lookup_var(clause.name)
            self._coerce_int_stmt_type(sym.typ, ctx, bind_unknown=True)
            return

        expr = clause.expr if isinstance(clause, ExprStmt) else clause
        self._coerce_int_stmt_expr(expr, ctx, bind_unknown=True)

    def _check_incdec_operand(self, operand, ctx):
        if not self._is_lhs_expr(operand):
            raise TypeMismatchInExpression(ctx)

        operand_type = self.visit(operand, None)
        self._ensure_int_type(operand_type, ctx, False)
        return IntType()

    def check_program(self, node: "Program"):
        self.visit_program(node, None)

    def visit_program(self, node: "Program", o: Any = None):
        self.structs = {}
        self.struct_member_order = {}
        self.functions = {}
        self.scopes = []
        self.current_function = None
        self.current_param_names = set()
        self.loop_depth = 0
        self.switch_depth = 0
        self.user_functions_in_order = []

        self._install_builtins()

        for decl in node.decls:
            if isinstance(decl, StructDecl):
                self.visit_struct_decl(decl, None)

            elif isinstance(decl, FuncDecl):
                if decl.name in self.functions:
                    raise Redeclared("Function", decl.name)

                param_types = [
                    self._normalize_declared_type(param.param_type, allow_auto=True)
                    for param in decl.params
                ]
                return_type = self._normalize_declared_type(
                    decl.return_type, allow_auto=True
                )

                fsym = FuncSymbol(decl.name, param_types, return_type, decl, False)

                self.functions[decl.name] = fsym
                self.user_functions_in_order.append(fsym)

                self.visit_func_decl(decl, fsym)

        for fsym in self.user_functions_in_order:
            for ptype in fsym.param_types:
                if isinstance(self._resolve_type(ptype), _UnknownType):
                    raise TypeCannotBeInferred(fsym.decl)

            if isinstance(self._resolve_type(fsym.return_type), _UnknownType):
                raise TypeCannotBeInferred(fsym.decl)

    def visit_struct_decl(self, node: "StructDecl", o: Any = None):
        if node.name in self.structs:
            raise Redeclared("Struct", node.name)

        members: Dict[str, Any] = {}
        order: List[str] = []

        for mem in node.members:
            if mem.name in members:
                raise Redeclared("Member", mem.name)

            mem_type = self.visit_member_decl(mem, None)
            members[mem.name] = mem_type
            order.append(mem.name)

        self.structs[node.name] = members
        self.struct_member_order[node.name] = order

    def visit_member_decl(self, node: "MemberDecl", o: Any = None):
        if node.member_type is None:
            raise UndeclaredStruct(node.name)

        if isinstance(node.member_type, VoidType):
            raise TypeMismatchInStatement(node)

        return self._normalize_declared_type(node.member_type, allow_auto=False)

    def visit_func_decl(self, node: "FuncDecl", o: Any = None):
        func_sym: FuncSymbol = o

        old_func = self.current_function
        old_param_names = self.current_param_names
        old_loop_depth = self.loop_depth
        old_switch_depth = self.switch_depth

        self.current_function = func_sym
        self.current_param_names = set()
        self.loop_depth = 0
        self.switch_depth = 0

        self._push_scope()

        for param_node, param_type in zip(node.params, func_sym.param_types):
            self.current_param_names.add(param_node.name)
            self._declare_var(param_node.name, param_type, None, is_param=True)

        self.visit(node.body, None)

        if isinstance(self._resolve_type(func_sym.return_type), _UnknownType):
            if not self._has_return_stmt(node.body):
                self._bind_unknown(func_sym.return_type, VoidType())

        function_scope = self._pop_scope()
        self._ensure_scope_autos_resolved(function_scope, node.body)

        self.current_function = old_func
        self.current_param_names = old_param_names
        self.loop_depth = old_loop_depth
        self.switch_depth = old_switch_depth

    def visit_param(self, node: "Param", o: Any = None):
        return self._normalize_declared_type(node.param_type, allow_auto=True)

    # Type system
    def visit_int_type(self, node: "IntType", o: Any = None):
        return node

    def visit_float_type(self, node: "FloatType", o: Any = None):
        return node

    def visit_string_type(self, node: "StringType", o: Any = None):
        return node

    def visit_void_type(self, node: "VoidType", o: Any = None):
        return node

    def visit_struct_type(self, node: "StructType", o: Any = None):
        return self._normalize_declared_type(node, allow_auto=False)

    # Statements
    def visit_block_stmt(self, node: "BlockStmt", o: Any = None):
        self._push_scope()

        for stmt in node.statements:
            self.visit(stmt, None)

        block_scope = self._pop_scope()
        self._ensure_scope_autos_resolved(block_scope, node)

    def visit_var_decl(self, node: "VarDecl", o: Any = None):
        if isinstance(node.var_type, VoidType):
            raise TypeMismatchInStatement(node)

        var_type = self._normalize_declared_type(node.var_type, allow_auto=True)

        if node.init_value is not None:
            if isinstance(node.init_value, StructLiteral):
                self._check_struct_literal_against(
                    node.init_value,
                    var_type,
                    node.init_value,
                    False,
                )
            else:
                self._check_expr_with_expected_type(
                    node.init_value,
                    var_type,
                    node,
                    True,
                )

        self._declare_var(node.name, var_type, node, is_param=False)
        return None

    def visit_if_stmt(self, node: "IfStmt", o: Any = None):
        cond_type = self.visit(node.condition, None)
        self._ensure_int_type(cond_type, node, True)

        self._visit_stmt_with_own_scope(node.then_stmt)
        if node.else_stmt is not None:
            self._visit_stmt_with_own_scope(node.else_stmt)

    def visit_while_stmt(self, node: "WhileStmt", o: Any = None):
        cond_type = self.visit(node.condition, None)
        self._ensure_int_type(cond_type, node, True)

        self.loop_depth += 1
        self._visit_stmt_with_own_scope(node.body)
        self.loop_depth -= 1

    def visit_for_stmt(self, node: "ForStmt", o: Any = None):
        if node.init is not None:
            self.visit(node.init, None)

        if node.condition is not None:
            cond_expr = node.condition.expr if isinstance(node.condition, ExprStmt) else node.condition
            cond_type = self.visit(cond_expr, None)
            self._ensure_int_type(cond_type, node, True)

        if node.update is not None:
            update_expr = node.update.expr if isinstance(node.update, ExprStmt) else node.update
            self.visit(update_expr, None)

        self.loop_depth += 1
        self._visit_stmt_with_own_scope(node.body)
        self.loop_depth -= 1

    def visit_switch_stmt(self, node: "SwitchStmt", o: Any = None):
        expr_type = self.visit(node.expr, None)
        self._ensure_int_type(expr_type, node, True)

        for c in node.cases:
            self._validate_case_expr(c.expr, node)

        self.switch_depth += 1
        self._push_scope()

        for c in node.cases:
            self.visit(c, None)

        if node.default_case is not None:
            self.visit(node.default_case, None)

        switch_scope = self._pop_scope()
        self._ensure_scope_autos_resolved(switch_scope, node)

        self.switch_depth -= 1

    def visit_case_stmt(self, node: "CaseStmt", o: Any = None):
        for stmt in node.statements:
            self.visit(stmt, None)

    def visit_default_stmt(self, node: "DefaultStmt", o: Any = None):
        for stmt in node.statements:
            self.visit(stmt, None)

    def visit_break_stmt(self, node: "BreakStmt", o: Any = None):
        if self.loop_depth == 0 and self.switch_depth == 0:
            raise MustInLoop(node)

    def visit_continue_stmt(self, node: "ContinueStmt", o: Any = None):
        if self.loop_depth == 0:
            raise MustInLoop(node)

    def visit_return_stmt(self, node: "ReturnStmt", o: Any = None):
        expected_type = self.current_function.return_type

        if node.expr is None:
            resolved_expected = self._resolve_type(expected_type)

            if isinstance(resolved_expected, _UnknownType):
                self._bind_unknown(resolved_expected, VoidType())
                return

            if not isinstance(resolved_expected, VoidType):
                raise TypeMismatchInStatement(node)

            return

        if isinstance(node.expr, StructLiteral):
            self._check_struct_literal_against(node.expr, expected_type, node, True)
            return

        actual_type = self.visit(node.expr, None)

        self._match_exact_types(
            expected_type,
            actual_type,
            node,
            True,
            allow_both_unknown=False,
        )

    def visit_expr_stmt(self, node: "ExprStmt", o: Any = None):
        try:
            self.visit(node.expr, None)
        except TypeMismatchInExpression as e:
            if isinstance(node.expr, AssignExpr) and str(e) == f"TypeMismatchInExpression({node.expr})":
                raise TypeMismatchInStatement(node)
            raise

    # Expressions
    def visit_binary_op(self, node: "BinaryOp", o: Any = None):
        if isinstance(node.left, StructLiteral) or isinstance(node.right, StructLiteral):
            raise TypeMismatchInExpression(node)

        if node.operator in ["+", "-", "*", "/"]:
            left_type = self.visit(node.left, None)
            right_type = self.visit(node.right, None)

            left_type = self._resolve_type(left_type)
            right_type = self._resolve_type(right_type)

            if isinstance(left_type, _UnknownType) and isinstance(right_type, _UnknownType):
                raise TypeCannotBeInferred(node)

            if isinstance(left_type, _UnknownType):
                if isinstance(node.right, IntLiteral):
                    self._bind_unknown(left_type, IntType())
                    return IntType()
                raise TypeCannotBeInferred(node)

            if isinstance(right_type, _UnknownType):
                if isinstance(node.left, IntLiteral):
                    self._bind_unknown(right_type, IntType())
                    return IntType()
                raise TypeCannotBeInferred(node)

            if not (self._is_numeric(left_type) and self._is_numeric(right_type)):
                raise TypeMismatchInExpression(node)

            if isinstance(left_type, FloatType) or isinstance(right_type, FloatType):
                return FloatType()

            return IntType()

        left_type = self.visit(node.left, None)
        right_type = self.visit(node.right, None)

        if node.operator == "%":
            self._ensure_int_type(left_type, node, False)
            self._ensure_int_type(right_type, node, False)
            return IntType()

        if node.operator in ["==", "!=", "<", "<=", ">", ">="]:
            return self._check_numeric_binary(left_type, right_type, node, relational=True)

        if node.operator in ["&&", "||"]:
            self._ensure_int_type(left_type, node, False)
            self._ensure_int_type(right_type, node, False)
            return IntType()

        raise TypeMismatchInExpression(node)

    def visit_prefix_op(self, node: "PrefixOp", o: Any = None):
        if node.operator in ["++", "--"]:
            return self._check_incdec_operand(node.operand, node)

        operand_type = self.visit(node.operand, None)
        resolved_type = self._resolve_type(operand_type)

        if node.operator == "!":
            self._ensure_int_type(operand_type, node, False)
            return IntType()

        if node.operator in ["+", "-"]:
            if isinstance(resolved_type, _UnknownType):
                raise TypeCannotBeInferred(node)

            if not isinstance(resolved_type, (IntType, FloatType)):
                raise TypeMismatchInExpression(node)

            return resolved_type

        raise TypeMismatchInExpression(node)

    def visit_postfix_op(self, node: "PostfixOp", o: Any = None):
        return self._check_incdec_operand(node.operand, node)

    def visit_assign_expr(self, node: "AssignExpr", o: Any = None):
        if not self._is_lhs_expr(node.lhs):
            raise TypeMismatchInExpression(node)

        lhs_type = self.visit(node.lhs, None)

        if isinstance(node.rhs, StructLiteral):
            self._check_struct_literal_against(node.rhs, lhs_type, node, False)
            return self._resolve_type(lhs_type)

        rhs_type = self.visit(node.rhs, None)

        self._match_exact_types(
            lhs_type,
            rhs_type,
            node,
            False,
            allow_both_unknown=False,
        )

        return self._resolve_type(lhs_type)

    def visit_member_access(self, node: "MemberAccess", o: Any = None):
        obj_type = self.visit(node.obj, None)
        obj_type = self._resolve_type(obj_type)

        if isinstance(obj_type, _UnknownType):
            raise TypeCannotBeInferred(node)

        if not isinstance(obj_type, StructType):
            raise TypeMismatchInExpression(node)

        if obj_type.struct_name not in self.structs:
            raise UndeclaredStruct(obj_type.struct_name)

        if node.member not in self.structs[obj_type.struct_name]:
            raise TypeMismatchInExpression(node)

        return self.structs[obj_type.struct_name][node.member]

    def visit_func_call(self, node: "FuncCall", o: Any = None):
        if node.name not in self.functions:
            raise UndeclaredFunction(node.name)

        fsym = self.functions[node.name]

        if len(node.args) != len(fsym.param_types):
            raise TypeMismatchInExpression(node)

        for arg, param_type in zip(node.args, fsym.param_types):
            self._check_expr_with_expected_type(arg, param_type, node, False)

        if (
            self.current_function is not None
            and node.name == self.current_function.name
            and isinstance(self._resolve_type(fsym.return_type), _UnknownType)
        ):
            raise TypeCannotBeInferred(node)

        return fsym.return_type

    def visit_identifier(self, node: "Identifier", o: Any = None):
        sym = self._lookup_var(node.name)
        if sym is None:
            raise UndeclaredIdentifier(node.name)

        if isinstance(sym.typ, _UnknownType):
            sym.typ.used = True

        return sym.typ

    def visit_struct_literal(self, node: "StructLiteral", o: Any = None):
        raise TypeCannotBeInferred(node)

    # Literals
    def visit_int_literal(self, node: "IntLiteral", o: Any = None):
        return IntType()

    def visit_float_literal(self, node: "FloatLiteral", o: Any = None):
        return FloatType()

    def visit_string_literal(self, node: "StringLiteral", o: Any = None):
        return StringType()