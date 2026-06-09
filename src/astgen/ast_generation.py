"""
AST Generation module for TyC programming language.
This module contains the ASTGeneration class that converts parse trees
into Abstract Syntax Trees using the visitor pattern.
"""

from functools import reduce
from build.TyCVisitor import TyCVisitor
from build.TyCParser import TyCParser
from src.utils.nodes import *
from antlr4 import *

class ASTGeneration(TyCVisitor):
    # =========================================================
    # Helpers
    # =========================================================
    def _type_from_text(self, t: str):
        if t == "int":
            return IntType()
        if t == "float":
            return FloatType()
        if t == "string":
            return StringType()
        if t == "void":
            return VoidType()
        if t == "auto":
            return None
        return StructType(t)

    def _fold_member_access(self, base_expr: Expr, member_ids):
        e = base_expr
        for mid in member_ids:
            name = mid.getText() if hasattr(mid, "getText") else str(mid)
            e = MemberAccess(e, name)
        return e

    def _apply_prefix_ops(self, ops, operand: Expr):
        e = operand
        for op in reversed(ops):
            e = PrefixOp(op, e)
        return e

    def _apply_postfix_ops(self, operand: Expr, ops):
        e = operand
        for op in ops:
            e = PostfixOp(op, e)
        return e

    def _unescape_string(self, s: str) -> str:
        if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
            s = s[1:-1]
        out = []
        i = 0
        while i < len(s):
            if s[i] != "\\":
                out.append(s[i])
                i += 1
                continue
            if i + 1 >= len(s):
                out.append("\\")
                i += 1
                continue
            c = s[i + 1]
            if c == "n":
                out.append("\n")
            elif c == "t":
                out.append("\t")
            elif c == "r":
                out.append("\r")
            elif c == "b":
                out.append("\b")
            elif c == "f":
                out.append("\f")
            elif c == '"':
                out.append('"')
            elif c == "\\":
                out.append("\\")
            else:
                out.append(c)
            i += 2
        return "".join(out)

    # =========================================================
    # program: top_level* EOF;
    # =========================================================
    def visitProgram(self, ctx: TyCParser.ProgramContext):
        decls = []
        for tl in ctx.top_level():
            r = self.visit(tl)
            if r is None:
                continue
            if isinstance(r, list):
                decls.extend(r)
            else:
                decls.append(r)
        return Program(decls)

    def visitTop_level(self, ctx: TyCParser.Top_levelContext):
        if ctx.struct_decl():
            return self.visit(ctx.struct_decl())
        return self.visit(ctx.function_decl())

    # =========================================================
    # TYPES
    # =========================================================
    def visitVar_type(self, ctx: TyCParser.Var_typeContext):
        return self._type_from_text(ctx.getText())

    def visitParam_type(self, ctx: TyCParser.Param_typeContext):
        return self._type_from_text(ctx.getText())

    def visitField_type(self, ctx: TyCParser.Field_typeContext):
        return self._type_from_text(ctx.getText())

    def visitRet_type(self, ctx: TyCParser.Ret_typeContext):
        return self._type_from_text(ctx.getText())

    def visitNonauto_type(self, ctx: TyCParser.Nonauto_typeContext):
        return self._type_from_text(ctx.getText())

    # =========================================================
    # STATEMENTS
    # =========================================================
    def visitList_statement(self, ctx: TyCParser.List_statementContext):
        return [self.visit(s) for s in ctx.statement()]

    def visitStatement(self, ctx: TyCParser.StatementContext):
        if ctx.var_statement():
            return self.visit(ctx.var_statement())

        if ctx.assign_statement():
            return ExprStmt(self.visit(ctx.assign_statement()))

        if ctx.expression_statement():
            return ExprStmt(self.visit(ctx.expression_statement()))

        if ctx.if_statement():
            return self.visit(ctx.if_statement())

        if ctx.while_statement():
            return self.visit(ctx.while_statement())

        if ctx.for_statement():
            return self.visit(ctx.for_statement())

        if ctx.switch_statement():
            return self.visit(ctx.switch_statement())

        if ctx.break_statement():
            return BreakStmt()

        if ctx.continue_statement():
            return ContinueStmt()

        if ctx.return_statement():
            return self.visit(ctx.return_statement())

        if ctx.block_statement():
            return self.visit(ctx.block_statement())

        return None

    def visitBlock_statement(self, ctx: TyCParser.Block_statementContext):
        stmts = self.visit(ctx.list_statement()) if ctx.list_statement() else []
        return BlockStmt(stmts)

    def visitVar_statement(self, ctx: TyCParser.Var_statementContext):
        t = self.visit(ctx.var_type())
        name, init = self.visit(ctx.var_decl())
        return VarDecl(t, name, init)

    def visitVar_decl(self, ctx: TyCParser.Var_declContext):
        name = ctx.ID().getText()
        init = self.visit(ctx.expression()) if ctx.expression() else None
        return name, init

    def visitAssign_statement(self, ctx: TyCParser.Assign_statementContext):
        return self.visit(ctx.assignment())

    def visitExpression_statement(self, ctx: TyCParser.Expression_statementContext):
        return self.visit(ctx.expression())

    def visitIf_statement(self, ctx: TyCParser.If_statementContext):
        cond = self.visit(ctx.expression())
        then_stmt = self.visit(ctx.statement(0))
        else_stmt = self.visit(ctx.statement(1)) if ctx.ELSE() else None
        return IfStmt(cond, then_stmt, else_stmt)

    def visitWhile_statement(self, ctx: TyCParser.While_statementContext):
        cond = self.visit(ctx.expression())
        body = self.visit(ctx.statement())
        return WhileStmt(cond, body)

    # =========================================================
    # FOR
    # =========================================================
    def visitFor_statement(self, ctx: TyCParser.For_statementContext):
        init = self.visit(ctx.for_init()) if ctx.for_init() else None
        cond = self.visit(ctx.expression()) if ctx.expression() else None
        update = self.visit(ctx.for_update()) if ctx.for_update() else None
        body = self.visit(ctx.statement())
        return ForStmt(init, cond, update, body)

    def visitFor_init(self, ctx: TyCParser.For_initContext):
        if ctx.var_statement():
            return self.visit(ctx.var_statement())
        return ExprStmt(self.visit(ctx.for_assign_statement()))

    def visitFor_update(self, ctx: TyCParser.For_updateContext):
        if ctx.incdec_update():
            return self.visit(ctx.incdec_update())
        return self.visit(ctx.for_assign_statement())

    def visitFor_assign_statement(self, ctx: TyCParser.For_assign_statementContext):
        lhs = self.visit(ctx.for_lhs())
        rhs = self.visit(ctx.expression())
        return AssignExpr(lhs, rhs)

    def visitFor_lhs(self, ctx: TyCParser.For_lhsContext):
        return self.visit(ctx.lhs())

    def visitBreak_statement(self, ctx: TyCParser.Break_statementContext):
        return BreakStmt()

    def visitContinue_statement(self, ctx: TyCParser.Continue_statementContext):
        return ContinueStmt()

    def visitReturn_statement(self, ctx: TyCParser.Return_statementContext):
        e = self.visit(ctx.expression()) if ctx.expression() else None
        return ReturnStmt(e)

    # =========================================================
    # SWITCH
    # =========================================================
    def visitSwitch_statement(self, ctx: TyCParser.Switch_statementContext):
        expr = self.visit(ctx.expression())
        cases = [self.visit(c) for c in ctx.case_clause()] if ctx.case_clause() else []
        default_case = self.visit(ctx.default_clause()) if ctx.default_clause() else None
        return SwitchStmt(expr, cases, default_case)

    def visitCase_clause(self, ctx: TyCParser.Case_clauseContext):
        expr = self.visit(ctx.expression())
        stmts = self.visit(ctx.list_statement()) if ctx.list_statement() else []
        return CaseStmt(expr, stmts)

    def visitDefault_clause(self, ctx: TyCParser.Default_clauseContext):
        stmts = self.visit(ctx.list_statement()) if ctx.list_statement() else []
        return DefaultStmt(stmts)

    # =========================================================
    # STRUCT
    # =========================================================
    def visitStruct_decl(self, ctx: TyCParser.Struct_declContext):
        name = ctx.ID().getText()
        members = [self.visit(fd) for fd in ctx.field_decl()] if ctx.field_decl() else []
        return StructDecl(name, members)

    def visitField_decl(self, ctx: TyCParser.Field_declContext):
        t = self.visit(ctx.field_type())
        name = ctx.ID().getText()
        return MemberDecl(t, name)

    # =========================================================
    # FUNCTION
    # =========================================================
    def visitFunction_decl(self, ctx: TyCParser.Function_declContext):
        rtype = self.visit(ctx.ret_type()) if ctx.ret_type() else None
        name = ctx.ID().getText()
        params = self.visit(ctx.param_list()) if ctx.param_list() else []
        body = self.visit(ctx.block_statement())
        return FuncDecl(rtype, name, params, body)

    def visitParam_list(self, ctx: TyCParser.Param_listContext):
        return [self.visit(p) for p in ctx.param()]

    def visitParam(self, ctx: TyCParser.ParamContext):
        t = self.visit(ctx.param_type())
        name = ctx.ID().getText()
        return Param(t, name)

    # =========================================================
    # LHS
    # =========================================================
    def visitSimple_lhs(self, ctx: TyCParser.Simple_lhsContext):
        ids = ctx.ID()
        base = Identifier(ids[0].getText())
        if len(ids) == 1:
            return base
        return self._fold_member_access(base, ids[1:])

    def visitAssign_lhs_base(self, ctx: TyCParser.Assign_lhs_baseContext):
        if ctx.simple_lhs():
            return self.visit(ctx.simple_lhs())

        if ctx.func_call() and ctx.member_chain1():
            base = self.visit(ctx.func_call())
            mids = self.visit(ctx.member_chain1())
            return self._fold_member_access(base, mids)

        if ctx.func_call():
            return self.visit(ctx.func_call())

        if ctx.primary_member() and ctx.member_chain1():
            base = self.visit(ctx.primary_member())
            mids = self.visit(ctx.member_chain1())
            return self._fold_member_access(base, mids)

        if ctx.braced_init() and ctx.member_chain1():
            base = self.visit(ctx.braced_init())
            mids = self.visit(ctx.member_chain1())
            return self._fold_member_access(base, mids)

        if ctx.expression() and ctx.member_chain1():
            base = self.visit(ctx.expression())
            mids = self.visit(ctx.member_chain1())
            return self._fold_member_access(base, mids)

        return self.visitChildren(ctx)

    def visitIncdec_assign_lhs(self, ctx: TyCParser.Incdec_assign_lhsContext):
        base = self.visit(ctx.assign_lhs_base())
        ops = []
        for c in ctx.getChildren():
            t = c.getText()
            if t in ("++", "--"):
                ops.append(t)
            else:
                break
        if ops:
            return self._apply_prefix_ops(ops, base)
        return base

    def visitAssign_lhs(self, ctx: TyCParser.Assign_lhsContext):
        return self.visit(ctx.incdec_assign_lhs())

    def visitAssignable_lhs(self, ctx: TyCParser.Assignable_lhsContext):
        return self.visit(ctx.incdec_assign_lhs())

    def visitLhs(self, ctx: TyCParser.LhsContext):
        if ctx.simple_lhs():
            return self.visit(ctx.simple_lhs())

        mids = self.visit(ctx.member_chain1()) if ctx.member_chain1() else []

        if ctx.func_call():
            base = self.visit(ctx.func_call())
            return self._fold_member_access(base, mids)

        if ctx.primary_member():
            base = self.visit(ctx.primary_member())
            return self._fold_member_access(base, mids)

        if ctx.braced_init():
            base = self.visit(ctx.braced_init())
            return self._fold_member_access(base, mids)

        if ctx.lhs():
            base = self.visit(ctx.lhs())
            return self._fold_member_access(base, mids)

        return self.visitChildren(ctx)

    # =========================================================
    # PRIMARY
    # =========================================================
    def visitLiteral(self, ctx: TyCParser.LiteralContext):
        if ctx.INTLIT():
            return IntLiteral(int(ctx.INTLIT().getText()))
        if ctx.FLOATLIT():
            return FloatLiteral(float(ctx.FLOATLIT().getText()))
        raw = self._unescape_string(ctx.STRINGLIT().getText())
        return StringLiteral(raw)

    def visitBraced_init(self, ctx: TyCParser.Braced_initContext):
        exprs = [self.visit(e) for e in ctx.expression()] if ctx.expression() else []
        return StructLiteral(exprs)

    def visitPrimary_member(self, ctx: TyCParser.Primary_memberContext):
        if ctx.ID():
            return Identifier(ctx.ID().getText())
        if ctx.literal():
            return self.visit(ctx.literal())
        return self.visit(ctx.expression())

    def visitPrimary_nocall(self, ctx: TyCParser.Primary_nocallContext):
        if ctx.primary_member():
            return self.visit(ctx.primary_member())
        return self.visit(ctx.braced_init())

    # =========================================================
    # EXPRESSIONS
    # =========================================================
    def visitExpression(self, ctx: TyCParser.ExpressionContext):
        return self.visit(ctx.assignment())

    def visitAssignment(self, ctx: TyCParser.AssignmentContext):
        if ctx.ASSIGN():
            lhs = self.visit(ctx.lhs())
            rhs = self.visit(ctx.assignment())
            return AssignExpr(lhs, rhs)
        return self.visit(ctx.logic_or())

    def visitLogic_or(self, ctx: TyCParser.Logic_orContext):
        nodes = [self.visit(n) for n in ctx.logic_and()]
        e = nodes[0]
        for i in range(1, len(nodes)):
            e = BinaryOp(e, "||", nodes[i])
        return e

    def visitLogic_and(self, ctx: TyCParser.Logic_andContext):
        nodes = [self.visit(n) for n in ctx.equality()]
        e = nodes[0]
        for i in range(1, len(nodes)):
            e = BinaryOp(e, "&&", nodes[i])
        return e

    def visitEquality(self, ctx: TyCParser.EqualityContext):
        nodes = [self.visit(n) for n in ctx.relational()]
        if len(nodes) == 1:
            return nodes[0]
        e = nodes[0]
        idx = 1
        for c in ctx.getChildren():
            t = getattr(c, "getText", lambda: "")()
            if t in ("==", "!="):
                e = BinaryOp(e, t, nodes[idx])
                idx += 1
        return e

    def visitRelational(self, ctx: TyCParser.RelationalContext):
        nodes = [self.visit(n) for n in ctx.additive()]
        if len(nodes) == 1:
            return nodes[0]
        e = nodes[0]
        idx = 1
        for c in ctx.getChildren():
            t = getattr(c, "getText", lambda: "")()
            if t in ("<", "<=", ">", ">="):
                e = BinaryOp(e, t, nodes[idx])
                idx += 1
        return e

    def visitAdditive(self, ctx: TyCParser.AdditiveContext):
        nodes = [self.visit(n) for n in ctx.multiplicative()]
        if len(nodes) == 1:
            return nodes[0]
        e = nodes[0]
        idx = 1
        for c in ctx.getChildren():
            t = getattr(c, "getText", lambda: "")()
            if t in ("+", "-"):
                e = BinaryOp(e, t, nodes[idx])
                idx += 1
        return e

    def visitMultiplicative(self, ctx: TyCParser.MultiplicativeContext):
        nodes = [self.visit(n) for n in ctx.unary()]
        if len(nodes) == 1:
            return nodes[0]
        e = nodes[0]
        idx = 1
        for c in ctx.getChildren():
            t = getattr(c, "getText", lambda: "")()
            if t in ("*", "/", "%"):
                e = BinaryOp(e, t, nodes[idx])
                idx += 1
        return e

    def visitUnary(self, ctx: TyCParser.UnaryContext):
        if ctx.incdec_prefix():
            return self.visit(ctx.incdec_prefix())

        if ctx.getChildCount() == 2:
            op = ctx.getChild(0).getText()
            rhs = self.visit(ctx.unary())
            return PrefixOp(op, rhs)

        return self.visit(ctx.postfix_expr())

    def visitIncdec_prefix(self, ctx: TyCParser.Incdec_prefixContext):
        ops = []
        for c in ctx.getChildren():
            t = getattr(c, "getText", lambda: "")()
            if t in ("++", "--"):
                ops.append(t)
            else:
                break
        operand = self.visit(ctx.postfix_expr())
        return self._apply_prefix_ops(ops, operand)

    # =========================================================
    # FOR UPDATE
    # =========================================================
    def visitIncdec_update(self, ctx: TyCParser.Incdec_updateContext):
        if ctx.update_mix():
            return self.visit(ctx.update_mix())
        if ctx.update_prefix():
            return self.visit(ctx.update_prefix())
        return self.visit(ctx.update_postfix())

    def visitUpdate_mix(self, ctx: TyCParser.Update_mixContext):
        children = list(ctx.getChildren())

        prefix_ops = []
        i = 0
        while i < len(children):
            t = children[i].getText()
            if t in ("++", "--"):
                prefix_ops.append(t)
                i += 1
            else:
                break

        operand = self.visit(ctx.update_operand())

        postfix_ops = []
        for c in children[::-1]:
            t = c.getText()
            if t in ("++", "--"):
                postfix_ops.append(t)
            else:
                break
        postfix_ops.reverse()

        e = operand
        if postfix_ops:
            e = self._apply_postfix_ops(e, postfix_ops)
        if prefix_ops:
            e = self._apply_prefix_ops(prefix_ops, e)
        return e

    def visitUpdate_prefix(self, ctx: TyCParser.Update_prefixContext):
        ops = [c.getText() for c in ctx.getChildren() if c.getText() in ("++", "--")]
        operand = self.visit(ctx.update_operand())
        return self._apply_prefix_ops(ops, operand)

    def visitUpdate_postfix(self, ctx: TyCParser.Update_postfixContext):
        operand = self.visit(ctx.update_operand())
        ops = [c.getText() for c in ctx.getChildren() if c.getText() in ("++", "--")]
        return self._apply_postfix_ops(operand, ops)

    def visitUpdate_operand(self, ctx: TyCParser.Update_operandContext):
        signs = []
        for c in ctx.getChildren():
            t = c.getText()
            if t in ("+", "-"):
                signs.append(t)
            else:
                break

        core = None
        if ctx.lhs():
            core = self.visit(ctx.lhs())
        elif ctx.braced_init():
            core = self.visit(ctx.braced_init())
        elif ctx.func_call():
            core = self.visit(ctx.func_call())
        elif ctx.literal():
            core = self.visit(ctx.literal())
        elif ctx.expression():
            core = self.visit(ctx.expression())
        else:
            core = self.visitChildren(ctx)

        if signs:
            core = self._apply_prefix_ops(signs, core)
        return core

    # =========================================================
    # POSTFIX
    # =========================================================
    def visitFunc_call(self, ctx: TyCParser.Func_callContext):
        name = ctx.ID().getText()
        args = self.visit(ctx.argument_list()) if ctx.argument_list() else []
        return FuncCall(name, args)

    def visitArgument_list(self, ctx: TyCParser.Argument_listContext):
        return [self.visit(e) for e in ctx.expression()]

    def visitMember_chain(self, ctx: TyCParser.Member_chainContext):
        return [ma.ID() for ma in ctx.member_access()] if ctx.member_access() else []

    def visitMember_chain1(self, ctx: TyCParser.Member_chain1Context):
        return [ma.ID() for ma in ctx.member_access()]

    def visitMember_access(self, ctx: TyCParser.Member_accessContext):
        return ctx.ID()

    def visitMember_chain_call(self, ctx: TyCParser.Member_chain_callContext):
        return [ma.ID() for ma in ctx.member_access_call()] if ctx.member_access_call() else []

    def visitMember_access_call(self, ctx: TyCParser.Member_access_callContext):
        return ctx.ID()

    def visitPostfix_incdec(self, ctx: TyCParser.Postfix_incdecContext):
        return ctx.getText()

    def visitPrefix_incdec_simple(self, ctx: TyCParser.Prefix_incdec_simpleContext):
        ops = []
        for c in ctx.getChildren():
            t = getattr(c, "getText", lambda: "")()
            if t in ("++", "--"):
                ops.append(t)
            else:
                break
        operand = self.visit(ctx.incdec_operand())
        return self._apply_prefix_ops(ops, operand)

    def visitPrefix_incdec_member(self, ctx: TyCParser.Prefix_incdec_memberContext):
        ops = []
        for c in ctx.getChildren():
            t = getattr(c, "getText", lambda: "")()
            if t in ("++", "--"):
                ops.append(t)
            else:
                break
        base = Identifier(ctx.ID().getText())
        mids = self.visit(ctx.member_chain1())
        operand = self._fold_member_access(base, mids)
        return self._apply_prefix_ops(ops, operand)

    def visitIncdec_operand(self, ctx: TyCParser.Incdec_operandContext):
        if ctx.ID():
            return Identifier(ctx.ID().getText())
        if ctx.INTLIT():
            return IntLiteral(int(ctx.INTLIT().getText()))
        if ctx.FLOATLIT():
            return FloatLiteral(float(ctx.FLOATLIT().getText()))
        if ctx.incdec_paren():
            return self.visit(ctx.incdec_paren())
        return self.visit(ctx.lhs())

    def visitIncdec_paren(self, ctx: TyCParser.Incdec_parenContext):
        if ctx.incdec_paren():
            return self.visit(ctx.incdec_paren())

        if ctx.ID():
            atom = Identifier(ctx.ID().getText())
        elif ctx.INTLIT():
            atom = IntLiteral(int(ctx.INTLIT().getText()))
        else:
            atom = FloatLiteral(float(ctx.FLOATLIT().getText()))

        signs = []
        for c in ctx.getChildren():
            t = getattr(c, "getText", lambda: "")()
            if t in ("+", "-"):
                signs.append(t)

        return self._apply_prefix_ops(signs, atom) if signs else atom

    def visitPostfix_expr(self, ctx: TyCParser.Postfix_exprContext):
        if ctx.prefix_incdec_member():
            return self.visit(ctx.prefix_incdec_member())

        base = None
        member_ids = []
        postfix_ops = [p.getText() for p in ctx.postfix_incdec()] if ctx.postfix_incdec() else []

        if ctx.primary_member():
            base = self.visit(ctx.primary_member())
            member_ids = self.visit(ctx.member_chain()) if ctx.member_chain() else []

        elif ctx.braced_init():
            base = self.visit(ctx.braced_init())
            member_ids = self.visit(ctx.member_chain()) if ctx.member_chain() else []

        elif ctx.primary_nocall():
            base = self.visit(ctx.primary_nocall())

        elif ctx.func_call() and ctx.member_chain_call():
            base = self.visit(ctx.func_call())
            member_ids = self.visit(ctx.member_chain_call())

        elif ctx.func_call():
            base = self.visit(ctx.func_call())

        elif ctx.prefix_incdec_simple():
            pctx = ctx.prefix_incdec_simple()

            prefix_ops = []
            for c in pctx.getChildren():
                t = getattr(c, "getText", lambda: "")()
                if t in ("++", "--"):
                    prefix_ops.append(t)
                else:
                    break

            operand = self.visit(pctx.incdec_operand())

            if postfix_ops:
                operand = self._apply_postfix_ops(operand, postfix_ops)
                postfix_ops = []

            base = self._apply_prefix_ops(prefix_ops, operand)

        if member_ids:
            base = self._fold_member_access(base, member_ids)

        if postfix_ops:
            base = self._apply_postfix_ops(base, postfix_ops)

        return base