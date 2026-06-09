grammar TyC;

@lexer::header {
from lexererr import *
}

@lexer::members {
def emit(self):
    tk = self.type
    if tk == self.UNCLOSE_STRING:
        result = super().emit()
        text = result.text
        if text.endswith('\r\n'):
            text = text[:-2]
        elif text.endswith('\n') or text.endswith('\r'):
            text = text[:-1]
        raise UncloseString(text)
    elif tk == self.ILLEGAL_ESCAPE:
        result = super().emit()
        raise IllegalEscape(result.text)
    elif tk == self.ERROR_CHAR:
        result = super().emit()
        raise ErrorToken(result.text)
    else:
        return super().emit()
}

options {
    language = Python3;
}

// ================= PARSER =================

program: top_level* EOF;

top_level
    : struct_decl
    | function_decl
    ;

// ================= TYPES =================

var_type: INT | FLOAT | STRING | AUTO | ID;
param_type: INT | FLOAT | STRING | ID;
field_type: INT | FLOAT | STRING | ID;

ret_type: VOID | nonauto_type;
nonauto_type: INT | FLOAT | STRING | ID;

// ================= STATEMENTS =================

list_statement: statement+;

statement
    : var_statement SEMI
    | assign_statement SEMI
    | expression_statement SEMI
    | if_statement
    | while_statement
    | for_statement
    | switch_statement
    | break_statement SEMI
    | continue_statement SEMI
    | return_statement SEMI
    | block_statement
    ;

block_statement: LBRACE list_statement? RBRACE;

var_statement: var_type var_decl;
var_decl: ID (ASSIGN expression)?;

assign_statement: assignment;
expression_statement: expression;

if_statement: IF LP expression RP statement (ELSE statement)?;
while_statement: WHILE LP expression RP statement;

// ================= FOR =================

for_statement: FOR LP for_init? SEMI expression? SEMI for_update? RP statement;

for_init: var_statement | for_assign_statement;

for_update: incdec_update | for_assign_statement;

for_assign_statement: for_lhs ASSIGN expression;

for_lhs
    : lhs
    ;

break_statement: BREAK;
continue_statement: CONTINUE;
return_statement: RETURN expression?;

// ================= FOR-UPDATE INC / DEC =================

incdec_update
    : update_mix
    | update_prefix
    | update_postfix
    ;

update_mix
    : (PLUSPLUS | MINUSMINUS)+ update_operand (PLUSPLUS | MINUSMINUS)+
    ;

update_prefix
    : (PLUSPLUS | MINUSMINUS)+ update_operand
    ;

update_postfix
    : update_operand (PLUSPLUS | MINUSMINUS)+
    ;

update_operand
    : LP expression RP
    | braced_init
    | lhs
    | func_call
    | literal
    ;

// ================= SWITCH =================

switch_statement
    : SWITCH LP expression RP LBRACE case_clause* default_clause? case_clause* RBRACE
    ;

case_clause: CASE expression COLON list_statement?;
default_clause: DEFAULT COLON list_statement?;

// ================= STRUCT =================

struct_decl
    : STRUCT ID LBRACE RBRACE SEMI
    | STRUCT ID LBRACE field_decl+ RBRACE SEMI
    ;

field_decl: field_type ID SEMI;

// ================= FUNCTION =================

function_decl: ret_type? ID LP param_list? RP block_statement;
param_list: param (COMMA param)*;
param: param_type ID;

// ================= LHS =================

simple_lhs: ID (DOT ID)*;

assign_lhs_base
    : simple_lhs
    | func_call
    | func_call member_chain1
    | primary_member member_chain1
    | LP expression RP member_chain1
    | braced_init member_chain1
    ;

incdec_assign_lhs
    : (PLUSPLUS | MINUSMINUS)+ assign_lhs_base
    | assign_lhs_base
    ;

assign_lhs: incdec_assign_lhs;
assignable_lhs: incdec_assign_lhs;

lhs
    : simple_lhs
    | func_call member_chain1
    | primary_member member_chain1
    | braced_init member_chain1
    | LP lhs RP member_chain1
    ;

// ================= PRIMARY =================

literal: INTLIT | FLOATLIT | STRINGLIT;

braced_init: LBRACE (expression (COMMA expression)*)? RBRACE;

primary_member
    : ID
    | literal
    | LP expression RP
    ;

primary_nocall
    : primary_member
    | braced_init
    ;

// ================= EXPRESSIONS =================

expression: assignment;

assignment
    : lhs ASSIGN assignment
    | logic_or
    ;

logic_or: logic_and (OROR logic_and)*;
logic_and: equality (ANDAND equality)*;
equality: relational ((EQEQ | NEQ) relational)*;
relational: additive ((LT | LE | GT | GE) additive)*;
additive: multiplicative ((PLUS | MINUS) multiplicative)*;
multiplicative: unary ((MUL | DIV | MOD) unary)*;

unary
    : incdec_prefix
    | (NOT | PLUS | MINUS) unary
    | postfix_expr
    ;

incdec_prefix: (PLUSPLUS | MINUSMINUS)+ postfix_expr;

// ================= POSTFIX =================

postfix_expr
    : primary_member member_chain postfix_incdec*
    | braced_init member_chain postfix_incdec*
    | primary_nocall postfix_incdec*
    | func_call member_chain_call postfix_incdec*
    | func_call postfix_incdec*
    | prefix_incdec_simple postfix_incdec*
    | prefix_incdec_member
    ;

func_call: ID LP argument_list? RP;
argument_list: expression (COMMA expression)*;

member_chain: member_access*;
member_chain1: member_access+;
member_access: DOT ID;

member_chain_call: member_access_call*;
member_access_call: DOT ID;

postfix_incdec: PLUSPLUS | MINUSMINUS;

// ================= PREFIX INC / DEC =================

prefix_incdec_simple: (PLUSPLUS | MINUSMINUS)+ incdec_operand;
prefix_incdec_member: (PLUSPLUS | MINUSMINUS)+ ID member_chain1;

incdec_operand
    : ID
    | INTLIT
    | FLOATLIT
    | LP incdec_paren RP
    | LP lhs RP
    ;

incdec_paren
    : (PLUS | MINUS)* (ID | INTLIT | FLOATLIT)
    | LP incdec_paren RP
    ;

// ================= LEXER =================

// ---------- Keywords ----------
AUTO     : 'auto';
IF       : 'if';
ELSE     : 'else';
WHILE    : 'while';
FOR      : 'for';
SWITCH   : 'switch';
CASE     : 'case';
DEFAULT  : 'default';
BREAK    : 'break';
CONTINUE : 'continue';
RETURN   : 'return';
STRUCT   : 'struct';

INT      : 'int';
FLOAT    : 'float';
STRING   : 'string';
VOID     : 'void';

// ---------- Operators ----------
EQEQ       : '==';
NEQ        : '!=';
LE         : '<=';
GE         : '>=';
ANDAND     : '&&';
OROR       : '||';
PLUSPLUS   : '++';
MINUSMINUS : '--';

ASSIGN : '=';
LT     : '<';
GT     : '>';
PLUS   : '+';
MINUS  : '-';
MUL    : '*';
DIV    : '/';
MOD    : '%';
NOT    : '!';

// ---------- Separators ----------
LBRACE : '{';
RBRACE : '}';
LP     : '(';
RP     : ')';
SEMI   : ';';
COMMA  : ',';
COLON  : ':';
DOT    : '.';

// ---------- Numbers ----------
FLOATLIT
    : DIGITS '.' DIGITS? EXP?
    | '.' DIGITS EXP?
    | DIGITS EXP
    ;

INTLIT
    : DIGITS
    ;

fragment DIGITS : [0-9]+;
fragment EXP    : [eE] [+\-]? DIGITS;

// ================= STRINGS =================

fragment ESC_SEQ
    : '\\' [btnfr"\\]
    ;

fragment STR_CHAR
    : ESC_SEQ
    | ~["\\\r\n]
    ;

STRINGLIT
    : '"' STR_CHAR* '"'
      { self.text = self.text[1:-1]; }
    ;

UNCLOSE_STRING
    : '"' STR_CHAR* '\\'? ('\n' | '\r\n' | EOF)
      {
        if self.text.endswith('\r\n'):
            raise UncloseString(self.text[1:-2])
        elif self.text.endswith('\n'):
            raise UncloseString(self.text[1:-1])
        else:
            raise UncloseString(self.text[1:])
      }
    ;

ILLEGAL_ESCAPE
    : '"' STR_CHAR* '\\' ~[btnfr"\\\r\n]
      { self.text = self.text[1:]; }
    ;

// ---------- Identifiers ----------
ID : [a-zA-Z_][a-zA-Z0-9_]*;

// ---------- Comments & Whitespace ----------
LINE_COMMENT  : '//' ~[\r\n]* -> skip;
BLOCK_COMMENT : '/*' .*? '*/' -> skip;
WS            : [ \t\r\n\f]+ -> skip;

// ---------- Error ----------
ERROR_CHAR : .;