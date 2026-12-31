/*
Copyright (c) 2024, RTE (https://www.rte-france.com)

See AUTHORS.txt

This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this
file, You can obtain one at http://mozilla.org/MPL/2.0/.

SPDX-License-Identifier: MPL-2.0

This file is part of the Antares project.
*/

grammar Expr;
portFieldExpr : IDENTIFIER '.' IDENTIFIER;
/* To match the whole input */
fullexpr: expr EOF;

expr
    : atom                                     # unsignedAtom
    | <assoc=right> expr '^' expr              # power
    | '-' expr                                 # negation
    | '(' expr ')'                             # expression
    | expr op=('/' | '*') expr                 # muldiv
    | expr op=('+' | '-') expr                 # addsub
    | expr op=(EQ | COMPARISON) expr           # comparison
    | 'sum' '(' expr ')'                       # allTimeSum
    | 'sum_connections' '(' portFieldExpr ')'  # portFieldSum
    | 'sum' '(' from=sum_bound '..' to=sum_bound ',' expr ')'  # timeSum
    | 'sum_over' '(' IDENTIFIER ',' expr ')'   # sumOver
    | IDENTIFIER '(' argList? ')'              # function
    | IDENTIFIER '[' indexList ']'             # bracketIndex
    | '(' expr ')' '[' indexList ']'           # bracketIndexExpr
    ;

argList : expr (',' expr)* ;

// Comma-separated index entries, in any order. Whether a bareEntry is a set shift
// (`X[fuel + 1]`) or a time index (`X[p + 1]`) is decided by
// ExpressionNodeBuilderVisitor, which also checks the entry combinations.
indexList : indexEntry (',' indexEntry)* ;

indexEntry
    : shift                                # timeShiftEntry
    | (TIME | IDENTIFIER) EQ index_amount  # keywordEntry
    | index_amount                         # bareEntry
    ;

// A time sum bound is either relative to the current time step ("t", "t + ...",
// "t - ...") or an absolute time index (an expression without "t").
sum_bound
    : shift
    | index_amount
    ;

atom
    : NUMBER                                   # number
    | IDENTIFIER                               # identifier
    ;

// A shift is "t" followed by additive terms: "t - d + 1" is t + (-d + 1).
shift: TIME (ops+=('+' | '-') terms+=amount_term)*;

// Arithmetic of the terms inside brackets (time shifts, time indices, set
// positions "x[fuel=p]", set shifts "x[fuel+p]") and of time sum bounds:
// numbers, parameters, scalar functions, block_index(), + - * / ^ and
// parentheses. No variables, port fields, time operators, sums or comparisons.
// Parameters must be time-independent (checked when the model is created).
// A unary minus only starts an expression: "-1", "t + (-1)", not "t + -1".
index_amount: neg='-'? amount_term (ops+=('+' | '-') terms+=amount_term)*;

amount_term: amount_power (ops+=('*' | '/') factors+=amount_power)*;

// Right-associative: "2^3^2" is 2^(3^2).
amount_power: amount_factor ('^' amount_power)?;

amount_factor
    : NUMBER                                               # amountNumber
    | IDENTIFIER                                           # amountIdentifier
    | IDENTIFIER '(' (index_amount (',' index_amount)*)? ')'  # amountFunction
    | '(' index_amount ')'                                 # amountParenthesis
    ;


fragment DIGIT         : [0-9] ;
fragment CHAR          : [a-zA-Z_];
fragment CHAR_OR_DIGIT : (CHAR | DIGIT);

NUMBER        : DIGIT+ ('.' DIGIT+)?;
TIME          : 't';
IDENTIFIER    : CHAR CHAR_OR_DIGIT*;
EQ            : '=';
COMPARISON    : ( '>=' | '<=' );

WS: (' ' | '\t' | '\r'| '\n') -> skip;
