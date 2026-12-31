# Generated from Expr.g4 by ANTLR 4.13.2
from antlr4 import *

if "." in __name__:
    from .ExprParser import ExprParser
else:
    from ExprParser import ExprParser

# This class defines a complete generic visitor for a parse tree produced by ExprParser.


class ExprVisitor(ParseTreeVisitor):

    # Visit a parse tree produced by ExprParser#portFieldExpr.
    def visitPortFieldExpr(self, ctx: ExprParser.PortFieldExprContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#fullexpr.
    def visitFullexpr(self, ctx: ExprParser.FullexprContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#portFieldSum.
    def visitPortFieldSum(self, ctx: ExprParser.PortFieldSumContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#negation.
    def visitNegation(self, ctx: ExprParser.NegationContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#unsignedAtom.
    def visitUnsignedAtom(self, ctx: ExprParser.UnsignedAtomContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#expression.
    def visitExpression(self, ctx: ExprParser.ExpressionContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#comparison.
    def visitComparison(self, ctx: ExprParser.ComparisonContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#allTimeSum.
    def visitAllTimeSum(self, ctx: ExprParser.AllTimeSumContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#sumOver.
    def visitSumOver(self, ctx: ExprParser.SumOverContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#addsub.
    def visitAddsub(self, ctx: ExprParser.AddsubContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#bracketIndex.
    def visitBracketIndex(self, ctx: ExprParser.BracketIndexContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#muldiv.
    def visitMuldiv(self, ctx: ExprParser.MuldivContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#timeSum.
    def visitTimeSum(self, ctx: ExprParser.TimeSumContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#bracketIndexExpr.
    def visitBracketIndexExpr(self, ctx: ExprParser.BracketIndexExprContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#function.
    def visitFunction(self, ctx: ExprParser.FunctionContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#power.
    def visitPower(self, ctx: ExprParser.PowerContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#argList.
    def visitArgList(self, ctx: ExprParser.ArgListContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#indexList.
    def visitIndexList(self, ctx: ExprParser.IndexListContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#timeShiftEntry.
    def visitTimeShiftEntry(self, ctx: ExprParser.TimeShiftEntryContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#keywordEntry.
    def visitKeywordEntry(self, ctx: ExprParser.KeywordEntryContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#bareEntry.
    def visitBareEntry(self, ctx: ExprParser.BareEntryContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#sum_bound.
    def visitSum_bound(self, ctx: ExprParser.Sum_boundContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#number.
    def visitNumber(self, ctx: ExprParser.NumberContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#identifier.
    def visitIdentifier(self, ctx: ExprParser.IdentifierContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#shift.
    def visitShift(self, ctx: ExprParser.ShiftContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#index_amount.
    def visitIndex_amount(self, ctx: ExprParser.Index_amountContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#amount_term.
    def visitAmount_term(self, ctx: ExprParser.Amount_termContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#amount_power.
    def visitAmount_power(self, ctx: ExprParser.Amount_powerContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#amountNumber.
    def visitAmountNumber(self, ctx: ExprParser.AmountNumberContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#amountIdentifier.
    def visitAmountIdentifier(self, ctx: ExprParser.AmountIdentifierContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#amountFunction.
    def visitAmountFunction(self, ctx: ExprParser.AmountFunctionContext):
        return self.visitChildren(ctx)

    # Visit a parse tree produced by ExprParser#amountParenthesis.
    def visitAmountParenthesis(self, ctx: ExprParser.AmountParenthesisContext):
        return self.visitChildren(ctx)


del ExprParser
