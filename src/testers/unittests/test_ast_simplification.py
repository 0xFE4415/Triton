#!/usr/bin/env python3
# coding: utf-8
"""Testing AST simplification."""

import unittest

from triton import *


class TestAstSimplification1(unittest.TestCase):

    """Testing AST simplification."""

    def setUp(self):
        self.ctx = TritonContext()
        self.ctx.setArchitecture(ARCH.X86_64)
        self.ctx.addCallback(CALLBACK.SYMBOLIC_SIMPLIFICATION, self.xor_1)
        self.ctx.addCallback(CALLBACK.SYMBOLIC_SIMPLIFICATION, self.xor_2)
        self.astCtxt = self.ctx.getAstContext()

    def test_simplification(self):
        a = self.astCtxt.bv(1, 8)
        b = self.astCtxt.bv(2, 8)

        # Example 1
        c = a ^ a
        c = self.ctx.simplify(c)
        self.assertEqual(str(c), "(_ bv0 8)")

        c = a ^ b
        c = self.ctx.simplify(c)
        self.assertEqual(str(c), "(bvxor (_ bv1 8) (_ bv2 8))")

        c = (a & ~b) | (~a & b)
        c = self.ctx.simplify(c)
        self.assertEqual(str(c), "(bvxor (_ bv1 8) (_ bv2 8))")

        # Example 2 - forme B
        c = (~b & a) | (~a & b)
        c = self.ctx.simplify(c)
        self.assertEqual(str(c), "(bvxor (_ bv1 8) (_ bv2 8))")

        # Example 2 - forme C
        c = (~b & a) | (b & ~a)
        c = self.ctx.simplify(c)
        self.assertEqual(str(c), "(bvxor (_ bv1 8) (_ bv2 8))")

        # Example 2 - forme D
        c = (b & ~a) | (~b & a)
        c = self.ctx.simplify(c)
        self.assertEqual(str(c), "(bvxor (_ bv2 8) (_ bv1 8))")
        return

    # a ^ a -> a = 0
    @staticmethod
    def xor_1(ctx, node):
        if node.getType() == AST_NODE.BVXOR:
            if node.getChildren()[0].equalTo(node.getChildren()[1]):
                return ctx.getAstContext().bv(0, node.getBitvectorSize())
        return node


    # ((a & ~b) | (~a & b)) -> (a ^ b)
    @staticmethod
    def xor_2(ctx, node):

        def getNot(node):
            a = node.getChildren()[0]
            b = node.getChildren()[1]
            if a.getType() == AST_NODE.BVNOT and b.getType() != AST_NODE.BVNOT:
                return a
            if b.getType() == AST_NODE.BVNOT and a.getType() != AST_NODE.BVNOT:
                return b
            return None

        def getNonNot(node):
            a = node.getChildren()[0]
            b = node.getChildren()[1]
            if a.getType() != AST_NODE.BVNOT and b.getType() == AST_NODE.BVNOT:
                return a
            if b.getType() != AST_NODE.BVNOT and a.getType() == AST_NODE.BVNOT:
                return b
            return None

        if node.getType() == AST_NODE.BVOR:
            c1 = node.getChildren()[0]
            c2 = node.getChildren()[1]
            if c1.getType() == AST_NODE.BVAND and c2.getType() == AST_NODE.BVAND:
                c1_not    = getNot(c1)
                c2_not    = getNot(c2)
                c1_nonNot = getNonNot(c1)
                c2_nonNot = getNonNot(c2)
                if c1_not.equalTo(~c2_nonNot) and c2_not.equalTo(~c1_nonNot):
                    return c1_nonNot ^ c2_nonNot

        return node


class TestAstSimplification2(unittest.TestCase):

    """Testing AST simplification. From #740."""

    def setUp(self):
        self.ctx = TritonContext()
        self.ctx.setArchitecture(ARCH.X86_64)
        self.ctx.addCallback(CALLBACK.SYMBOLIC_SIMPLIFICATION, self.simplification_0)
        self.astCtxt = self.ctx.getAstContext()

    def test_simplification(self):
        #  (bvadd
        #    (bvadd
        #        (bvsub SymVar_2 (_ bv2142533311 64))
        #        (_ bv1 64)
        #    )
        #    (_ bv2142533311 64)
        #  )
        a = self.astCtxt.bv(1, 64)
        b = self.astCtxt.bv(2142533311, 64)
        c = self.astCtxt.variable(self.ctx.newSymbolicVariable(64))
        node = (((c - b) + a) + b)
        snode = self.ctx.simplify(node)
        self.assertEqual(node.getType(), AST_NODE.BVADD)
        self.assertEqual(node.getChildren()[0], c)
        self.assertEqual(node.getChildren()[1], a)

    @staticmethod
    def simplification_0(ctx, node):
        # (((var - val1) + val2) + val1) => (var + val2)
        if node.getType() == AST_NODE.BVADD:
            c0 = node.getChildren()[0] # ((var + val1) + val2)
            c1 = node.getChildren()[1] # val1
            if c0.getType() == AST_NODE.BVADD and c1.getType() == AST_NODE.BV:
                c00 = c0.getChildren()[0] # (var + val1)
                c01 = c0.getChildren()[1] # val2
                # ((var + val1) + val2)
                if c00.getType() == AST_NODE.BVSUB and c01.getType() == AST_NODE.BV:
                        c000 = c00.getChildren()[0] # var
                        c001 = c00.getChildren()[1] # val1
                        # (var + val1)
                        if c001.getType() == AST_NODE.BV and c001.evaluate() == c1.evaluate():
                            # return (var + val2)
                            return c000 + c01
        return node


class TestAstSimplification3(unittest.TestCase):

    """Testing AST simplification"""

    def setUp(self):
        self.ctx = TritonContext()
        self.ctx.setArchitecture(ARCH.X86)
        self.ast = self.ctx.getAstContext()

    def proof(self, n):
        if self.ctx.isSat(self.ast.lnot(n)) == True:
            return False
        return True

    def test_add1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvadd(a, b)
        self.assertTrue(self.proof(n == a))

    def test_add2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvadd(b, a)
        self.assertTrue(self.proof(n == a))

    def test_and1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvand(a, b)
        self.assertTrue(self.proof(n == 0))

    def test_and2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvand(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_and3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(-1, 32)
        n = self.ast.bvand(b, a)
        self.assertTrue(self.proof(n == a))

    def test_and4(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(-1, 32)
        n = self.ast.bvand(a, b)
        self.assertTrue(self.proof(n == a))

    def test_and5(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.bvand(a, a)
        self.assertTrue(self.proof(n == a))

    def test_ashr1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvashr(a, b)
        self.assertTrue(self.proof(n == a))

    def test_ashr2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvashr(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_lshr1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvlshr(a, b)
        self.assertTrue(self.proof(n == a))

    def test_lshr2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvlshr(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_lshr3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(32, 32)
        n = self.ast.bvlshr(a, b)
        self.assertTrue(self.proof(n == 0))

    def test_mul1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvmul(a, b)
        self.assertTrue(self.proof(n == 0))

    def test_mul2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvmul(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_or1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvor(b, a)
        self.assertTrue(self.proof(n == a))

    def test_or2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvor(a, b)
        self.assertTrue(self.proof(n == a))

    def test_or3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(-1, 32)
        n = self.ast.bvor(a, b)
        self.assertTrue(self.proof(n == -1))

    def test_or4(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(-1, 32)
        n = self.ast.bvor(b, a)
        self.assertTrue(self.proof(n == -1))

    def test_or5(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.bvor(a, a)
        self.assertTrue(self.proof(n == a))

    def test_sdiv1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(1, 32)
        n = self.ast.bvsdiv(a, b)
        self.assertTrue(self.proof(n == a))

    def test_shl1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvshl(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_shl2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvshl(a, b)
        self.assertTrue(self.proof(n == a))

    def test_shl3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(33, 32)
        n = self.ast.bvshl(a, b)
        self.assertTrue(self.proof(n == 0))

    def test_sub1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvsub(a, b)
        self.assertTrue(self.proof(n == a))

    def test_sub2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvsub(b, a)
        self.assertTrue(self.proof(n == -a))

    def test_sub3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.bvsub(a, a)
        self.assertTrue(self.proof(n == 0))

    def test_udiv(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(1, 32)
        n = self.ast.bvudiv(a, b)
        self.assertTrue(self.proof(n == a))

    def test_xor1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvxor(a, b)
        self.assertTrue(self.proof(n == a))

    def test_xor2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvxor(b, a)
        self.assertTrue(self.proof(n == a))

    def test_xor3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.bvxor(a, a)
        self.assertTrue(self.proof(n == 0))


class TestAstSimplification4(unittest.TestCase):

    """Testing AST simplification"""

    def setUp(self):
        self.ctx = TritonContext()
        self.ctx.setArchitecture(ARCH.X86)
        self.ast = self.ctx.getAstContext()
        self.ctx.setMode(MODE.AST_OPTIMIZATIONS, True)

    def proof(self, n):
        if self.ctx.isSat(self.ast.lnot(n)) == True:
            return False
        return True

    def test_add1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvadd(a, b)
        self.assertTrue(self.proof(n == a))

    def test_add2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvadd(b, a)
        self.assertTrue(self.proof(n == a))

    def test_and1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvand(a, b)
        self.assertTrue(self.proof(n == 0))

    def test_and2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvand(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_and3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(-1, 32)
        n = self.ast.bvand(b, a)
        self.assertTrue(self.proof(n == a))

    def test_and4(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(-1, 32)
        n = self.ast.bvand(a, b)
        self.assertTrue(self.proof(n == a))

    def test_and5(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.bvand(a, a)
        self.assertTrue(self.proof(n == a))

    def test_ashr1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvashr(a, b)
        self.assertTrue(self.proof(n == a))

    def test_ashr2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvashr(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_lshr1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvlshr(a, b)
        self.assertTrue(self.proof(n == a))

    def test_lshr2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvlshr(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_lshr3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(32, 32)
        n = self.ast.bvlshr(a, b)
        self.assertTrue(self.proof(n == 0))

    def test_mul1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvmul(a, b)
        self.assertTrue(self.proof(n == 0))

    def test_mul2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvmul(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_mul3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(1, 32)
        n = self.ast.bvmul(b, a)
        self.assertEqual(str(n), "SymVar_0")
        n = self.ast.bvmul(a, b)
        self.assertEqual(str(n), "SymVar_0")

    def test_or1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvor(b, a)
        self.assertTrue(self.proof(n == a))

    def test_or2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvor(a, b)
        self.assertTrue(self.proof(n == a))

    def test_or3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(-1, 32)
        n = self.ast.bvor(a, b)
        self.assertTrue(self.proof(n == -1))

    def test_or4(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(-1, 32)
        n = self.ast.bvor(b, a)
        self.assertTrue(self.proof(n == -1))

    def test_or5(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.bvor(a, a)
        self.assertTrue(self.proof(n == a))

    def test_sdiv1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(1, 32)
        n = self.ast.bvsdiv(a, b)
        self.assertTrue(self.proof(n == a))

    def test_shl1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvshl(b, a)
        self.assertTrue(self.proof(n == 0))

    def test_shl2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvshl(a, b)
        self.assertTrue(self.proof(n == a))

    def test_shl3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(33, 32)
        n = self.ast.bvshl(a, b)
        self.assertTrue(self.proof(n == 0))

    def test_sub1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvsub(a, b)
        self.assertTrue(self.proof(n == a))

    def test_sub2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvsub(b, a)
        self.assertTrue(self.proof(n == -a))

    def test_sub3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.bvsub(a, a)
        self.assertTrue(self.proof(n == 0))

    def test_udiv(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(1, 32)
        n = self.ast.bvudiv(a, b)
        self.assertTrue(self.proof(n == a))

    def test_xor1(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvxor(a, b)
        self.assertTrue(self.proof(n == a))

    def test_xor2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.bv(0, 32)
        n = self.ast.bvxor(b, a)
        self.assertTrue(self.proof(n == a))

    def test_xor3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.bvxor(a, a)
        self.assertTrue(self.proof(n == 0))

    def test_extract_concat(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(8))
        n = self.ast.extract(7, 0, self.ast.concat([self.ast.bv(0, 24), a]))
        self.assertEqual(str(n), "SymVar_0")

    def test_extract_concat_2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(8))
        c = [self.ast.bv(1, 8), self.ast.bv(2, 8), self.ast.bv(3, 8), a]
        n = self.ast.extract(7, 0, self.ast.concat(c))
        self.assertEqual(str(n), "SymVar_0")
        n = self.ast.extract(15, 8, self.ast.concat(c))
        self.assertEqual(str(n), "(_ bv3 8)")
        n = self.ast.extract(23, 16, self.ast.concat(c))
        self.assertEqual(str(n), "(_ bv2 8)")
        n = self.ast.extract(31, 24, self.ast.concat(c))
        self.assertEqual(str(n), "(_ bv1 8)")
        n = self.ast.extract(8, 0, self.ast.concat(c))
        self.assertEqual(str(n), "((_ extract 8 0) (concat (_ bv1 8) (_ bv2 8) (_ bv3 8) SymVar_0))")
        n = self.ast.extract(12, 9, self.ast.concat(c))
        self.assertEqual(str(n), "((_ extract 4 1) (_ bv3 8))")
        n = self.ast.extract(17, 16, self.ast.concat(c))
        self.assertEqual(str(n), "((_ extract 1 0) (_ bv2 8))")
        n = self.ast.extract(31, 30, self.ast.concat(c))
        self.assertEqual(str(n), "((_ extract 7 6) (_ bv1 8))")

    def test_extract_concat_3(self):
        c1 = self.ast.concat([self.ast.bv(1, 8), self.ast.bv(2, 24)])
        c2 = self.ast.concat([c1, self.ast.bv(3, 32)])
        c = [self.ast.bv(4, 8), c2, self.ast.bv(5, 8)]
        n = self.ast.extract(43, 41, self.ast.concat(c))
        self.assertEqual(str(n), "((_ extract 3 1) (_ bv2 24))")

    def test_extract_concat_real(self):
        self.ctx.setMode(MODE.ONLY_ON_SYMBOLIZED, True)
        self.ctx.symbolizeRegister(self.ctx.getRegister(REG.X86.EAX), "eax")
        code = [
            b"\xb0\x00",                  # mov al, 0x00
            b"\x84\xc0",                  # test al, al
            b"\x0f\x84\xe9\xbe\xad\xde",  # jz 0xdeadbeef
        ]
        addr = 0x400000
        for opcode in code:
            inst = Instruction(addr, opcode)
            self.ctx.processing(inst)
            addr += len(opcode)
        self.assertEqual(len(self.ctx.getPathConstraints()), 0)

    def test_extract_extract(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.extract(4, 2, self.ast.extract(18, 5, a))
        self.assertEqual(str(n), "((_ extract 9 7) SymVar_0)")

    def test_extract_ref(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(8))
        c = self.ast.concat([self.ast.bv(0, 24), a])
        r1 = self.ast.reference(self.ctx.newSymbolicExpression(c, "r1"))
        r2 = self.ast.reference(self.ctx.newSymbolicExpression(r1, "r2"))
        n = self.ast.extract(7, 0, r2)
        self.assertEqual(str(n), "SymVar_0")


class TestAstSimplification5(unittest.TestCase):

    """Testing AST simplification"""

    def setUp(self):
        self.ctx = TritonContext()
        self.ctx.setArchitecture(ARCH.X86_64)
        self.ast = self.ctx.getAstContext()
        self.ctx.setMode(MODE.AST_OPTIMIZATIONS, True)

    def test_extract_zx(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        zx = self.ast.zx(32, a)
        n = self.ast.extract(31, 0, zx)
        self.assertEqual(str(n), "SymVar_0")
        n = self.ast.extract(30, 0, zx)
        self.assertEqual(str(n), "((_ extract 30 0) SymVar_0)")

    def test_extract_zx_real(self):
        self.ctx.symbolizeRegister(self.ctx.getRegister(REG.X86_64.EAX), "eax")
        addr = 0x400000
        code = [
            b"\x89\xc3",  # mov ebx, eax
            b"\x89\xd9",  # mov ecx, ebx
        ]
        for opcode in code:
            inst = Instruction(addr, opcode)
            self.ctx.processing(inst)
            addr += len(opcode)
        ecx = self.ctx.getRegister(REG.X86_64.ECX)
        self.assertEqual(str(self.ctx.getRegisterAst(ecx)), "eax")

    def test_extract_sx(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        sx = self.ast.sx(32, a)
        n = self.ast.extract(31, 0, sx)
        self.assertEqual(str(n), "SymVar_0")
        n = self.ast.extract(30, 0, sx)
        self.assertEqual(str(n), "((_ extract 30 0) SymVar_0)")

    def test_concat_extract(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.concat([self.ast.extract(31, 24, a), self.ast.extract(23, 16, a),
                             self.ast.extract(15, 8, a), self.ast.extract(7, 0, a)])
        self.assertEqual(str(n), "SymVar_0")

    def test_concat_extract_2(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        e = self.ast.extract(15, 8, a)
        r = self.ast.reference(self.ctx.newSymbolicExpression(e, "r"))
        n = self.ast.concat([self.ast.extract(31, 24, a), self.ast.extract(23, 16, a),
                             r, self.ast.extract(7, 0, a)])
        self.assertEqual(str(n), "SymVar_0")

    def test_concat_extract_3(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        e = self.ast.extract(15, 8, a)
        r = self.ast.reference(self.ctx.newSymbolicExpression(e, "r"))
        c1 = self.ast.concat([self.ast.extract(31, 24, a), self.ast.extract(23, 16, a)])
        c2 = self.ast.concat([r, self.ast.extract(7, 0, a)])
        n = self.ast.concat([c1, c2])
        self.assertEqual(str(n), "SymVar_0")

    def test_concat_extract_4(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.concat([self.ast.extract(23, 16, a), self.ast.extract(15, 8, a)])
        self.assertEqual(str(n), "((_ extract 23 8) SymVar_0)")

    def test_concat_extract_intersection(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.concat([self.ast.extract(31, 24, a), self.ast.extract(27, 26, a),
                             self.ast.extract(23, 16, a), self.ast.extract(15, 8, a),
                             self.ast.extract(7, 0, a)])
        self.assertEqual(str(n), ("(concat ((_ extract 31 24) SymVar_0) "
                                  "((_ extract 27 26) SymVar_0) "
                                  "((_ extract 23 16) SymVar_0) "
                                  "((_ extract 15 8) SymVar_0) "
                                  "((_ extract 7 0) SymVar_0))"))

    def test_concat_extract_order(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        n = self.ast.concat([self.ast.extract(15, 0, a), self.ast.extract(31, 16, a)])
        self.assertEqual(str(n), "(concat ((_ extract 15 0) SymVar_0) ((_ extract 31 16) SymVar_0))")

    def test_ite(self):
        a = self.ast.variable(self.ctx.newSymbolicVariable(32))
        b = self.ast.variable(self.ctx.newSymbolicVariable(32))
        c = self.ast.bv(0, 1)
        n = self.ast.ite(c, a, b)
        self.assertEqual(str(n), "SymVar_1")
        c = self.ast.bv(1, 1)
        n = self.ast.ite(c, a, b)
        self.assertEqual(str(n), "SymVar_0")

    def test_issue_1002(self):
        # See #1002
        inst = Instruction(b"\x29\xca")
        self.ctx.processing(inst)
        self.assertEqual("\n".join(str(e) for e in inst.getSymbolicExpressions()),
            ("(define-fun ref!0 () (_ BitVec 32) (_ bv0 32)) ; Extended part - SUB operation\n"
             "(define-fun ref!1 () (_ BitVec 64) ((_ zero_extend 32) ref!0)) ; SUB operation\n"
             "(define-fun ref!2 () (_ BitVec 1) (_ bv0 1)) ; Adjust flag\n"
             "(define-fun ref!3 () (_ BitVec 1) ((_ extract 31 31) (_ bv0 32))) ; Carry flag\n"
             "(define-fun ref!4 () (_ BitVec 1) ((_ extract 31 31) (_ bv0 32))) ; Overflow flag\n"
             "(define-fun ref!5 () (_ BitVec 1) (_ bv1 1)) ; Parity flag\n"
             "(define-fun ref!6 () (_ BitVec 1) ((_ extract 31 31) ref!1)) ; Sign flag\n"
             "(define-fun ref!7 () (_ BitVec 1) (_ bv1 1)) ; Zero flag\n"
             "(define-fun ref!8 () (_ BitVec 64) (_ bv2 64)) ; Program Counter"))

    def test_issue_1002_2(self):
        # See #1002
        inst = Instruction(b"\x48\x29\x0a") # sub qword ptr [rdx], rcx
        self.ctx.processing(inst)
        self.assertEqual("\n".join(str(e) for e in inst.getSymbolicExpressions()),
            ("(define-fun ref!0 () (_ BitVec 8) (_ bv0 8)) ; Byte reference - SUB operation\n"
             "(define-fun ref!1 () (_ BitVec 8) (_ bv0 8)) ; Byte reference - SUB operation\n"
             "(define-fun ref!2 () (_ BitVec 8) (_ bv0 8)) ; Byte reference - SUB operation\n"
             "(define-fun ref!3 () (_ BitVec 8) (_ bv0 8)) ; Byte reference - SUB operation\n"
             "(define-fun ref!4 () (_ BitVec 8) (_ bv0 8)) ; Byte reference - SUB operation\n"
             "(define-fun ref!5 () (_ BitVec 8) (_ bv0 8)) ; Byte reference - SUB operation\n"
             "(define-fun ref!6 () (_ BitVec 8) (_ bv0 8)) ; Byte reference - SUB operation\n"
             "(define-fun ref!7 () (_ BitVec 8) (_ bv0 8)) ; Byte reference - SUB operation\n"
             "(define-fun ref!8 () (_ BitVec 64) (concat (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8))) ; Original memory access - SUB operation\n"
             "(define-fun ref!9 () (_ BitVec 1) (_ bv0 1)) ; Adjust flag\n"
             "(define-fun ref!10 () (_ BitVec 1) ((_ extract 63 63) (concat (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8) (_ bv0 8)))) ; Carry flag\n"
             "(define-fun ref!11 () (_ BitVec 1) ((_ extract 63 63) (_ bv0 64))) ; Overflow flag\n"
             "(define-fun ref!12 () (_ BitVec 1) (_ bv1 1)) ; Parity flag\n"
             "(define-fun ref!13 () (_ BitVec 1) ((_ extract 63 63) ref!8)) ; Sign flag\n"
             "(define-fun ref!14 () (_ BitVec 1) (_ bv1 1)) ; Zero flag\n"
             "(define-fun ref!15 () (_ BitVec 64) (_ bv3 64)) ; Program Counter"))


class TestAstSimplificationLLVM(unittest.TestCase):
    def setUp(self):
        self.ctx = TritonContext(ARCH.X86_64)
        self.ast = self.ctx.getAstContext()

    def test_1(self):
        if VERSION.LLVM_INTERFACE is True:
            x = self.ast.variable(self.ctx.newSymbolicVariable(8, 'x'))
            y = self.ast.variable(self.ctx.newSymbolicVariable(8, 'y'))
            n = (x & ~y) | (~x & y)
            o = self.ctx.simplify(n, llvm=True)
            r = str(o) == "(bvxor y x)" or str(o) == "(bvxor x y)"
            self.assertTrue(r)
        return

    def test_rotation_amount_wider_than_64_bits(self):
        if VERSION.LLVM_INTERFACE is True:
            symbolic = self.ctx.newSymbolicVariable(128, 'x')
            value = 2**127 + 0x123456789abcdef0123456789
            operand = self.ast.extract(99, 0, self.ast.variable(symbolic))
            self.ctx.setConcreteVariableValue(symbolic, value)
            masked = value & (2**100 - 1)
            for amount in [2**64 + 5, 2**64, 2**70 + 1]:
                shift = amount % 100
                rotated_left = ((masked << shift) | (masked >> (100 - shift))) & (2**100 - 1)
                rotated_right = ((masked >> shift) | (masked << (100 - shift))) & (2**100 - 1)
                node_left = self.ast.bvrol(operand, self.ast.bv(amount % 2**100, 100))
                node_right = self.ast.bvror(operand, self.ast.bv(amount % 2**100, 100))
                self.assertEqual(self.ctx.simplify(node_left, llvm=True).evaluate(), rotated_left, amount)
                self.assertEqual(self.ctx.simplify(node_right, llvm=True).evaluate(), rotated_right, amount)
        return

    def test_constants_wider_than_64_bits(self):
        if VERSION.LLVM_INTERFACE is True:
            symbolic = self.ctx.newSymbolicVariable(128, 'x')
            full_value = 2**127 + 0x123456789abcdef0123456789
            for width in [65, 100, 127]:
                operand = self.ast.extract(width - 1, 0, self.ast.variable(symbolic))
                self.ctx.setConcreteVariableValue(symbolic, full_value)
                constant = (2**(width - 1) + 0x1234567890abcdef12345) & (2**width - 1)
                node = self.ast.bvadd(operand, self.ast.bv(constant, width))
                expected = ((full_value & (2**width - 1)) + constant) & (2**width - 1)
                self.assertEqual(self.ctx.simplify(node, llvm=True).evaluate(), expected, width)
        return

    def test_shift_amount_at_or_above_width(self):
        if VERSION.LLVM_INTERFACE is True:
            for width in [8, 32, 100]:
                symbolic = self.ctx.newSymbolicVariable(128, 'x%d' % width)
                full_value = 2**127 + 0x123456789abcdef0123456789
                operand = self.ast.extract(width - 1, 0, self.ast.variable(symbolic))
                self.ctx.setConcreteVariableValue(symbolic, full_value)
                value = full_value & (2**width - 1)
                signed = value - 2**width if value >> (width - 1) else value
                for amount in [0, 1, width - 1, width, width + 1, 2**width - 1]:
                    amount_node = self.ast.bv(amount, width)
                    expected_shl = (value << amount) & (2**width - 1) if amount < width else 0
                    expected_lshr = value >> amount if amount < width else 0
                    expected_ashr = (signed >> min(amount, width - 1)) & (2**width - 1)
                    self.assertEqual(self.ctx.simplify(self.ast.bvshl(operand, amount_node), llvm=True).evaluate(), expected_shl, (width, amount))
                    self.assertEqual(self.ctx.simplify(self.ast.bvlshr(operand, amount_node), llvm=True).evaluate(), expected_lshr, (width, amount))
                    self.assertEqual(self.ctx.simplify(self.ast.bvashr(operand, amount_node), llvm=True).evaluate(), expected_ashr, (width, amount))
        return

    def test_symbolized_rotation_lifted_from_llvm(self):
        if VERSION.LLVM_INTERFACE is True:
            self.ctx.setMode(MODE.SYMBOLIZE_INDEX_ROTATION, True)
            value_variable = self.ctx.newSymbolicVariable(128, 'value')
            amount_variable = self.ctx.newSymbolicVariable(128, 'amount')
            full_value = 2**127 + 0x123456789abcdef0123456789
            for width in [8, 32, 100]:
                mask = 2**width - 1
                value_node = self.ast.extract(width - 1, 0, self.ast.variable(value_variable))
                amount_node = self.ast.extract(width - 1, 0, self.ast.variable(amount_variable))
                node_left = self.ast.bvrol(value_node, amount_node)
                node_right = self.ast.bvror(value_node, amount_node)
                value = full_value & mask
                self.ctx.setConcreteVariableValue(value_variable, full_value)
                for amount in [0, 1, width - 1, width, width + 1, 9, 2**(width - 1) + 5, mask]:
                    amount_literal = amount & mask
                    self.ctx.setConcreteVariableValue(amount_variable, amount_literal)
                    shift = amount_literal % width
                    rotated_left = ((value << shift) | (value >> (width - shift))) & mask
                    rotated_right = ((value >> shift) | (value << (width - shift))) & mask
                    simplified_left = self.ctx.simplify(node_left, llvm=True)
                    simplified_right = self.ctx.simplify(node_right, llvm=True)
                    self.assertEqual(simplified_left.evaluate(), rotated_left, (width, amount))
                    self.assertEqual(simplified_right.evaluate(), rotated_right, (width, amount))
        return

    def test_arithmetic_shift_by_symbolic_amount(self):
        if VERSION.LLVM_INTERFACE is True:
            value_variable = self.ctx.newSymbolicVariable(128, 'value')
            amount_variable = self.ctx.newSymbolicVariable(128, 'amount')
            full_value = 2**127 + 0x123456789abcdef0123456789
            for width in [8, 32, 100]:
                mask = 2**width - 1
                value = full_value & mask
                signed = value - 2**width if value >> (width - 1) else value
                value_node = self.ast.extract(width - 1, 0, self.ast.variable(value_variable))
                amount_node = self.ast.extract(width - 1, 0, self.ast.variable(amount_variable))
                simplified = self.ctx.simplify(self.ast.bvashr(value_node, amount_node), llvm=True)
                self.ctx.setConcreteVariableValue(value_variable, full_value)
                for amount in [0, 1, width - 1, width, width + 1, 2**(width - 1) + 5, mask]:
                    self.ctx.setConcreteVariableValue(amount_variable, amount)
                    expected = (signed >> min(amount, width - 1)) & mask
                    self.assertEqual(simplified.evaluate(), expected, (width, amount))
        return

    def test_signed_minimum_and_maximum_lifted_from_llvm(self):
        if VERSION.LLVM_INTERFACE is True:
            first = self.ctx.newSymbolicVariable(32, 'first')
            second = self.ctx.newSymbolicVariable(32, 'second')
            first_node = self.ast.variable(first)
            second_node = self.ast.variable(second)
            minimum = self.ast.ite(self.ast.bvslt(first_node, second_node), first_node, second_node)
            maximum = self.ast.ite(self.ast.bvsgt(first_node, second_node), first_node, second_node)
            simplified_minimum = self.ctx.simplify(minimum, llvm=True)
            simplified_maximum = self.ctx.simplify(maximum, llvm=True)
            for first_value, second_value in [(1, 2), (2, 1), (0xffffffff, 1), (1, 0xffffffff), (0x80000000, 0x7fffffff), (0xffffffff, 0xfffffffe)]:
                self.ctx.setConcreteVariableValue(first, first_value)
                self.ctx.setConcreteVariableValue(second, second_value)
                self.assertEqual(simplified_minimum.evaluate(), minimum.evaluate(), (first_value, second_value))
                self.assertEqual(simplified_maximum.evaluate(), maximum.evaluate(), (first_value, second_value))
        return

    def test_unsupported_llvm_intrinsic_raises(self):
        if VERSION.LLVM_INTERFACE is True:
            variable = self.ctx.newSymbolicVariable(8, 'x')
            node = self.ast.bvrol(self.ast.extract(1, 0, self.ast.variable(variable)), self.ast.bv(1, 2))
            with self.assertRaises(TypeError):
                self.ctx.simplify(node, llvm=True)
        return

    def test_simplify_guarded_shifts_matches_evaluation(self):
        if VERSION.LLVM_INTERFACE is True:
            wide = self.ctx.newSymbolicVariable(128, 'wide')
            other = self.ctx.newSymbolicVariable(128, 'other')
            wide_node = self.ast.variable(wide)
            other_node = self.ast.variable(other)
            value = self.ast.extract(31, 0, wide_node)
            amount = self.ast.extract(31, 0, other_node)
            nodes = [
                self.ast.bvashr(value, self.ast.bvnot(amount)),
                self.ast.bvashr(value, amount),
                self.ast.bvshl(value, amount),
                self.ast.bvlshr(value, amount),
                self.ast.ite(self.ast.equal(self.ast.bvshl(value, amount), self.ast.bv(0, 32)), self.ast.bv(1, 8), self.ast.bv(2, 8)),
                self.ast.bvshl(self.ast.extract(5, 5, wide_node), self.ast.extract(3, 3, other_node)),
            ]
            seven_bit_amount = self.ast.bvurem(self.ast.bvand(self.ast.extract(7, 1, other_node), self.ast.bv(7, 7)), self.ast.bv(7, 7))
            seven_bit_rotation = self.ast.bvor(
                self.ast.bvlshr(self.ast.bv(127, 7), seven_bit_amount),
                self.ast.bvshl(self.ast.bv(127, 7), self.ast.bvsub(self.ast.bv(7, 7), seven_bit_amount)))
            nodes.append(self.ast.bvxor(seven_bit_rotation, self.ast.bvnot(self.ast.extract(11, 5, wide_node))))
            simplified = [self.ctx.simplify(node, llvm=True) for node in nodes]
            for wide_value in [0, 2**127 + 0x123456789abcdef0123456789, 2**128 - 1]:
                for other_value in [0, 1, 31, 32, 33, 2**31 + 5, 2**128 - 1]:
                    self.ctx.setConcreteVariableValue(wide, wide_value)
                    self.ctx.setConcreteVariableValue(other, other_value)
                    for index, node in enumerate(nodes):
                        self.assertEqual(simplified[index].evaluate(), node.evaluate(), (index, wide_value, other_value))
        return

    def test_funnel_shift_with_distinct_operands(self):
        if VERSION.LLVM_INTERFACE is True:
            high = self.ctx.newSymbolicVariable(32, 'high')
            low = self.ctx.newSymbolicVariable(32, 'low')
            node = self.ast.bvor(
                self.ast.bvshl(self.ast.variable(high), self.ast.bv(5, 32)),
                self.ast.bvlshr(self.ast.variable(low), self.ast.bv(27, 32)))
            simplified = self.ctx.simplify(node, llvm=True)
            for high_value, low_value in [(0x12345678, 0x9abcdef0), (0xffffffff, 0), (0, 0xffffffff)]:
                self.ctx.setConcreteVariableValue(high, high_value)
                self.ctx.setConcreteVariableValue(low, low_value)
                expected = ((high_value << 5) | (low_value >> 27)) & 0xffffffff
                self.assertEqual(simplified.evaluate(), expected, (high_value, low_value))
        return

    def test_masked_rotation_by_symbolic_amount(self):
        if VERSION.LLVM_INTERFACE is True:
            value_variable = self.ctx.newSymbolicVariable(128, 'value')
            amount_variable = self.ctx.newSymbolicVariable(128, 'amount')
            full_value = 2**127 + 0x123456789abcdef0123456789
            for width in [8, 32, 64]:
                mask = 2**width - 1
                value = full_value & mask
                value_node = self.ast.extract(width - 1, 0, self.ast.variable(value_variable))
                amount_node = self.ast.extract(width - 1, 0, self.ast.variable(amount_variable))
                masked = self.ast.bvand(amount_node, self.ast.bv(width - 1, width))
                negated = self.ast.bvand(self.ast.bvneg(amount_node), self.ast.bv(width - 1, width))
                rotate_left = self.ast.bvor(self.ast.bvshl(value_node, masked), self.ast.bvlshr(value_node, negated))
                rotate_right = self.ast.bvor(self.ast.bvlshr(value_node, masked), self.ast.bvshl(value_node, negated))
                simplified_left = self.ctx.simplify(rotate_left, llvm=True)
                simplified_right = self.ctx.simplify(rotate_right, llvm=True)
                self.ctx.setConcreteVariableValue(value_variable, full_value)
                for amount in [0, 1, width - 1, width, width + 1, 9, 2**(width - 1) + 5, mask]:
                    self.ctx.setConcreteVariableValue(amount_variable, amount & mask)
                    shift = (amount & mask) % width
                    rotated_left = ((value << shift) | (value >> (width - shift))) & mask
                    rotated_right = ((value >> shift) | (value << (width - shift))) & mask
                    self.assertEqual(simplified_left.evaluate(), rotated_left, (width, amount))
                    self.assertEqual(simplified_right.evaluate(), rotated_right, (width, amount))
        return

    def test_rotation_lifted_from_llvm_funnel_shift(self):
        if VERSION.LLVM_INTERFACE is True:
            symbolic = self.ctx.newSymbolicVariable(128, 'x')
            full_value = 2**127 + 0x123456789abcdef0123456789
            for width in [8, 32, 64]:
                mask = 2**width - 1
                operand = self.ast.extract(width - 1, 0, self.ast.variable(symbolic))
                self.ctx.setConcreteVariableValue(symbolic, full_value)
                value = full_value & mask
                for amount in [1, 3, width - 1]:
                    rotated_left = ((value << amount) | (value >> (width - amount))) & mask
                    rotated_right = ((value >> amount) | (value << (width - amount))) & mask
                    simplified_left = self.ctx.simplify(self.ast.bvrol(operand, self.ast.bv(amount, width)), llvm=True)
                    simplified_right = self.ctx.simplify(self.ast.bvror(operand, self.ast.bv(amount, width)), llvm=True)
                    self.assertEqual(simplified_left.evaluate(), rotated_left, (width, amount))
                    self.assertEqual(simplified_right.evaluate(), rotated_right, (width, amount))
        return

    def test_mixed_logical_and_bitvector_operands_lifted_from_llvm(self):
        if VERSION.LLVM_INTERFACE is True:
            x_variable = self.ctx.newSymbolicVariable(32, 'x')
            y_variable = self.ctx.newSymbolicVariable(32, 'y')
            x_node = self.ast.variable(x_variable)
            y_node = self.ast.variable(y_variable)
            condition = self.ast.lor([self.ast.equal(y_node, self.ast.bv(0, 32)), self.ast.land([self.ast.equal(x_node, self.ast.bv(2**31, 32)), self.ast.equal(y_node, self.ast.bv(2**32 - 1, 32))])])
            node = self.ast.ite(condition, self.ast.bv(1, 32), y_node)
            simplified = self.ctx.simplify(node, llvm=True)
            if 'Z3' in dir(SOLVER):
                self.ctx.setSolver(SOLVER.Z3)
            for x_value, y_value in [(0, 0), (2**31, 2**32 - 1), (2**31, 3), (5, 2**32 - 1), (5, 7)]:
                self.ctx.setConcreteVariableValue(x_variable, x_value)
                self.ctx.setConcreteVariableValue(y_variable, y_value)
                self.assertEqual(simplified.evaluate(), node.evaluate(), (x_value, y_value))
                if 'Z3' in dir(SOLVER):
                    self.assertEqual(self.ctx.evaluateAstViaSolver(simplified), node.evaluate(), (x_value, y_value))
        return

    def test_mixed_logical_and_bitvector_operations_accepted_by_solvers(self):
        if VERSION.LLVM_INTERFACE is True and 'Z3' in dir(SOLVER):
            self.ctx.setSolver(SOLVER.Z3)
            x_variable = self.ctx.newSymbolicVariable(8, 'x')
            y_variable = self.ctx.newSymbolicVariable(8, 'y')
            x_node = self.ast.variable(x_variable)
            y_node = self.ast.variable(y_variable)
            compared = self.ast.ite(self.ast.equal(x_node, self.ast.bv(5, 8)), self.ast.bv(1, 1), self.ast.bv(0, 1))
            low_bit = self.ast.extract(0, 0, y_node)
            nodes = [
                self.ast.zx(7, self.ast.bvand(compared, low_bit)),
                self.ast.zx(7, self.ast.bvor(compared, low_bit)),
                self.ast.zx(7, self.ast.bvxor(compared, low_bit)),
                self.ast.zx(7, self.ast.bvadd(compared, low_bit)),
                self.ast.ite(self.ast.equal(compared, low_bit), self.ast.bv(1, 8), self.ast.bv(2, 8)),
            ]
            simplified = [self.ctx.simplify(node, llvm=True) for node in nodes]
            for x_value, y_value in [(5, 1), (5, 0), (4, 1), (4, 0)]:
                self.ctx.setConcreteVariableValue(x_variable, x_value)
                self.ctx.setConcreteVariableValue(y_variable, y_value)
                for index, node in enumerate(nodes):
                    self.assertEqual(self.ctx.evaluateAstViaSolver(simplified[index]), node.evaluate(), (index, x_value, y_value))
        return

    def test_division_and_remainder_by_zero_and_overflow(self):
        if VERSION.LLVM_INTERFACE is True:
            dividend_variable = self.ctx.newSymbolicVariable(128, 'dividend')
            divisor_variable = self.ctx.newSymbolicVariable(128, 'divisor')
            for width in [8, 32, 100]:
                mask = 2**width - 1
                minimum = 2**(width - 1)
                dividend_node = self.ast.extract(width - 1, 0, self.ast.variable(dividend_variable))
                divisor_node = self.ast.extract(width - 1, 0, self.ast.variable(divisor_variable))
                operations = [
                    (self.ast.bvudiv, lambda value, divisor, signed_value, signed_divisor: value // divisor if divisor else mask),
                    (self.ast.bvurem, lambda value, divisor, signed_value, signed_divisor: value % divisor if divisor else value),
                    (self.ast.bvsdiv, lambda value, divisor, signed_value, signed_divisor: ((1 if signed_value < 0 else mask) if divisor == 0 else (abs(signed_value) // abs(signed_divisor) * (1 if (signed_value < 0) == (signed_divisor < 0) else -1))) & mask),
                    (self.ast.bvsrem, lambda value, divisor, signed_value, signed_divisor: value if divisor == 0 else (signed_value - signed_divisor * (abs(signed_value) // abs(signed_divisor) * (1 if (signed_value < 0) == (signed_divisor < 0) else -1))) & mask),
                ]
                simplified = []
                for operation, model in operations:
                    simplified.append(self.ctx.simplify(operation(dividend_node, divisor_node), llvm=True))
                    guarded = self.ast.ite(self.ast.bvult(dividend_node, self.ast.bv(5, width)), operation(dividend_node, self.ast.bv(0, width)), divisor_node)
                    simplified.append(self.ctx.simplify(guarded, llvm=True))
                for dividend in [0, 1, 5, 7, minimum, minimum - 1, mask, mask - 1]:
                    for divisor in [0, 1, 3, minimum, mask, mask - 1]:
                        self.ctx.setConcreteVariableValue(dividend_variable, dividend)
                        self.ctx.setConcreteVariableValue(divisor_variable, divisor)
                        if 'Z3' in dir(SOLVER):
                            self.ctx.setSolver(SOLVER.Z3)
                            for node in simplified:
                                self.assertEqual(self.ctx.evaluateAstViaSolver(node), node.evaluate(), (width, dividend, divisor))
                        signed_dividend = dividend - 2**width if dividend >= minimum else dividend
                        signed_divisor = divisor - 2**width if divisor >= minimum else divisor
                        for index, (operation, model) in enumerate(operations):
                            expected = model(dividend, divisor, signed_dividend, signed_divisor)
                            self.assertEqual(simplified[2 * index].evaluate(), expected, (operation.__name__, width, dividend, divisor))
                            guarded_expected = model(dividend, 0, signed_dividend, 0) if dividend < 5 else divisor
                            self.assertEqual(simplified[2 * index + 1].evaluate(), guarded_expected, ('guarded', operation.__name__, width, dividend, divisor))
        return

    def test_signed_division_by_minus_one_keeps_minimum(self):
        if VERSION.LLVM_INTERFACE is True:
            variable = self.ctx.newSymbolicVariable(128, 'x')
            for width in [8, 16, 32]:
                minimum = 2**(width - 1)
                operand = self.ast.extract(width - 1, 0, self.ast.variable(variable))
                quotient = self.ast.bvsdiv(operand, self.ast.bv(2**width - 1, width))
                is_minimum = self.ast.ite(self.ast.equal(quotient, self.ast.bv(minimum, width)), self.ast.bv(1, 8), self.ast.bv(0, 8))
                is_negative = self.ast.ite(self.ast.bvslt(quotient, self.ast.bv(0, width)), self.ast.bv(1, 8), self.ast.bv(0, 8))
                simplified_minimum = self.ctx.simplify(is_minimum, llvm=True)
                simplified_negative = self.ctx.simplify(is_negative, llvm=True)
                for value in [minimum, minimum + 1, 0, 1, 2**width - 1]:
                    self.ctx.setConcreteVariableValue(variable, value)
                    self.assertEqual(simplified_minimum.evaluate(), is_minimum.evaluate(), (width, value))
                    self.assertEqual(simplified_negative.evaluate(), is_negative.evaluate(), (width, value))
        return

    def test_signed_modulo_by_zero_and_sign_of_divisor(self):
        if VERSION.LLVM_INTERFACE is True:
            dividend_variable = self.ctx.newSymbolicVariable(128, 'dividend')
            divisor_variable = self.ctx.newSymbolicVariable(128, 'divisor')
            for width in [8, 32, 100]:
                mask = 2**width - 1
                minimum = 2**(width - 1)
                dividend_node = self.ast.extract(width - 1, 0, self.ast.variable(dividend_variable))
                divisor_node = self.ast.extract(width - 1, 0, self.ast.variable(divisor_variable))
                simplified = self.ctx.simplify(self.ast.bvsmod(dividend_node, divisor_node), llvm=True)
                guarded = self.ast.ite(self.ast.bvult(dividend_node, self.ast.bv(5, width)), self.ast.bvsmod(dividend_node, self.ast.bv(0, width)), divisor_node)
                simplified_guarded = self.ctx.simplify(guarded, llvm=True)
                for dividend in [0, 1, 5, 7, 99, minimum, minimum - 1, mask, mask - 1]:
                    for divisor in [0, 1, 3, 100 & mask, minimum, minimum - 1, mask, mask - 1]:
                        self.ctx.setConcreteVariableValue(dividend_variable, dividend)
                        self.ctx.setConcreteVariableValue(divisor_variable, divisor)
                        signed_dividend = dividend - 2**width if dividend >= minimum else dividend
                        signed_divisor = divisor - 2**width if divisor >= minimum else divisor
                        expected = dividend if divisor == 0 else (signed_dividend % signed_divisor) & mask
                        self.assertEqual(simplified.evaluate(), expected, (width, dividend, divisor))
                        guarded_expected = dividend if dividend < 5 else divisor
                        self.assertEqual(simplified_guarded.evaluate(), guarded_expected, ('guarded', width, dividend, divisor))
        return

    def test_rotation_amount_multiple_of_width(self):
        if VERSION.LLVM_INTERFACE is True:
            symbolic = self.ctx.newSymbolicVariable(128, 'x')
            value = 2**127 + 0x123456789abcdef0123456789
            operand = self.ast.extract(99, 0, self.ast.variable(symbolic))
            self.ctx.setConcreteVariableValue(symbolic, value)
            masked = value & (2**100 - 1)
            for amount in [0, 100, 200, 2**64 + 36]:
                shift = amount % 100
                rotated_left = ((masked << shift) | (masked >> (100 - shift))) & (2**100 - 1)
                rotated_right = ((masked >> shift) | (masked << (100 - shift))) & (2**100 - 1)
                node_left = self.ast.bvrol(operand, self.ast.bv(amount, 100))
                node_right = self.ast.bvror(operand, self.ast.bv(amount, 100))
                self.assertEqual(self.ctx.simplify(node_left, llvm=True).evaluate(), rotated_left, amount)
                self.assertEqual(self.ctx.simplify(node_right, llvm=True).evaluate(), rotated_right, amount)
