//! \file
/*
**  Copyright (C) - Triton
**
**  This program is under the terms of the Apache License 2.0.
*/

#include <algorithm>
#include <map>
#include <vector>

#include <triton/astEnums.hpp>
#include <triton/exceptions.hpp>
#include <triton/symbolicExpression.hpp>
#include <triton/symbolicVariable.hpp>
#include <triton/tritonToLLVM.hpp>
#include <triton/tritonTypes.hpp>

#include <llvm/IR/PassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Passes/PassBuilder.h>


namespace {

  llvm::Value* nonZeroDivisor(llvm::IRBuilder<>& builder, llvm::Value* dividend, llvm::Value* divisor, bool isSigned) {
    auto* type   = divisor->getType();
    auto* unsafe = builder.CreateICmpEQ(divisor, llvm::ConstantInt::get(type, 0));
    if (isSigned) {
      auto* isMinimum = builder.CreateICmpEQ(dividend, llvm::ConstantInt::get(type, llvm::APInt::getSignedMinValue(type->getIntegerBitWidth())));
      auto* isMinusOne = builder.CreateICmpEQ(divisor, llvm::Constant::getAllOnesValue(type));
      unsafe = builder.CreateOr(unsafe, builder.CreateAnd(isMinimum, isMinusOne));
    }
    return builder.CreateSelect(unsafe, llvm::ConstantInt::get(type, 1), divisor);
  }

}


namespace triton {
  namespace ast {

    TritonToLLVM::TritonToLLVM(llvm::LLVMContext& llvmContext)
      : llvmContext(llvmContext), llvmIR(this->llvmContext) {
      this->llvmModule = std::make_shared<llvm::Module>("tritonModule", this->llvmContext);
      if (llvmModule == nullptr) {
        triton::exceptions::LiftingEngine("TritonToLLVM::TritonToLLVM: Failed to allocate the LLVM Module");
      }
    }


    void TritonToLLVM::createFunction(const triton::ast::SharedAbstractNode& node, const char* fname) {
      // Collect used symbolic variables.
      auto vars = triton::ast::search(node, triton::ast::VARIABLE_NODE);

      //! Sort symbolic variables
      std::sort(vars.begin(), vars.end(), [](const triton::ast::SharedAbstractNode& a, const triton::ast::SharedAbstractNode& b) {
        auto varA = reinterpret_cast<triton::ast::VariableNode*>(a.get())->getSymbolicVariable();
        auto varB = reinterpret_cast<triton::ast::VariableNode*>(b.get())->getSymbolicVariable();
        return *varA < *varB;
      });

      // Each symbolic variable is a function argument
      std::vector<llvm::Type*> argsType;
      argsType.resize(vars.size());
      for (triton::usize index = 0 ; index < vars.size() ; index++) {
        switch (vars[index]->getBitvectorSize()) {
          case 8:
            argsType[index] = llvm::Type::getInt8Ty(this->llvmContext);
            break;
          case 16:
            argsType[index] = llvm::Type::getInt16Ty(this->llvmContext);
            break;
          case 32:
            argsType[index] = llvm::Type::getInt32Ty(this->llvmContext);
            break;
          case 64:
            argsType[index] = llvm::Type::getInt64Ty(this->llvmContext);
            break;
          case 128:
            argsType[index] = llvm::Type::getInt128Ty(this->llvmContext);
            break;
          default:
            throw triton::exceptions::AstLifting("TritonToLLVM::do_convert(): Symbolic variables must be aligned on 8, 16, 32, 64 or 128 bit.");
        }
      }

      /* Declare LLVM function */
      auto  retSize  = node->getBitvectorSize();
      auto* retType  = llvm::IntegerType::get(this->llvmContext, retSize);
      auto* funcType = llvm::FunctionType::get(retType, argsType, false /* isVarArg */);
      auto* llvmFunc = llvm::Function::Create(funcType, llvm::Function::ExternalLinkage, fname, this->llvmModule.get());

      /* Rename parameters */
      llvm::Function::arg_iterator params = llvmFunc->arg_begin();
      for (const auto& node : vars) {
        auto var = reinterpret_cast<triton::ast::VariableNode*>(node.get())->getSymbolicVariable();
        auto* param = params++;
        param->setName(var->getName());
        this->llvmVars[node] = param;
      }

      // A Triton expression is represented as one basic block
      auto* llvmBasicBlock = llvm::BasicBlock::Create(this->llvmContext, "entry", llvmFunc);
      this->llvmIR.SetInsertPoint(llvmBasicBlock);
    }


    std::shared_ptr<llvm::Module> TritonToLLVM::convert(const triton::ast::SharedAbstractNode& node, const char* fname, bool optimize) {
      std::unordered_map<triton::ast::SharedAbstractNode, llvm::Value*> results;

      /* Create the LLVM function */
      this->createFunction(node, fname);

      /* Lift Triton AST to LLVM IR */
      auto nodes = triton::ast::childrenExtraction(node, true /* unroll*/, true /* revert */);
      for (const auto& node : nodes) {
        if (node->getBitvectorSize()) {
          results.insert(std::make_pair(node, this->do_convert(node, &results)));
        }
      }

      /* Create the return instruction */
      this->llvmIR.CreateRet(results.at(node));

      /* Apply LLVM optimizations (-03 -Oz) if enabled */
      if (optimize) {
        llvm::LoopAnalysisManager lam;
        llvm::FunctionAnalysisManager fam;
        llvm::CGSCCAnalysisManager cgam;
        llvm::ModuleAnalysisManager mam;

        llvm::PassBuilder pb;

        pb.registerModuleAnalyses(mam);
        pb.registerCGSCCAnalyses(cgam);
        pb.registerFunctionAnalyses(fam);
        pb.registerLoopAnalyses(lam);
        pb.crossRegisterProxies(lam, fam, cgam, mam);

        llvm::ModulePassManager pm = pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
        pm.run(*this->llvmModule, mam);
      }

      return this->llvmModule;
    }


    llvm::Value* TritonToLLVM::do_convert(const triton::ast::SharedAbstractNode& node, std::unordered_map<triton::ast::SharedAbstractNode, llvm::Value*>* results) {
      if (node == nullptr)
        throw triton::exceptions::AstLifting("TritonToLLVM::do_convert(): node cannot be null.");

      /* Prepare llvm's children */
      std::vector<llvm::Value*> children;
      for (auto&& n : node->getChildren()) {
        /* Ignore children like INTEGER_NODE */
        if (n->getBitvectorSize() == 0) {
          children.emplace_back(nullptr);
        }
        else {
          children.emplace_back(results->at(n));
        }
      }

      switch (node->getType()) {

        case triton::ast::BSWAP_NODE: {
          llvm::Function* bswap = nullptr;
#if LLVM_VERSION_MAJOR >= 20
          switch (node->getBitvectorSize()) {
            case triton::bitsize::byte:   bswap = llvm::Intrinsic::getOrInsertDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt8Ty(this->llvmContext));   break;
            case triton::bitsize::word:   bswap = llvm::Intrinsic::getOrInsertDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt16Ty(this->llvmContext));  break;
            case triton::bitsize::dword:  bswap = llvm::Intrinsic::getOrInsertDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt32Ty(this->llvmContext));  break;
            case triton::bitsize::qword:  bswap = llvm::Intrinsic::getOrInsertDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt64Ty(this->llvmContext));  break;
            case triton::bitsize::dqword: bswap = llvm::Intrinsic::getOrInsertDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt128Ty(this->llvmContext)); break;
            default:
              throw triton::exceptions::AstLifting("TritonToLLVM::do_convert(): Invalid bswap size.");
          }
#else
          switch (node->getBitvectorSize()) {
            case triton::bitsize::byte:   bswap = llvm::Intrinsic::getDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt8Ty(this->llvmContext));   break;
            case triton::bitsize::word:   bswap = llvm::Intrinsic::getDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt16Ty(this->llvmContext));  break;
            case triton::bitsize::dword:  bswap = llvm::Intrinsic::getDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt32Ty(this->llvmContext));  break;
            case triton::bitsize::qword:  bswap = llvm::Intrinsic::getDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt64Ty(this->llvmContext));  break;
            case triton::bitsize::dqword: bswap = llvm::Intrinsic::getDeclaration(this->llvmModule.get(), llvm::Intrinsic::bswap, llvm::Type::getInt128Ty(this->llvmContext)); break;
            default:
              throw triton::exceptions::AstLifting("TritonToLLVM::do_convert(): Invalid bswap size.");
          }
#endif
          return this->llvmIR.CreateCall(bswap, children[0]);
        }

        case triton::ast::BVADD_NODE:
          return this->llvmIR.CreateAdd(children[0], children[1]);

        case triton::ast::BVAND_NODE:
          return this->llvmIR.CreateAnd(children[0], children[1]);

        // SMT-LIB defines shifts by an amount >= size (0, or the sign for ashr), LLVM makes them poison: guard each one
        case triton::ast::BVASHR_NODE: {
          auto* type     = children[0]->getType();
          auto* overflow = this->llvmIR.CreateICmpUGE(children[1], llvm::ConstantInt::get(type, node->getBitvectorSize()));
          auto* sign     = this->llvmIR.CreateAShr(children[0], llvm::ConstantInt::get(type, node->getBitvectorSize() - 1));
          return this->llvmIR.CreateSelect(overflow, sign, this->llvmIR.CreateAShr(children[0], children[1]));
        }

        case triton::ast::BVLSHR_NODE: {
          auto* type     = children[0]->getType();
          auto* overflow = this->llvmIR.CreateICmpUGE(children[1], llvm::ConstantInt::get(type, node->getBitvectorSize()));
          return this->llvmIR.CreateSelect(overflow, llvm::ConstantInt::get(type, 0), this->llvmIR.CreateLShr(children[0], children[1]));
        }

        case triton::ast::BVMUL_NODE:
          return this->llvmIR.CreateMul(children[0], children[1]);

        case triton::ast::BVNAND_NODE:
          return this->llvmIR.CreateNot(this->llvmIR.CreateAnd(children[0], children[1]));

        case triton::ast::BVNEG_NODE:
          return this->llvmIR.CreateNeg(children[0]);

        case triton::ast::BVNOR_NODE:
          return this->llvmIR.CreateNot(this->llvmIR.CreateOr(children[0], children[1]));

        case triton::ast::BVNOT_NODE:
          return this->llvmIR.CreateNot(children[0]);

        case triton::ast::BVOR_NODE:
          return this->llvmIR.CreateOr(children[0], children[1]);

        // bvrol(expr, rot) = ((expr << (rot % size)) | (expr >> (size - (rot % size))))
        case triton::ast::BVROL_NODE: {
          auto size = node->getBitvectorSize();
          auto rot  = static_cast<triton::uint64>(triton::ast::getInteger<triton::uint512>(node->getChildren()[1]) % size);
          if (rot == 0)
            return children[0];
          return this->llvmIR.CreateOr(this->llvmIR.CreateShl(children[0], rot), this->llvmIR.CreateLShr(children[0], (size - rot)));
        }

        // bvror(expr, rot) = ((expr >> (rot % size)) | (expr << (size - (rot % size))))
        case triton::ast::BVROR_NODE: {
          auto size = node->getBitvectorSize();
          auto rot  = static_cast<triton::uint64>(triton::ast::getInteger<triton::uint512>(node->getChildren()[1]) % size);
          if (rot == 0)
            return children[0];
          return this->llvmIR.CreateOr(this->llvmIR.CreateLShr(children[0], rot), this->llvmIR.CreateShl(children[0], (size - rot)));
        }

        // SMT-LIB defines the division and remainder by zero and the signed overflow, LLVM makes them undefined behavior
        case triton::ast::BVSDIV_NODE: {
          auto* type     = children[0]->getType();
          auto* byZero   = this->llvmIR.CreateICmpEQ(children[1], llvm::ConstantInt::get(type, 0));
          auto* negative = this->llvmIR.CreateICmpSLT(children[0], llvm::ConstantInt::get(type, 0));
          auto* quotient = this->llvmIR.CreateSDiv(children[0], nonZeroDivisor(this->llvmIR, children[0], children[1], true));
          auto* zeroCase = this->llvmIR.CreateSelect(negative, llvm::ConstantInt::get(type, 1), llvm::Constant::getAllOnesValue(type));
          return this->llvmIR.CreateSelect(byZero, zeroCase, quotient);
        }

        case triton::ast::BVSGE_NODE:
          return this->llvmIR.CreateICmpSGE(children[0], children[1]);

        case triton::ast::BVSGT_NODE:
          return this->llvmIR.CreateICmpSGT(children[0], children[1]);

        case triton::ast::BVSHL_NODE: {
          auto* type     = children[0]->getType();
          auto* overflow = this->llvmIR.CreateICmpUGE(children[1], llvm::ConstantInt::get(type, node->getBitvectorSize()));
          return this->llvmIR.CreateSelect(overflow, llvm::ConstantInt::get(type, 0), this->llvmIR.CreateShl(children[0], children[1]));
        }

        case triton::ast::BVSLE_NODE:
          return this->llvmIR.CreateICmpSLE(children[0], children[1]);

        case triton::ast::BVSLT_NODE:
          return this->llvmIR.CreateICmpSLT(children[0], children[1]);

        // The remainder takes the sign of the divisor: add the divisor to a non-zero remainder of the opposite sign
        case triton::ast::BVSMOD_NODE: {
          auto* type      = children[1]->getType();
          auto* zero      = llvm::ConstantInt::get(type, 0);
          auto* byZero    = this->llvmIR.CreateICmpEQ(children[1], zero);
          auto* remainder = this->llvmIR.CreateSRem(children[0], nonZeroDivisor(this->llvmIR, children[0], children[1], true));
          auto* mismatch  = this->llvmIR.CreateAnd(this->llvmIR.CreateICmpNE(remainder, zero), this->llvmIR.CreateICmpNE(this->llvmIR.CreateICmpSLT(remainder, zero), this->llvmIR.CreateICmpSLT(children[1], zero)));
          auto* modulo    = this->llvmIR.CreateSelect(mismatch, this->llvmIR.CreateAdd(remainder, children[1]), remainder);
          return this->llvmIR.CreateSelect(byZero, children[0], modulo);
        }

        case triton::ast::BVSREM_NODE: {
          auto* byZero   = this->llvmIR.CreateICmpEQ(children[1], llvm::ConstantInt::get(children[1]->getType(), 0));
          auto* remainder = this->llvmIR.CreateSRem(children[0], nonZeroDivisor(this->llvmIR, children[0], children[1], true));
          return this->llvmIR.CreateSelect(byZero, children[0], remainder);
        }

        case triton::ast::BVSUB_NODE:
          return this->llvmIR.CreateSub(children[0], children[1]);

        case triton::ast::BVUDIV_NODE: {
          auto* type     = children[0]->getType();
          auto* byZero   = this->llvmIR.CreateICmpEQ(children[1], llvm::ConstantInt::get(type, 0));
          auto* quotient = this->llvmIR.CreateUDiv(children[0], nonZeroDivisor(this->llvmIR, children[0], children[1], false));
          return this->llvmIR.CreateSelect(byZero, llvm::Constant::getAllOnesValue(type), quotient);
        }

        case triton::ast::BVUGE_NODE:
          return this->llvmIR.CreateICmpUGE(children[0], children[1]);

        case triton::ast::BVUGT_NODE:
          return this->llvmIR.CreateICmpUGT(children[0], children[1]);

        case triton::ast::BVULE_NODE:
          return this->llvmIR.CreateICmpULE(children[0], children[1]);

        case triton::ast::BVULT_NODE:
          return this->llvmIR.CreateICmpULT(children[0], children[1]);

        case triton::ast::BVUREM_NODE: {
          auto* byZero    = this->llvmIR.CreateICmpEQ(children[1], llvm::ConstantInt::get(children[1]->getType(), 0));
          auto* remainder = this->llvmIR.CreateURem(children[0], nonZeroDivisor(this->llvmIR, children[0], children[1], false));
          return this->llvmIR.CreateSelect(byZero, children[0], remainder);
        }

        case triton::ast::BVXNOR_NODE:
          return this->llvmIR.CreateNot(this->llvmIR.CreateXor(children[0], children[1]));

        case triton::ast::BVXOR_NODE:
          return this->llvmIR.CreateXor(children[0], children[1]);

        case triton::ast::BV_NODE: {
          auto value = node->evaluate();
          auto bitSize = node->getBitvectorSize();
          if (bitSize <= triton::bitsize::dqqword) {
            std::array<uint64_t, 8> arr64{};
            for (uint64_t i = 0; i < (bitSize + 63) / 64; i++) {
              arr64[i] = static_cast<uint64_t>(value >> (i * 64));
            }
            return llvm::ConstantInt::get(this->llvmContext, llvm::APInt(bitSize, arr64));
          }
          else {
            throw triton::exceptions::AstLifting("TritonToLLVM::do_convert(): Invalid bv size.");
          }
        }

        case triton::ast::CONCAT_NODE: {
          auto dstSize   = node->getBitvectorSize();
          auto finalNode = this->llvmIR.CreateZExt(children[0], llvm::IntegerType::get(this->llvmContext, dstSize));

          for (triton::usize index = 1; index < children.size(); index++) {
            finalNode = this->llvmIR.CreateShl(finalNode, node->getChildren()[index]->getBitvectorSize());
            auto* n = this->llvmIR.CreateZExt(children[index], llvm::IntegerType::get(this->llvmContext, dstSize));
            finalNode = this->llvmIR.CreateOr(finalNode, n);
          }

          return finalNode;
        }

        case triton::ast::DISTINCT_NODE:
          return this->llvmIR.CreateICmpNE(children[0], children[1]);

        case triton::ast::EQUAL_NODE:
          return this->llvmIR.CreateICmpEQ(children[0], children[1]);

        case triton::ast::EXTRACT_NODE: {
          auto  low     = triton::ast::getInteger<triton::uint64>(node->getChildren()[1]);
          auto  dstSize = node->getChildren()[2]->getBitvectorSize();
          auto* value   = children[2];

          if (low == 0) {
            return this->llvmIR.CreateTrunc(value, llvm::IntegerType::get(this->llvmContext, node->getBitvectorSize()));
          }

          return this->llvmIR.CreateTrunc(this->llvmIR.CreateLShr(value, low), llvm::IntegerType::get(this->llvmContext, node->getBitvectorSize()));
        }

        case triton::ast::ITE_NODE:
          return this->llvmIR.CreateSelect(children[0], children[1], children[2]);

        case triton::ast::LAND_NODE: {
          auto* truenode = llvm::ConstantInt::get(this->llvmContext, llvm::APInt(1, 1));
          return this->llvmIR.CreateICmpEQ(this->llvmIR.CreateAnd(children), truenode);
        }

        case triton::ast::LNOT_NODE: {
          auto* truenode = llvm::ConstantInt::get(this->llvmContext, llvm::APInt(1, 1));
          return this->llvmIR.CreateICmpEQ(this->llvmIR.CreateNot(children[0]), truenode);
        }

        case triton::ast::LOR_NODE: {
          auto* truenode = llvm::ConstantInt::get(this->llvmContext, llvm::APInt(1, 1));
          return this->llvmIR.CreateICmpEQ(this->llvmIR.CreateOr(children), truenode);
        }

        case triton::ast::LXOR_NODE: {
          auto* child0  = children[0];
          auto* child1  = children[1];
          auto* current = this->llvmIR.CreateXor(child0, child1);

          for (triton::usize index = 2; index < children.size(); index++) {
            current = this->llvmIR.CreateXor(current, children[index]);
          }

          auto* truenode = llvm::ConstantInt::get(this->llvmContext, llvm::APInt(1, 1));
          return this->llvmIR.CreateICmpEQ(current, truenode);
        }

        case triton::ast::REFERENCE_NODE:
          return results->at(reinterpret_cast<triton::ast::ReferenceNode*>(node.get())->getSymbolicExpression()->getAst());

        case triton::ast::SELECT_NODE: {
#if LLVM_VERSION_MAJOR >= 20
          auto* ptrTy = llvm::PointerType::get(this->llvmContext, 0);
          auto* ptr = this->llvmIR.CreateIntToPtr(children[1], ptrTy);
#else
          auto* ptr = this->llvmIR.CreateIntToPtr(children[1], llvm::Type::getInt8Ty(this->llvmContext)->getPointerTo());
#endif
          return this->llvmIR.CreateLoad(llvm::Type::getInt8Ty(this->llvmContext), ptr);
        }

        case triton::ast::STORE_NODE: {
#if LLVM_VERSION_MAJOR >= 20
          auto* ptrTy = llvm::PointerType::get(this->llvmContext, 0);
          auto* ptr = this->llvmIR.CreateIntToPtr(children[1], ptrTy);
#else
          auto* ptr = this->llvmIR.CreateIntToPtr(children[1], llvm::Type::getInt8Ty(this->llvmContext)->getPointerTo());
#endif
          return this->llvmIR.CreateStore(children[2], ptr);
        }

        case triton::ast::SX_NODE:
          return this->llvmIR.CreateSExt(children[1], llvm::IntegerType::get(this->llvmContext, node->getBitvectorSize()));

        case triton::ast::VARIABLE_NODE:
          return this->llvmVars.at(node);

        case triton::ast::ZX_NODE:
          return this->llvmIR.CreateZExt(children[1], llvm::IntegerType::get(this->llvmContext, node->getBitvectorSize()));

        default:
          throw triton::exceptions::AstLifting("TritonToLLVM::do_convert(): Invalid kind of node.");
      }
    }

  }; /* ast namespace */
}; /* triton namespace */
