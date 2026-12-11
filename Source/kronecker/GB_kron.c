//------------------------------------------------------------------------------
// GB_kron: C<M> = accum (C, kron(A,B))
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// C<M> = accum (C, kron(A,B))

// The input matrices A and B are optionally transposed.

#define GB_FREE_WORKSPACE   \
{                           \
    GB_Matrix_free (&AT) ;  \
    GB_Matrix_free (&BT) ;  \
}

#define GB_FREE_ALL         \
{                           \
    GB_FREE_WORKSPACE ;     \
    GB_Matrix_free (&T) ;   \
}

#include "kronecker/GB_kron.h"
#include "mxm/GB_mxm.h"
#include "transpose/GB_transpose.h"
#include "mask/GB_accum_mask.h"
#include "scalar/GB_Scalar_wrap.h"

GrB_Info GB_kron                    // C<M> = accum (C, kron(A,B))
(
    GrB_Matrix C,                   // input/output matrix for results
    const bool C_replace,           // if true, clear C before writing to it
    const GrB_Matrix M,             // optional mask for C, unused if NULL
    const bool Mask_comp,           // if true, use !M
    const bool Mask_struct,         // if true, use the only structure of M
    const GrB_BinaryOp accum,       // optional accum for Z=accum(C,T)
    const GrB_BinaryOp op_in,       // defines '*' for kron(A,B)
    const GrB_Matrix A,             // input matrix
    bool A_transpose,               // if true, use A' instead of A
    const GrB_Matrix B,             // input matrix
    bool B_transpose,               // if true, use B' instead of B
    const GrB_IndexUnaryOp sel_in,  // optional selector for C, unused if NULL
    const GrB_Scalar Thunk,         // third input: scalar y
    GB_Werk Werk
)
{

    //--------------------------------------------------------------------------
    // check inputs
    //--------------------------------------------------------------------------

    // C may be aliased with M, A, and/or B

    GrB_Info info ;
    struct GB_Matrix_opaque T_header, AT_header, BT_header ;
    GrB_Matrix T = NULL, AT = NULL, BT = NULL ;
    GrB_BinaryOp op = op_in ;
    GrB_IndexUnaryOp sel = sel_in ;

    GB_RETURN_IF_NULL_OR_FAULTY (op) ;
    GB_RETURN_IF_FAULTY_OR_POSITIONAL (accum) ;

    if (sel != NULL)
    {
        GB_RETURN_IF_NULL_OR_FAULTY (sel) ;
        GB_RETURN_IF_NULL_OR_INVALID (Thunk) ;
        GB_MATRIX_WAIT (Thunk) ;
        if (GB_nnz ((GrB_Matrix) Thunk) == 0)
        {
            GB_ERROR (GrB_EMPTY_OBJECT,
                "Thunk for Kronecker selector [%s] cannot be empty", sel->name) ;
        }
        if (!GB_Type_compatible (op->ztype, sel->xtype))
        {
            GB_ERROR (GrB_DOMAIN_MISMATCH,
                "Incompatible type for Kronecker:\n"
                "selector input type [%s]\n"
                "cannot be typecast to operator Kronecker result type [%s]",
                op->ztype->name, sel->xtype->name) ;
        }
        if (!GB_Type_compatible (GrB_BOOL, sel->ztype))
        {
            GB_ERROR (GrB_DOMAIN_MISMATCH,
                "Output of user-defined IndexUnaryOp [%s] is [%s]\n"
                "which cannot be typecasted to bool\n",
                sel->name, sel->ztype->name) ;
        }
        if (!GB_Type_compatible (Thunk->type, sel->ytype))
        {
            GB_ERROR (GrB_DOMAIN_MISMATCH,
                "Incompatible type for Kronecker:\n"
                "Kronecker Thunk type [%s] and selector scalar type [%s]"
                " not compatible",
                Thunk->type->name, sel->ytype->name) ;
        }
    }

    ASSERT_MATRIX_OK (C, "C input for GB_kron", GB0) ;
    ASSERT_MATRIX_OK_OR_NULL (M, "M for GB_kron", GB0) ;
    ASSERT_BINARYOP_OK_OR_NULL (accum, "accum for GB_kron", GB0) ;
    ASSERT_BINARYOP_OK (op, "op for GB_kron", GB0) ;
    ASSERT_MATRIX_OK (A, "A for GB_kron", GB0) ;
    ASSERT_MATRIX_OK (B, "B for GB_kron", GB0) ;

    // check domains and dimensions for C<M> = accum (C,T)
    GB_OK (GB_compatible (C->type, C, M, Mask_struct, accum, op->ztype,
        Werk)) ;

    // T=op(A,B) via op operator, so A and B must be compatible with z=op(a,b)
    GB_OK (GB_BinaryOp_compatible (op, NULL, A->type, B->type, GB_ignore_code,
        Werk)) ;

    // delete any lingering zombies and assemble any pending tuples in A and B,
    // so that cnz = nnz(A) * nnz(B) can be computed.  Updates of C and M are
    // done after this check.
    GB_MATRIX_WAIT (A) ;
    GB_MATRIX_WAIT (B) ;

    // check the dimensions of C
    int64_t anrows = (A_transpose) ? GB_NCOLS (A) : GB_NROWS (A) ;
    int64_t ancols = (A_transpose) ? GB_NROWS (A) : GB_NCOLS (A) ;
    int64_t bnrows = (B_transpose) ? GB_NCOLS (B) : GB_NROWS (B) ;
    int64_t bncols = (B_transpose) ? GB_NROWS (B) : GB_NCOLS (B) ;
    uint64_t cnrows, cncols, cnz = 0 ;
    bool ok = GB_int64_multiply (&cnrows, anrows,  bnrows) ;
    ok = ok && GB_int64_multiply (&cncols, ancols,  bncols) ;
    ok = ok && GB_int64_multiply (&cnz, GB_nnz (A), GB_nnz (B)) ;
    if (!ok || GB_NROWS (C) != cnrows || GB_NCOLS (C) != cncols)
    { 
        GB_ERROR (GrB_DIMENSION_MISMATCH, "%s:\n"
            "output is " GBd "-by-" GBd "; must be " GBu "-by-" GBu "\n"
            "first input is " GBd "-by-" GBd "%s with " GBd " entries\n"
            "second input is " GBd "-by-" GBd "%s with " GBd " entries",
            ok ? "Dimensions not compatible:" : "Problem too large:",
            GB_NROWS (C), GB_NCOLS (C), cnrows, cncols,
            anrows, ancols, A_transpose ? " (transposed)" : "", GB_nnz (A),
            bnrows, bncols, B_transpose ? " (transposed)" : "", GB_nnz (B)) ;
    }

    // quick return if an empty mask is complemented
    GB_RETURN_IF_QUICK_MASK (C, C_replace, M, Mask_comp, Mask_struct) ;

    //--------------------------------------------------------------------------
    // transpose A and B if requested
    //--------------------------------------------------------------------------

    const bool Mask_is_applicable = (M != NULL && !Mask_comp);
    const bool T_is_csc = Mask_is_applicable ? M->is_csc : C->is_csc;
    if (!Mask_is_applicable && T_is_csc != A->is_csc)
    { 
        // Negate A_transpose
        A_transpose = !A_transpose ;
    }
    if (!Mask_is_applicable && T_is_csc != B->is_csc)
    { 
        // Negate B_transpose
        B_transpose = !B_transpose ;
    }

    // do not flipij the builtin positional ops (FIRSTI, and friends);
    // this is no longer needed with the new index binary ops.
    bool flipij = (!T_is_csc) ;
    bool flipij_sel = flipij ;

    GB_Opcode opcode_sel = (sel == NULL) ? GB_NOP_code : sel->opcode ;

    bool negate_thunk = false ;

    if (flipij_sel && GB_IS_INDEXUNARYOP_CODE_POSITIONAL (opcode_sel))
    { 

        //----------------------------------------------------------------------
        // tril, triu, diag, offdiag, ...: handle the flip
        //----------------------------------------------------------------------

        // The built-in operators are modified so they can always work as if A
        // were in CSC format.  If A is not in CSC, then the operation is
        // flipped.

        switch (opcode_sel)
        {
            // TRIL becomes TRIU with thunk negated
            case GB_TRIL_idxunop_code : 
                negate_thunk = true ;
                sel = GrB_TRIU ;
                break ;

            // TRIU becomes TRIL with thunk negated
            case GB_TRIU_idxunop_code : 
                negate_thunk = true ;
                sel = GrB_TRIL ;
                break ;

            // DIAG, OFFDIAG, DIAGINDEX: same op, but negate the thunk
            case GB_DIAG_idxunop_code : 
            case GB_OFFDIAG_idxunop_code : 
            case GB_DIAGINDEX_idxunop_code : 
                negate_thunk = true ;
                break ;

            // ROWINDEX becomes COLINDEX
            case GB_ROWINDEX_idxunop_code  : 
                // i+thunk becomes j+thunk: no change to thunk
                sel = (sel->ztype == GrB_INT32) ? GrB_COLINDEX_INT32
                                                : GrB_COLINDEX_INT64 ;
                break ;

            // COLINDEX becomes ROWINDEX
            case GB_COLINDEX_idxunop_code  : 
                // j+thunk becomes i+thunk: no change to thunk
                sel = (sel->ztype == GrB_INT32) ? GrB_ROWINDEX_INT32
                                                : GrB_ROWINDEX_INT64 ;
                break ;

            // COLLE becomes ROWLE
            case GB_COLLE_idxunop_code : 
                // j <= thunk becomes i <= thunk: no change to thunk
                sel = GrB_ROWLE ;
                break ;

            // COLGT becomes ROWGT
            case GB_COLGT_idxunop_code : 
                // j > thunk becomes i > thunk: no change to thunk
                sel = GrB_ROWGT ;
                break ;

            // ROWLE becomes COLLE
            case GB_ROWLE_idxunop_code : 
                // i <= thunk becomes j <= thunk: no change to thunk
                sel = GrB_COLLE ;
                break ;

            // ROWGT becomes COLGT
            case GB_ROWGT_idxunop_code : 
                // i > thunk becomes j > thunk: no change to thunk
                sel = GrB_COLGT ;
                break ;

            default:;
        }

        // flipij_sel is now false for any positional operator
        flipij_sel = false ;
    }
    
    if (sel != NULL && opcode_sel != GB_USER_idxunop_code)
    { 
        // flipij can still be true but is only needed for if the
        // GrB_IndexUnaryOp is user-defined.  So set here it to false for all
        // but user-defined ops.
        flipij_sel = false ;
    }

    //--------------------------------------------------------------------------
    // negate the Thunk if needed
    //--------------------------------------------------------------------------

    GrB_Scalar Thunk2 ;
    struct GB_Scalar_opaque Thunk2_header ;
    int64_t ithunk = 0 ;
    if (negate_thunk)
    { 
        // Thunk = -(int64_t) Thunk
        GB_cast_scalar (&ithunk, GB_INT64_code, Thunk->x, Thunk->type->code,
            sizeof (int64_t)) ;
        ithunk = -ithunk ;
        Thunk2 = GB_Scalar_wrap (&Thunk2_header, GrB_INT64, &ithunk) ;
    }
    else
    { 
        // use Thunk as-is
        Thunk2 = Thunk ;
    }

    bool A_is_pattern, B_is_pattern ;
    GB_binop_pattern (&A_is_pattern, &B_is_pattern, false, op->opcode) ;
    if (!Mask_is_applicable)
    {
        if (A_transpose)
        { 
            // AT = A' and typecast to op->xtype
            GBURBLE ("(A transpose) ") ;
            GB_CLEAR_MATRIX_HEADER (AT, &AT_header) ;
            GB_OK (GB_transpose_cast (AT, op->xtype, T_is_csc, A, A_is_pattern,
                Werk)) ;
            ASSERT_MATRIX_OK (AT, "AT kron", GB0) ;
        }

        if (B_transpose)
        { 
            // BT = B' and typecast to op->ytype
            GBURBLE ("(B transpose) ") ;
            GB_CLEAR_MATRIX_HEADER (BT, &BT_header) ;
            GB_OK (GB_transpose_cast (BT, op->ytype, T_is_csc, B, B_is_pattern,
                Werk)) ;
            ASSERT_MATRIX_OK (BT, "BT kron", GB0) ;
        }
    }
    
    //--------------------------------------------------------------------------
    // T = kron(A,B)
    //--------------------------------------------------------------------------

    const GrB_Matrix A_kron =
    (!Mask_is_applicable && A_transpose) ? AT : A;

    const GrB_Matrix B_kron =
        (!Mask_is_applicable && B_transpose) ? BT : B;

    const bool A_kron_transpose =
        Mask_is_applicable ? A_transpose : false;

    const bool B_kron_transpose =
        Mask_is_applicable ? B_transpose : false;

    GB_CLEAR_MATRIX_HEADER (T, &T_header) ;
    GB_OK (GB_kroner (T, T_is_csc, op, Mask_is_applicable ? false : flipij,
        A_kron, A_is_pattern, A_kron_transpose,
        B_kron, B_is_pattern, B_kron_transpose,
        M, Mask_comp, Mask_struct,
        sel, flipij_sel, Thunk2, Werk)) ;

    if (T->is_csc != C->is_csc)
    {
        info = GB_transpose_in_place(T, T_is_csc, Werk);

        if (info != GrB_SUCCESS)
        {
            GB_Matrix_free(&T);
            GB_FREE_WORKSPACE ;
            return info;
        }
    }
    GB_FREE_WORKSPACE ;
    ASSERT_MATRIX_OK (T, "T = kron(A,B)", GB0) ;

    //--------------------------------------------------------------------------
    // C<M> = accum (C,T): accumulate the results into C via the mask
    //--------------------------------------------------------------------------

    // Result is a pure C=T (no accum, replace, mask baked into T or absent):
    // transplant T straight into C. A, B, M are fully consumed by GB_kroner, so
    // overwriting C is safe even if C aliases one of them.
    if (accum == NULL && C_replace && (M == NULL || Mask_is_applicable))
    {
        return (GB_transplant (C, C->type, &T, Werk)) ;
    }
    
    // The mask is baked into T only when it is non-complemented AND not the
    // no-accum/no-replace (append) case (where a bare C=T would clear C's
    // unmasked entries). Otherwise pass M to GB_accum_mask.
    const bool mask_baked = Mask_is_applicable && (accum != NULL || C_replace) ;
    return (GB_accum_mask (C, mask_baked ? NULL : M, NULL, accum, &T,
        C_replace, Mask_comp, Mask_struct, Werk)) ;
}
