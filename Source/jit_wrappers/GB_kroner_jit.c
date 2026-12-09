//------------------------------------------------------------------------------
// GB_kroner_jit: kronecker product
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB.h"
#include "jitifyer/GB_stringify.h"

typedef GB_JIT_KERNEL_KRONER_PROTO ((*GB_jit_dl_function)) ;

GrB_Info GB_kroner_jit
(
    // output:
    GrB_Matrix C,
    // input:
    const GrB_BinaryOp binaryop,
    const GrB_IndexUnaryOp select,
    const GB_void *y,
    const bool flipij,
    const bool flipij_sel,
    const GrB_Matrix A,
    const bool A_transpose,
    const GrB_Matrix B,
    const bool B_transpose,
    const GrB_Matrix Mask,
    const bool Mask_struct,
    const bool Mask_comp,
    const int nthreads
)
{ 

    //--------------------------------------------------------------------------
    // encodify the problem
    //--------------------------------------------------------------------------

    // C is sparse, hypersparse, or full, where sparse/hypersparse leads to
    // the same kernel, so C is treated as if sparse.  C->h is constructed
    // in the caller, not in the JIT kernel.
    int C_sparsity = (GB_IS_SPARSE (C) || GB_IS_HYPERSPARSE (C)) ?
        GxB_HYPERSPARSE : GxB_FULL ;

    GB_jit_encoding encoding ;
    char *suffix ;
    uint64_t hash = GB_encodify_ewise (&encoding, &suffix,
        GB_JIT_KERNEL_KRONER, /* is_ewisemult: */ false, /* C_iso: */ C->iso,
        /* C_in_iso: */ false, C_sparsity, C->type,
        C->p_is_32, C->j_is_32, C->i_is_32,
        /* M: */ Mask, Mask_struct, Mask_comp, binaryop, flipij,
        (select != NULL && flipij_sel), A, B) ;

    // Include both operator and selector information in the JIT kernel name
    // to avoid filename collisions between different specializations.
    char combined_suffix [GB_KLEN] ;

    if (hash != UINT64_MAX && select != NULL)
    { 
        GB_jit_encoding sel_encoding ;
        char *sel_suffix ;

        uint64_t sel_hash = GB_encodify_select (&sel_encoding, &sel_suffix,
            GB_JIT_KERNEL_SELECT_BITMAP, C, select, flipij_sel, C) ;

        if (sel_hash == UINT64_MAX)
        { 
            hash = UINT64_MAX ;
        }
        else
        { 
            // Include the selector definition (not just its name) in the
            // kernel identity, so a changed definition cannot reuse a stale
            // kernel across processes or cache directories.
            uint64_t defn_hash = (select->defn == NULL) ? 0 :
                GB_jitifyer_hash (select->defn, select->defn_size, true) ;
            uint64_t hashes[3] = {hash, sel_hash, defn_hash} ;
            hash = GB_jitifyer_hash (hashes, sizeof(hashes), true) ;
        }

        int n = snprintf (combined_suffix, sizeof (combined_suffix),
            "%s%s%016" PRIx64 "%s%s", (suffix != NULL) ? suffix : "",
            (suffix != NULL) ? "_" : "", sel_encoding.code,
            (sel_suffix != NULL) ? "_" : "", (sel_suffix != NULL) ? sel_suffix : "") ;

        suffix = combined_suffix ;
        encoding.suffix_len = (uint32_t) n ;
    }
        
    //--------------------------------------------------------------------------
    // get the kernel function pointer, loading or compiling it if needed
    //--------------------------------------------------------------------------

    void *dl_function ;
    GrB_Info info = GB_jitifyer_load (&dl_function,
        GB_jit_ewise_family, "kroner",
        hash, &encoding, suffix, (GrB_Semiring) select, NULL,
        (GB_Operator) binaryop, C->type, A->type, B->type) ;
    if (info != GrB_SUCCESS) return (info) ;

    //--------------------------------------------------------------------------
    // call the jit kernel and return result
    //--------------------------------------------------------------------------

    #include "include/GB_pedantic_disable.h"
    GB_jit_dl_function GB_jit_kernel = (GB_jit_dl_function) dl_function ;
    return (GB_jit_kernel (C, A, A_transpose, B, B_transpose, flipij, Mask, Mask_struct, Mask_comp, nthreads, binaryop->theta, select, y, &GB_callback)) ;
}

