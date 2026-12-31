#ifdef _OPENMP
/* Rinternals.h defines match, which breaks LLVM's OpenMP pragmas. */
#include <omp.h>
#endif
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#include "xtx.h"
#include "../inst/include/xtx_tiles.h"
SEXP xtx_eval_v4(SEXP, SEXP, SEXP, int, int, int, xtx_tile_fn, const void *, int, int, SEXP, int, SEXP, int);
SEXP xtx_dense_predict(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_gop_plan(SEXP, SEXP, SEXP);
SEXP xtx_gop_build(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_gop_apply(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_products(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_eval_mult(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_compile_recipe(SEXP, SEXP, SEXP);
SEXP xtx_snapshot(SEXP);
SEXP xtx_dense_snapshot(SEXP);
SEXP xtx_graph_tiles(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_group_stat(SEXP, SEXP, SEXP, SEXP, SEXP);

/* The process that loaded the package (0 when it was itself forked, see
   .onLoad()). A process forked from it, such as a worker of
   parallel::mclapply(), inherits the state of GCC's OpenMP runtime without
   its threads: a parallel region would wait for them forever. */
static long load_pid = 0;

static long current_pid(void)
{
#ifdef _WIN32
    return 1; /* no fork() */
#else
    return (long) getpid();
#endif
}

/* Called when the package is loaded in a forked process. */
SEXP xtx_loaded_in_fork(void)
{
    load_pid = 0;
    return R_NilValue;
}

/* The threads to use of the `most` available, n as in xtx_threads() of the
   core (NA: by default). */
SEXP xtx_threads_of(SEXP n, SEXP most)
{
    return ScalarInteger(xtx_threads(asReal(n), asInteger(most)));
}

/* The threads available: every kernel's number of threads is at most this
   (xtx_max_threads() in R/threads.R). One in a forked process. */
SEXP xtx_omp_max_threads(void)
{
#ifdef _OPENMP
    if (current_pid() != load_pid) {
        /* also for a BLAS with OpenMP threads, which the kernels call */
        omp_set_num_threads(1);
        return ScalarInteger(1);
    }
    return ScalarInteger(xtx_max_threads());
#else
    return ScalarInteger(1);
#endif
}

/* The core's minimum rows of a reduction's chunk (for the tests):
   sets it to `rows` (unless NULL) and returns the previous value. */
SEXP xtx_min_chunk_rows(SEXP rows)
{
    xtx_len old = xtx_red_min_rows;
    if (rows != R_NilValue) xtx_set_min_chunk_rows((xtx_len) asReal(rows));
    return ScalarReal((double) old);
}

static const R_CallMethodDef CallEntries[] = {
    {"xtx_group_stat", (DL_FUNC) &xtx_group_stat, 5},
    {"xtx_dense_predict", (DL_FUNC) &xtx_dense_predict, 4},
    {"xtx_gop_plan", (DL_FUNC) &xtx_gop_plan, 3},
    {"xtx_gop_build", (DL_FUNC) &xtx_gop_build, 7},
    {"xtx_gop_apply", (DL_FUNC) &xtx_gop_apply, 4},
    {"xtx_products", (DL_FUNC) &xtx_products, 5},
    {"xtx_eval_mult", (DL_FUNC) &xtx_eval_mult, 4},
    {"xtx_compile_recipe", (DL_FUNC) &xtx_compile_recipe, 3},
    {"xtx_snapshot", (DL_FUNC) &xtx_snapshot, 1},
    {"xtx_dense_snapshot", (DL_FUNC) &xtx_dense_snapshot, 1},
    {"xtx_graph_tiles", (DL_FUNC) &xtx_graph_tiles, 8},
    {"xtx_setup", (DL_FUNC) &xtx_setup, 3},
    {"xtx_fill", (DL_FUNC) &xtx_fill, 3},
    {"xtx_scaled_dense_mult", (DL_FUNC) &xtx_scaled_dense_mult, 3},
    {"xtx_cross", (DL_FUNC) &xtx_cross, 5},
    {"xtx_jac_mult", (DL_FUNC) &xtx_jac_mult, 4},
    {"xtx_jac_crossprod", (DL_FUNC) &xtx_jac_crossprod, 6},
    {"xtx_jac_predict", (DL_FUNC) &xtx_jac_predict, 6},
    {"xtx_jac_gram_diag", (DL_FUNC) &xtx_jac_gram_diag, 4},
    {"xtx_jac_gram_mult", (DL_FUNC) &xtx_jac_gram_mult, 4},
    {"xtx_symmetric", (DL_FUNC) &xtx_symmetric, 1},
    {"xtx_jac_sparse", (DL_FUNC) &xtx_jac_sparse, 2},
    {"xtx_jac_dense", (DL_FUNC) &xtx_jac_dense, 2},
    {"xtx_c_patterns_new", (DL_FUNC) &xtx_c_patterns_new, 0},
    {"xtx_c_patterns_add", (DL_FUNC) &xtx_c_patterns_add, 7},
    {"xtx_c_patterns_totals", (DL_FUNC) &xtx_c_patterns_totals, 2},
    {"xtx_c_patterns_free", (DL_FUNC) &xtx_c_patterns_free, 1},
    {"xtx_regroup", (DL_FUNC) &xtx_regroup, 3},
    {"xtx_row_groups", (DL_FUNC) &xtx_row_groups, 1},
    {"xtx_distinct_rows", (DL_FUNC) &xtx_distinct_rows, 2},
    {"xtx_jac_entries_mean", (DL_FUNC) &xtx_jac_entries_mean, 2},
    {"xtx_jac_finite", (DL_FUNC) &xtx_jac_finite, 2},
    {"xtx_gram_select_plan", (DL_FUNC) &xtx_gram_select_plan, 3},
    {"xtx_large_groups", (DL_FUNC) &xtx_large_groups, 2},
    {"xtx_gram_partition", (DL_FUNC) &xtx_gram_partition, 6},
    {"xtx_sub_collapse", (DL_FUNC) &xtx_sub_collapse, 4},
    {"xtx_jac_gram_sel", (DL_FUNC) &xtx_jac_gram_sel, 9},
    {"xtx_center_rows", (DL_FUNC) &xtx_call_center_rows, 1},
    {"xtx_center_shift", (DL_FUNC) &xtx_call_center_shift, 1},
    {"xtx_center_check", (DL_FUNC) &xtx_call_center_check, 3},
    {"xtx_center_terms", (DL_FUNC) &xtx_call_center_terms, 2},
    {"xtx_center_closed", (DL_FUNC) &xtx_call_center_closed, 4},
    {"xtx_qr_factor", (DL_FUNC) &xtx_call_qr_factor, 4},
    {"xtx_qr_solve", (DL_FUNC) &xtx_call_qr_solve, 5},
    /* xrtg */
    {"xtx_struct_ok", (DL_FUNC) &xtx_struct_ok, 3},
    {"xtx_struct_info", (DL_FUNC) &xtx_struct_info, 1},
    {"xtx_dense_vector", (DL_FUNC) &xtx_dense_vector_call, 4},
    {"xtx_dense_weighted", (DL_FUNC) &xtx_dense_weighted_call, 4},
    {"xtx_dense_quad", (DL_FUNC) &xtx_dense_quad, 3},
    {"xtx_gsum_fits", (DL_FUNC) &xtx_gsum_fits, 2},
    {"xtx_struct_gram", (DL_FUNC) &xtx_struct_gram, 4},
    {"xtx_struct_pair", (DL_FUNC) &xtx_struct_pair, 5},
    {"xtx_struct_gram_diag", (DL_FUNC) &xtx_struct_gram_diag, 3},
    /* 3fya */
    {"xtx_contract_xty", (DL_FUNC) &xtx_contract_xty, 3},
    {"xtx_contract_mult", (DL_FUNC) &xtx_contract_mult, 3},
    {"xtx_contract_predict", (DL_FUNC) &xtx_contract_predict, 5},
    {"xtx_contract_quad_sparse", (DL_FUNC) &xtx_contract_quad_sparse, 1},
    {"xtx_contract_gsum", (DL_FUNC) &xtx_contract_gsum, 2},
    {"xtx_min_nonzero", (DL_FUNC) &xtx_min_nonzero, 1},
    {"xtx_all_finite", (DL_FUNC) &xtx_all_finite, 1},
    {"xtx_col_norms", (DL_FUNC) &xtx_col_norms, 1},
    {"xtx_safe_scale", (DL_FUNC) &xtx_safe_scale, 1},
    {"xtx_can_fold", (DL_FUNC) &xtx_can_fold, 3},
    {"xtx_scale_product", (DL_FUNC) &xtx_scale_product, 3},
    {"xtx_safe_product", (DL_FUNC) &xtx_safe_product, 2},
    {"xtx_response_split", (DL_FUNC) &xtx_response_split, 1},
    {"xtx_response_restore", (DL_FUNC) &xtx_response_restore, 2},
    {"xtx_codes_ok", (DL_FUNC) &xtx_codes_ok, 2},
    {"xtx_int_unique", (DL_FUNC) &xtx_int_unique, 1},
    {"xtx_str_unique", (DL_FUNC) &xtx_str_unique, 1},
    {"xtx_block_bindings", (DL_FUNC) &xtx_block_bindings, 3},
    {"xtx_block_given", (DL_FUNC) &xtx_block_given, 1},
    {"xtx_fe_gsum", (DL_FUNC) &xtx_fe_gsum, 4},
    {"xtx_fe_crosstabs", (DL_FUNC) &xtx_fe_crosstabs, 6},
    {"xtx_fe_struct_gsum", (DL_FUNC) &xtx_fe_struct_gsum, 5},
    {"xtx_key_groups", (DL_FUNC) &xtx_c_key_groups, 1},
    {"xtx_key_match", (DL_FUNC) &xtx_c_key_match, 2},
    {"xtx_fe_nested", (DL_FUNC) &xtx_fe_nested, 3},
    {"xtx_codes_valid", (DL_FUNC) &xtx_codes_valid, 3},
    {"xtx_fe_lookup", (DL_FUNC) &xtx_fe_lookup, 2},
    /* a2yq */
    {"xtx_ifelse", (DL_FUNC) &xtx_ifelse, 3},
    {"xtx_notnan", (DL_FUNC) &xtx_notnan, 1},
    {"xtx_unwrap_vars", (DL_FUNC) &xtx_unwrap_vars, 1},
    {"xtx_levels_unused", (DL_FUNC) &xtx_levels_unused, 2},
    {"xtx_threads", (DL_FUNC) &xtx_threads_of, 2},
    {"xtx_omp_max_threads", (DL_FUNC) &xtx_omp_max_threads, 0},
    {"xtx_blas_state", (DL_FUNC) &xtx_blas_state, 0},
    {"xtx_loaded_in_fork", (DL_FUNC) &xtx_loaded_in_fork, 0},
    {"xtx_min_chunk_rows", (DL_FUNC) &xtx_min_chunk_rows, 1},
    /* 3x7y */
    {"xtx_remote_gram", (DL_FUNC) &xtx_remote_gram, 5},
    {"xtx_remote_xty", (DL_FUNC) &xtx_remote_xty, 6},
    {"xtx_remote_gsum", (DL_FUNC) &xtx_remote_gsum, 6},
    {"xtx_remote_na", (DL_FUNC) &xtx_remote_na, 8},
    {"xtx_remote_na_gsum", (DL_FUNC) &xtx_remote_na_gsum, 4},
    {"xtx_graph_names", (DL_FUNC) &xtx_graph_names, 0},
    {"xtx_graph_plan", (DL_FUNC) &xtx_graph_plan, 4},
    {"xtx_repair_rows", (DL_FUNC) &xtx_repair_rows, 1},
    {"xtx_group_values", (DL_FUNC) &xtx_group_values, 3},
    {"xtx_core_defaults", (DL_FUNC) &xtx_core_defaults, 0},
    {"xtx_remote_cell_design", (DL_FUNC) &xtx_remote_cell_design, 3},
    /* m6nd */
    {"xtx_c_sql_translate", (DL_FUNC) &xtx_c_sql_translate, 4},
    {"xtx_c_sql_repeatable", (DL_FUNC) &xtx_c_sql_repeatable, 1},
    {"xtx_c_sql_volatile", (DL_FUNC) &xtx_c_sql_volatile, 3},
    {"xtx_c_sql_fusible", (DL_FUNC) &xtx_c_sql_fusible, 2},
    {"xtx_c_sql_fuse", (DL_FUNC) &xtx_c_sql_fuse, 3},
    {"xtx_c_sql_quote", (DL_FUNC) &xtx_c_sql_quote, 1},
    {"xtx_c_sql_vnames", (DL_FUNC) &xtx_c_sql_vnames, 3},
    {"xtx_c_sql_base", (DL_FUNC) &xtx_c_sql_base, 4},
    {"xtx_c_sql_scan", (DL_FUNC) &xtx_c_sql_scan, 5},
    {"xtx_c_sql_request", (DL_FUNC) &xtx_c_sql_request, 2},
    {"xtx_c_sql_predict", (DL_FUNC) &xtx_c_sql_predict, 9},


    {"xtx_c_sql_text", (DL_FUNC) &xtx_c_sql_text, 2},
    {"xtx_c_sql_colsums_ex", (DL_FUNC) &xtx_c_sql_colsums_ex, 2},
    {NULL, NULL, 0}
};

void R_init_XtX(DllInfo *dll)
{
    load_pid = current_pid();
    xtx_find_blas_threads();
    R_RegisterCCallable("XtX", "xtx_eval_v4", (DL_FUNC) &xtx_eval_v4);
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
