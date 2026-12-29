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
SEXP xtx_eval_r(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_cell_transform(SEXP, SEXP, SEXP);
SEXP xtx_cell_solve(SEXP, SEXP);
SEXP xtx_cell_map(SEXP, SEXP);
SEXP xtx_cell_moments(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_cell_mult(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_products(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_row_eval(SEXP, SEXP);
SEXP xtx_eval_mult(SEXP, SEXP, SEXP, SEXP);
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

/* The threads available: every kernel's number of threads is at most this
   (xtx_max_threads() in R/threads.R). One in a forked process. */
SEXP xtx_omp_max_threads(void)
{
#ifdef _OPENMP
    if (current_pid() != load_pid) return ScalarInteger(1);
    return ScalarInteger(omp_get_max_threads());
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
    {"xtx_eval_r", (DL_FUNC) &xtx_eval_r, 15},
    {"xtx_cell_transform", (DL_FUNC) &xtx_cell_transform, 3},
    {"xtx_cell_solve", (DL_FUNC) &xtx_cell_solve, 2},
    {"xtx_cell_map", (DL_FUNC) &xtx_cell_map, 2},
    {"xtx_cell_moments", (DL_FUNC) &xtx_cell_moments, 6},
    {"xtx_cell_mult", (DL_FUNC) &xtx_cell_mult, 4},
    {"xtx_products", (DL_FUNC) &xtx_products, 7},
    {"xtx_row_eval", (DL_FUNC) &xtx_row_eval, 2},
    {"xtx_eval_mult", (DL_FUNC) &xtx_eval_mult, 4},
    {"xtx_setup", (DL_FUNC) &xtx_setup, 3},
    {"xtx_fill", (DL_FUNC) &xtx_fill, 3},
    {"xtx_fill_columns", (DL_FUNC) &xtx_fill_columns, 3},
    {"xtx_scaled_dense_mult", (DL_FUNC) &xtx_scaled_dense_mult, 3},
    {"xtx_numeric_gram", (DL_FUNC) &xtx_numeric_gram, 5},
    {"xtx_jac_mult", (DL_FUNC) &xtx_jac_mult, 9},
    {"xtx_jac_crossprod", (DL_FUNC) &xtx_jac_crossprod, 11},
    {"xtx_jac_quad", (DL_FUNC) &xtx_jac_quad, 9},
    {"xtx_jac_predict", (DL_FUNC) &xtx_jac_predict, 10},
    {"xtx_jac_gram_diag", (DL_FUNC) &xtx_jac_gram_diag, 9},
    {"xtx_jac_gram_mult", (DL_FUNC) &xtx_jac_gram_mult, 9},
    {"xtx_symmetric", (DL_FUNC) &xtx_symmetric, 1},
    {"xtx_jac_sparse", (DL_FUNC) &xtx_jac_sparse, 7},
    {"xtx_jac_dense", (DL_FUNC) &xtx_jac_dense, 7},
    {"xtx_c_patterns_new", (DL_FUNC) &xtx_c_patterns_new, 0},
    {"xtx_c_patterns_add", (DL_FUNC) &xtx_c_patterns_add, 8},
    {"xtx_c_patterns_totals", (DL_FUNC) &xtx_c_patterns_totals, 2},
    {"xtx_c_patterns_free", (DL_FUNC) &xtx_c_patterns_free, 1},
    {"xtx_row_groups", (DL_FUNC) &xtx_row_groups, 8},
    {"xtx_distinct_rows", (DL_FUNC) &xtx_distinct_rows, 2},
    {"xtx_jac_entries_mean", (DL_FUNC) &xtx_jac_entries_mean, 7},
    {"xtx_jac_finite", (DL_FUNC) &xtx_jac_finite, 7},
    {"xtx_jac_gram", (DL_FUNC) &xtx_jac_gram, 15},
    {"xtx_gram_select_plan", (DL_FUNC) &xtx_gram_select_plan, 5},
    {"xtx_large_groups", (DL_FUNC) &xtx_large_groups, 2},
    {"xtx_gram_partition", (DL_FUNC) &xtx_gram_partition, 6},
    {"xtx_sub_collapse", (DL_FUNC) &xtx_sub_collapse, 4},
    {"xtx_jac_quad_sel", (DL_FUNC) &xtx_jac_quad_sel, 9},
    {"xtx_jac_gram_sel", (DL_FUNC) &xtx_jac_gram_sel, 19},
    {"xtx_center_rows", (DL_FUNC) &xtx_call_center_rows, 1},
    {"xtx_center_check", (DL_FUNC) &xtx_call_center_check, 3},
    {"xtx_center_closed", (DL_FUNC) &xtx_call_center_closed, 4},
    {"xtx_qr_plan", (DL_FUNC) &xtx_call_qr_plan, 5},
    {"xtx_qr_recheck", (DL_FUNC) &xtx_call_qr_recheck, 4},
    {"xtx_qr_update", (DL_FUNC) &xtx_call_qr_update, 3},
    {"xtx_chol_pivot", (DL_FUNC) &xtx_chol_pivot, 8},
    /* xrtg */
    {"xtx_struct_ok", (DL_FUNC) &xtx_struct_ok, 4},
    {"xtx_selection_mode", (DL_FUNC) &xtx_selection_mode, 3},
    {"xtx_contrast_selection", (DL_FUNC) &xtx_contrast_selection, 1},
    {"xtx_struct_info", (DL_FUNC) &xtx_struct_info, 2},
    {"xtx_struct_gram", (DL_FUNC) &xtx_struct_gram, 5},
    {"xtx_struct_gram_diag", (DL_FUNC) &xtx_struct_gram_diag, 4},
    {"xtx_struct_xty", (DL_FUNC) &xtx_struct_xty, 4},
    {"xtx_struct_mult", (DL_FUNC) &xtx_struct_mult, 5},
    {"xtx_struct_quad", (DL_FUNC) &xtx_struct_quad, 8},
    /* 3fya */
    {"xtx_contract_xty", (DL_FUNC) &xtx_contract_xty, 4},
    {"xtx_contract_mult", (DL_FUNC) &xtx_contract_mult, 4},
    {"xtx_contract_predict", (DL_FUNC) &xtx_contract_predict, 6},
    {"xtx_contract_quad", (DL_FUNC) &xtx_contract_quad, 5},
    {"xtx_contract_quad_sparse", (DL_FUNC) &xtx_contract_quad_sparse, 2},
    {"xtx_contract_gsum", (DL_FUNC) &xtx_contract_gsum, 4},
    {"xtx_contract_gsum_plan", (DL_FUNC) &xtx_contract_gsum_plan, 2},
    {"xtx_kron_mode", (DL_FUNC) &xtx_kron_mode, 3},
    {"xtx_min_nonzero", (DL_FUNC) &xtx_min_nonzero, 2},
    {"xtx_all_finite", (DL_FUNC) &xtx_all_finite, 1},
    {"xtx_col_norms", (DL_FUNC) &xtx_col_norms, 1},
    {"xtx_safe_scale", (DL_FUNC) &xtx_safe_scale, 1},
    {"xtx_can_fold", (DL_FUNC) &xtx_can_fold, 3},
    {"xtx_scale_product", (DL_FUNC) &xtx_scale_product, 3},
    {"xtx_safe_product", (DL_FUNC) &xtx_safe_product, 2},
    {"xtx_response_split", (DL_FUNC) &xtx_response_split, 1},
    {"xtx_response_restore", (DL_FUNC) &xtx_response_restore, 2},
    {"xtx_in_range", (DL_FUNC) &xtx_in_range, 3},
    {"xtx_codes_ok", (DL_FUNC) &xtx_codes_ok, 2},
    {"xtx_int_unique", (DL_FUNC) &xtx_int_unique, 1},
    {"xtx_str_unique", (DL_FUNC) &xtx_str_unique, 1},
    {"xtx_pair_values", (DL_FUNC) &xtx_pair_values, 5},
    {"xtx_fe_gsum", (DL_FUNC) &xtx_fe_gsum, 4},
    {"xtx_fe_crosstabs", (DL_FUNC) &xtx_fe_crosstabs, 6},
    {"xtx_fe_struct_gsum", (DL_FUNC) &xtx_fe_struct_gsum, 9},
    {"xtx_fe_code", (DL_FUNC) &xtx_fe_code, 2},
    {"xtx_fe_recode", (DL_FUNC) &xtx_fe_recode, 2},
    {"xtx_fe_nested", (DL_FUNC) &xtx_fe_nested, 3},
    {"xtx_codes_valid", (DL_FUNC) &xtx_codes_valid, 3},
    {"xtx_fe_code_pair", (DL_FUNC) &xtx_fe_code_pair, 4},
    {"xtx_fe_lookup", (DL_FUNC) &xtx_fe_lookup, 2},
    /* a2yq */
    {"xtx_ifelse", (DL_FUNC) &xtx_ifelse, 3},
    {"xtx_notnan", (DL_FUNC) &xtx_notnan, 1},
    {"xtx_fe_moments", (DL_FUNC) &xtx_fe_moments, 2},
    {"xtx_unwrap_vars", (DL_FUNC) &xtx_unwrap_vars, 1},
    {"xtx_levels_unused", (DL_FUNC) &xtx_levels_unused, 2},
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
    {"xtx_graph_stages", (DL_FUNC) &xtx_graph_stages, 2},
    {"xtx_repair_rows", (DL_FUNC) &xtx_repair_rows, 1},
    {"xtx_group_values", (DL_FUNC) &xtx_group_values, 3},
    {"xtx_core_defaults", (DL_FUNC) &xtx_core_defaults, 0},
    {"xtx_compress_plan", (DL_FUNC) &xtx_compress_plan, 4},
    {"xtx_compress_ok", (DL_FUNC) &xtx_compress_ok, 4},
    {"xtx_scan_limit", (DL_FUNC) &xtx_scan_limit, 2},
    {"xtx_remote_cell_design", (DL_FUNC) &xtx_remote_cell_design, 3},
    {"xtx_remote_cell_colsums", (DL_FUNC) &xtx_remote_cell_colsums, 4},
    /* m6nd */
    {"xtx_c_sql_kw", (DL_FUNC) &xtx_c_sql_kw, 1},
    {"xtx_c_sql_translate", (DL_FUNC) &xtx_c_sql_translate, 4},
    {"xtx_c_sql_repeatable", (DL_FUNC) &xtx_c_sql_repeatable, 1},
    {"xtx_c_sql_fusible", (DL_FUNC) &xtx_c_sql_fusible, 1},
    {"xtx_c_sql_fuse", (DL_FUNC) &xtx_c_sql_fuse, 2},
    {"xtx_c_sql_quote", (DL_FUNC) &xtx_c_sql_quote, 2},
    {"xtx_c_sql_key1", (DL_FUNC) &xtx_c_sql_key1, 4},
    {"xtx_c_sql_vnames", (DL_FUNC) &xtx_c_sql_vnames, 3},
    {"xtx_c_sql_missing", (DL_FUNC) &xtx_c_sql_missing, 1},
    {"xtx_c_sql_prod", (DL_FUNC) &xtx_c_sql_prod, 4},
    {"xtx_c_sql_base", (DL_FUNC) &xtx_c_sql_base, 5},
    {"xtx_c_sql_scan", (DL_FUNC) &xtx_c_sql_scan, 8},
    {"xtx_c_sql_request", (DL_FUNC) &xtx_c_sql_request, 4},
    {"xtx_c_sql_predict", (DL_FUNC) &xtx_c_sql_predict, 10},


    {"xtx_c_sql_text", (DL_FUNC) &xtx_c_sql_text, 3},
    {"xtx_c_sql_colsums_ex", (DL_FUNC) &xtx_c_sql_colsums_ex, 3},
    {"xtx_c_sql_patterns", (DL_FUNC) &xtx_c_sql_patterns, 6},
    {"xtx_c_sql_patterns_pass", (DL_FUNC) &xtx_c_sql_patterns_pass, 4},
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
