#ifndef XTX_H
#define XTX_H
#include <Rinternals.h>

/* The work splitting helpers (xtx_block_count(), xtx_reduce_threads(),
   xtx_chunk_start(), xtx_combine(), ...) and the term structure are those
   of the shared C core (core/xtx_core.h), so that R and Python split the
   same work the same way. */
#include "xtx_core.h"

/* Slots of the list returned by xtx_setup(), in order.  Designs saved
   before the contrast cache was introduced stop at XTX_SETUP_NTERMS: check
   XLENGTH(setup) > XTX_SETUP_CONTRAST_ROWS before reading that slot. */
enum {
    XTX_SETUP_FACTORS = 0,
    XTX_SETUP_CONTR1,
    XTX_SETUP_CONTR2,
    XTX_SETUP_NLEVS,
    XTX_SETUP_COLUMNS,
    XTX_SETUP_COUNT,
    XTX_SETUP_RHS_RESPONSE,
    XTX_SETUP_INTERCEPT,
    XTX_SETUP_XNAMES,
    XTX_SETUP_ASSIGN,
    XTX_SETUP_NVAR,
    XTX_SETUP_NTERMS,
    XTX_SETUP_CONTRAST_ROWS,
    XTX_SETUP_LEN
};

SEXP xtx_setup(SEXP terms, SEXP vars, SEXP rho);
/* A contrast of the set-up as an index map (class "xtx_cmap"), and the
   dimensions of a contrast, a matrix or a map. */
int xtx_is_cmap(SEXP m);
int xtx_cm_nrow(SEXP m);
int xtx_cm_ncol(SEXP m);
SEXP xtx_vars(SEXP setup, SEXP vars);
SEXP xtx_fill(SEXP setup, SEXP vars, SEXP nthreads);
SEXP xtx_fill_columns(SEXP, SEXP, SEXP);
SEXP xtx_scaled_dense_mult(SEXP, SEXP, SEXP);
SEXP xtx_numeric_gram(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_mult(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_crossprod(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_quad(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_predict(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_gram_diag(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_gram_mult(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_symmetric(SEXP);
SEXP xtx_jac_sparse(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_dense(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_patterns_new(void);
SEXP xtx_c_patterns_add(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_patterns_totals(SEXP, SEXP);
SEXP xtx_c_patterns_free(SEXP);
SEXP xtx_row_groups(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_distinct_rows(SEXP, SEXP);
SEXP xtx_jac_entries_mean(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_finite(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_gram(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_gram_select_plan(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_large_groups(SEXP, SEXP);
SEXP xtx_gram_partition(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_sub_collapse(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_quad_sel(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_gram_sel(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_call_center_rows(SEXP);
SEXP xtx_call_center_check(SEXP, SEXP, SEXP);
SEXP xtx_call_center_closed(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_call_qr_plan(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_call_qr_recheck(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_call_qr_update(SEXP, SEXP, SEXP);
SEXP xtx_chol_pivot(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
/* xrtg */
SEXP xtx_struct_ok(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_struct_info(SEXP, SEXP);
SEXP xtx_contrast_selection(SEXP);
SEXP xtx_selection_mode(SEXP, SEXP, SEXP);
SEXP xtx_struct_gram(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_struct_gram_diag(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_struct_xty(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_struct_mult(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_struct_quad(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
/* 3fya */
SEXP xtx_contract_xty(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_contract_mult(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_contract_predict(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_contract_quad(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_contract_quad_sparse(SEXP, SEXP);
SEXP xtx_contract_gsum(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_contract_gsum_plan(SEXP, SEXP);
SEXP xtx_kron_mode(SEXP, SEXP, SEXP);
SEXP xtx_min_nonzero(SEXP, SEXP);
SEXP xtx_all_finite(SEXP);
SEXP xtx_col_norms(SEXP);
SEXP xtx_safe_scale(SEXP);
SEXP xtx_can_fold(SEXP, SEXP, SEXP);
SEXP xtx_scale_product(SEXP, SEXP, SEXP);
SEXP xtx_safe_product(SEXP, SEXP);
SEXP xtx_response_split(SEXP);
SEXP xtx_response_restore(SEXP, SEXP);
SEXP xtx_in_range(SEXP, SEXP, SEXP);
SEXP xtx_codes_ok(SEXP, SEXP);
SEXP xtx_int_unique(SEXP);
SEXP xtx_str_unique(SEXP);
SEXP xtx_pair_values(SEXP, SEXP, SEXP, SEXP, SEXP);
const double **xtx_basis_columns(SEXP basis, int n);
SEXP xtx_fe_gsum(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_fe_crosstabs(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_fe_struct_gsum(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_fe_code(SEXP, SEXP);
SEXP xtx_fe_recode(SEXP, SEXP);
SEXP xtx_fe_nested(SEXP, SEXP, SEXP);
SEXP xtx_codes_valid(SEXP, SEXP, SEXP);
SEXP xtx_fe_code_pair(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_fe_lookup(SEXP, SEXP);
/* a2yq */
/* fused.c */
SEXP xtx_ifelse(SEXP, SEXP, SEXP);
SEXP xtx_notnan(SEXP);
SEXP xtx_fe_moments(SEXP, SEXP);
SEXP xtx_unwrap_vars(SEXP);
SEXP xtx_levels_unused(SEXP, SEXP);
SEXP xtx_omp_max_threads(void);
void xtx_find_blas_threads(void);
SEXP xtx_blas_state(void);
/* error unless the integer vector codes is in 1..G (no NA), fe.c */
void xtx_check_codes(SEXP codes, int G);
/* 3x7y */
SEXP xtx_remote_gram(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_remote_xty(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_remote_gsum(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_remote_na(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_remote_na_gsum(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_graph_stages(SEXP, SEXP);
SEXP xtx_repair_rows(SEXP);
SEXP xtx_group_values(SEXP, SEXP, SEXP);
SEXP xtx_core_defaults(void);
SEXP xtx_compress_plan(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_compress_ok(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_scan_limit(SEXP, SEXP);
SEXP xtx_remote_cell_design(SEXP, SEXP, SEXP);
SEXP xtx_remote_cell_colsums(SEXP, SEXP, SEXP, SEXP);
/* m6nd */
SEXP xtx_c_sql_kw(SEXP);
SEXP xtx_c_sql_quote(SEXP, SEXP);
SEXP xtx_c_sql_translate(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_repeatable(SEXP);
SEXP xtx_c_sql_fusible(SEXP);
SEXP xtx_c_sql_fuse(SEXP, SEXP);
SEXP xtx_c_sql_key1(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_vnames(SEXP, SEXP, SEXP);
SEXP xtx_c_sql_missing(SEXP);
SEXP xtx_c_sql_prod(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_base(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_scan(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_request(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_predict(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);


SEXP xtx_c_sql_text(SEXP, SEXP, SEXP);
SEXP xtx_c_sql_colsums_ex(SEXP, SEXP, SEXP);
SEXP xtx_c_sql_patterns(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_patterns_pass(SEXP, SEXP, SEXP, SEXP);

#endif
