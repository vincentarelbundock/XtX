#ifndef XTX_H
#define XTX_H
#include <Rinternals.h>

/* The work splitting helpers (xtx_block_count(), xtx_reduce_threads(),
   xtx_chunk_start(), xtx_combine(), ...) and the term structure are those
   of the shared C core (core/xtx_core.h), so that R and Python split the
   same work the same way. */
#include "xtx_core.h"

/* Slots of the list returned by xtx_setup(), in order. */
enum {
    XTX_SETUP_SCHEMA = 0,
    XTX_SETUP_CONTR1,
    XTX_SETUP_CONTR2,
    XTX_SETUP_NLEVS,
    XTX_SETUP_COLUMNS,
    XTX_SETUP_COUNT,
    XTX_SETUP_INTERCEPT,
    XTX_SETUP_XNAMES,
    XTX_SETUP_ASSIGN,
    XTX_SETUP_NVAR,
    XTX_SETUP_NTERMS,
    XTX_SETUP_LEN
};

SEXP xtx_setup(SEXP terms, SEXP vars, SEXP rho);
/* A contrast of the set-up as an index map (class "xtx_cmap"), and the
   dimensions of a contrast, a matrix or a map. */
int xtx_is_cmap(SEXP m);
int xtx_cm_ncol(SEXP m);
/* A plain design of R, checked by xtx_read_design() (modelmatrix.c). */
typedef struct {
    int n, p, nvar, nterms, nrefs, max_components, integers;
    const int *nlevs, *columns;
    const sterm *block;             /* template indexed by assignment */
    SEXP slots;                    /* private per-buffer derived values */
    SEXP setup, vars, contr[3];     /* contr[1] and contr[2]: as in `factors` */
    const char *used;               /* 0 for a variable of no term that is read */
    const char *terms;              /* 0 for a term that is not read, or NULL (xtx_fill()) */
} xtx_design;
void xtx_read_design(xtx_design *D, SEXP x);
/* The variables, numbers as doubles: protect them while they are in use. */
SEXP xtx_design_vars(const xtx_design *D);
SEXP xtx_field(SEXP x, const char *name);
SEXP xtx_fill(SEXP x, SEXP cols, SEXP nthreads);
SEXP xtx_scaled_dense_mult(SEXP, SEXP, SEXP);
xtx_scales xtx_scale_operands(SEXP s, xtx_len n);
SEXP xtx_jac_mult(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_project(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_crossprod(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_quad(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_gram_diag(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_gram_mult(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_symmetric(SEXP);
SEXP xtx_jac_sparse(SEXP, SEXP);
SEXP xtx_jac_dense(SEXP, SEXP);
SEXP xtx_c_patterns_new(void);
SEXP xtx_c_patterns_add(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_patterns_totals(SEXP, SEXP);
SEXP xtx_c_patterns_free(SEXP);
SEXP xtx_row_groups(SEXP);
SEXP xtx_regroup(SEXP, SEXP, SEXP);
SEXP xtx_distinct_rows(SEXP, SEXP);
SEXP xtx_jac_entries_mean(SEXP, SEXP);
SEXP xtx_jac_finite(SEXP, SEXP);
SEXP xtx_sub_collapse(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_jac_gram_sel(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_call_center_shift(SEXP);
SEXP xtx_call_center_terms(SEXP, SEXP);
SEXP xtx_call_center_closed(SEXP, SEXP, SEXP);
SEXP xtx_call_qr_factor(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_call_qr_solve(SEXP, SEXP, SEXP, SEXP, SEXP);
/* xrtg */
SEXP xtx_struct_ok(SEXP, SEXP, SEXP);
SEXP xtx_struct_scans(SEXP);
SEXP xtx_struct_info(SEXP);
SEXP xtx_gsum_fits(SEXP, SEXP);
SEXP xtx_dense_quad(SEXP, SEXP, SEXP);
/* 3fya */
SEXP xtx_contract_xty(SEXP, SEXP, SEXP);
SEXP xtx_contract_mult(SEXP, SEXP, SEXP);
SEXP xtx_contract_quad(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_contract_quad_sparse(SEXP);
SEXP xtx_min_nonzero(SEXP);
SEXP xtx_all_finite(SEXP);
SEXP xtx_col_norms(SEXP);
SEXP xtx_safe_scale(SEXP);
SEXP xtx_can_fold(SEXP, SEXP, SEXP);
SEXP xtx_safe_product(SEXP, SEXP);
SEXP xtx_response_split(SEXP);
SEXP xtx_response_restore(SEXP, SEXP);
SEXP xtx_codes_ok(SEXP, SEXP);
SEXP xtx_int_unique(SEXP);
SEXP xtx_str_unique(SEXP);
SEXP xtx_fe_gsum(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_fe_crosstabs(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_fe_struct_gsum(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_key_groups(SEXP);
SEXP xtx_c_key_match(SEXP, SEXP);
SEXP xtx_fe_nested(SEXP, SEXP, SEXP);
SEXP xtx_codes_valid(SEXP, SEXP, SEXP);
SEXP xtx_fe_lookup(SEXP, SEXP);
/* a2yq */
/* fused.c */
SEXP xtx_ifelse(SEXP, SEXP, SEXP);
enum { XTX_SLOT_NUMERIC, XTX_SLOT_SCAN, XTX_SLOT_DENSE, XTX_SLOT_SIZE };
/* Numeric scans keep two magnitude bounds and the signed range.
   An empty real vector records a nonfinite input. */
enum { XTX_SLOT_LO, XTX_SLOT_HI, XTX_SLOT_LOWER, XTX_SLOT_UPPER, XTX_SLOT_BOUNDS };
SEXP xtx_frame_slots(SEXP);
SEXP xtx_slot_ids(SEXP);
SEXP xtx_seal_vars(SEXP, SEXP, SEXP);
SEXP xtx_frame_vars(SEXP);
SEXP xtx_numeric_frame(SEXP);
SEXP xtx_layout(SEXP);
SEXP xtx_kernel_ok(SEXP);
SEXP xtx_layout_bytes(SEXP);
SEXP xtx_seal_layout(SEXP);
SEXP xtx_public_vars(SEXP);
int xtx_owned_frame(SEXP);
SEXP xtx_same_storage(SEXP, SEXP);
SEXP xtx_unwrap_vars(SEXP, SEXP, SEXP);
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
SEXP xtx_graph_names(void);
SEXP xtx_graph_plan(SEXP, SEXP);
SEXP xtx_new_layouts(void);
SEXP xtx_graph_dependencies(SEXP, SEXP, SEXP, SEXP);

/* Check the host vectors before passing a row program to the core. */
static inline int xtx_row_packet(SEXP designs, SEXP inputs, SEXP ops, SEXP results)
{
    return TYPEOF(designs) == VECSXP && XLENGTH(designs) && XLENGTH(designs) <= XTX_EXPR_MAX &&
        TYPEOF(inputs) == VECSXP && XLENGTH(inputs) <= XTX_EXPR_MAX &&
        isInteger(ops) && !isArray(ops) && XLENGTH(ops) && XLENGTH(ops) <= 3*XTX_EXPR_MAX && !(XLENGTH(ops)%3) &&
        isInteger(results) && !isArray(results) && XLENGTH(results) &&
        XLENGTH(results) <= XTX_RESULT_WORDS*XTX_EXPR_MAX && !(XLENGTH(results)%XTX_RESULT_WORDS);
}
SEXP xtx_repair_rows(SEXP);
SEXP xtx_group_values(SEXP, SEXP, SEXP);
SEXP xtx_core_defaults(void);
SEXP xtx_remote_cell_design(SEXP, SEXP, SEXP);
/* m6nd */
SEXP xtx_c_sql_quote(SEXP);
SEXP xtx_c_sql_translate(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_repeatable(SEXP);
SEXP xtx_c_sql_volatile(SEXP, SEXP, SEXP);
SEXP xtx_c_sql_vnames(SEXP, SEXP, SEXP);
SEXP xtx_c_sql_base(SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_scan(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xtx_c_sql_request(SEXP, SEXP);
SEXP xtx_c_sql_predict(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);


SEXP xtx_c_sql_text(SEXP, SEXP);
SEXP xtx_c_sql_colsums_ex(SEXP, SEXP);

#endif
