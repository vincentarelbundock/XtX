/*
 *  xtx: the term structure of a plain design (core/xtx_core.h), built
 *  from the set-up list of R (structured.c), shared with the fixed-effect
 *  kernels (fe.c).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */
#ifndef XTX_STRUCTURED_H
#define XTX_STRUCTURED_H
#include <Rinternals.h>
#include "xtx_core.h"

/* Protect the returned variables for as long as S is in use. */
SEXP build_sctx(sctx *S, SEXP setup, SEXP vars);

#endif
