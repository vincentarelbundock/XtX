project('XtX', 'c',
  meson_version: '>=1.4',
  version: '0.0.1',
  default_options: ['c_std=c99', 'buildtype=release', 'b_ndebug=if-release'])

py = import('python').find_installation(pure: false)
numpy = dependency('numpy')
cc = meson.get_compiler('c')
openmp = dependency('openmp', required: get_option('openmp'))
# MSVC's default OpenMP (/openmp, version 2.0) rejects C99 loop declarations
# in `omp for` (C3015); its LLVM runtime (/openmp:llvm, OpenMP 3.1) accepts them.
if cc.get_id() == 'msvc' and openmp.found()
  openmp = declare_dependency(compile_args: ['/openmp:llvm'], link_args: ['/openmp:llvm'])
endif
# No fused multiply-add contraction: the core's results are R's bit for bit
# (MSVC does not contract by default and has no such flag).
add_project_arguments(cc.get_supported_arguments('-ffp-contract=off'), language: 'c')

# The shared C core: src/XtX/core is a copy of c/ at the root of the
# repository (`make sync` there), so that the sdist builds on its own.
py.extension_module('_core',
  ['src/XtX/_core.c', 'src/XtX/core/structured.c', 'src/XtX/core/gsum.c',
   'src/XtX/core/contract.c', 'src/XtX/core/rows.c', 'src/XtX/core/groups.c', 'src/XtX/core/chol.c',
   'src/XtX/core/assemble.c', 'src/XtX/core/sql.c'],
  include_directories: include_directories('src/XtX'),
  dependencies: [py.dependency(), numpy, openmp],
  install: true,
  subdir: 'XtX')

py.install_sources(
  ['src/XtX/__init__.py', 'src/XtX/_algebra.py', 'src/XtX/_design.py', 'src/XtX/_diagonals.py', 'src/XtX/_formulaic.py', 'src/XtX/_groups.py', 'src/XtX/_ops.py', 'src/XtX/_qr.py', 'src/XtX/_remote.py', 'src/XtX/_remote_columns.py', 'src/XtX/_remote_compress.py', 'src/XtX/_remote_groups.py', 'src/XtX/_remote_scaled.py', 'src/XtX/_remote_source.py', 'src/XtX/_rowgroups.py', 'src/XtX/_rows.py'],
  subdir: 'XtX')
