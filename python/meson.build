project('XtX', 'c',
  meson_version: '>=1.4',
  version: '0.0.6.dev0',
  default_options: ['c_std=c99', 'buildtype=release', 'b_ndebug=if-release'])

py = import('python').find_installation(pure: false)
numpy = dependency('numpy')
openmp = dependency('openmp', required: get_option('openmp'))
# dlopen() and dlsym(): in a library of their own before glibc 2.34
dl = dependency('dl', required: false)
# Without contraction control the core explicitly rounds each product
# before adding it to a compensated sum.
if meson.get_compiler('c').has_argument('-ffp-contract=off')
  add_project_arguments('-ffp-contract=off', '-DXTX_NO_CONTRACTION=1', language: 'c')
endif

# The shared C core: src/XtX/core is a copy of c/ at the root of the
# repository (`make sync` there), so that the sdist builds on its own.
py.extension_module('_core',
  ['src/XtX/_core.c', 'src/XtX/core/tiles.c', 'src/XtX/core/reduce.c', 'src/XtX/core/blocks.c', 'src/XtX/core/exact.c', 'src/XtX/core/cells.c', 'src/XtX/core/structured.c',
   'src/XtX/core/contract.c', 'src/XtX/core/rows.c', 'src/XtX/core/groups.c', 'src/XtX/core/keys.c', 'src/XtX/core/chol.c',
   'src/XtX/core/assemble.c', 'src/XtX/core/sql.c', 'src/XtX/core/sqltext.c',
   'src/XtX/core/dialect.c', 'src/XtX/core/plan.c'],
  include_directories: include_directories('src/XtX'),
  dependencies: [py.dependency(), numpy, openmp, dl],
  install: true,
  subdir: 'XtX')

py.install_sources(
  ['src/XtX/__init__.py', 'src/XtX/_algebra.py', 'src/XtX/_blocks.py', 'src/XtX/_cells.py', 'src/XtX/_structure.py', 'src/XtX/_design.py', 'src/XtX/_statistics.py', 'src/XtX/_diagonals.py', 'src/XtX/_formulaic.py', 'src/XtX/_gram_operator.py', 'src/XtX/_numpy.py', 'src/XtX/_groups.py', 'src/XtX/_ops.py', 'src/XtX/_optional.py', 'src/XtX/_options.py', 'src/XtX/_pandas.py', 'src/XtX/_plan.py', 'src/XtX/_prepared.py', 'src/XtX/_storage.py', 'src/XtX/_qr.py', 'src/XtX/_qr_remote.py', 'src/XtX/_reduce.py', 'src/XtX/_remote.py', 'src/XtX/_remote_columns.py', 'src/XtX/_remote_dialects.py', 'src/XtX/_remote_groups.py', 'src/XtX/_remote_scaled.py', 'src/XtX/_remote_source.py', 'src/XtX/_row_sql.py', 'src/XtX/_rows.py', 'src/XtX/_sweep.py', 'src/XtX/py.typed'],
  subdir: 'XtX')
