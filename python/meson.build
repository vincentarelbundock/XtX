project('XtX', 'c',
  meson_version: '>=1.4',
  version: '0.0.6.dev0',
  default_options: ['c_std=c99', 'buildtype=release', 'b_ndebug=if-release'])

py = import('python').find_installation(pure: false)
numpy = dependency('numpy')
openmp = dependency('openmp', required: get_option('openmp'))
# dlopen() and dlsym(): in a library of their own before glibc 2.34
dl = dependency('dl', required: false)
# No fused multiply-add contraction: the core's results are R's bit for bit
# (MSVC does not contract by default and has no such flag).
add_project_arguments(meson.get_compiler('c').get_supported_arguments('-ffp-contract=off'), language: 'c')

# The shared C core: src/XtX/core is a copy of c/ at the root of the
# repository (`make sync` there), so that the sdist builds on its own.
py.extension_module('_core',
  ['src/XtX/_core.c', 'src/XtX/core/tiles.c', 'src/XtX/core/cells.c', 'src/XtX/core/structured.c', 'src/XtX/core/gsum.c',
   'src/XtX/core/contract.c', 'src/XtX/core/rows.c', 'src/XtX/core/groups.c', 'src/XtX/core/keys.c', 'src/XtX/core/chol.c',
   'src/XtX/core/assemble.c', 'src/XtX/core/sql.c', 'src/XtX/core/sqltext.c',
   'src/XtX/core/dialect.c', 'src/XtX/core/fuse.c', 'src/XtX/core/plan.c', 'src/XtX/core/recipe.c'],
  include_directories: include_directories('src/XtX'),
  dependencies: [py.dependency(), numpy, openmp, dl],
  install: true,
  subdir: 'XtX')

py.install_sources(
  ['src/XtX/__init__.py', 'src/XtX/_algebra.py', 'src/XtX/_blocks.py', 'src/XtX/_structure.py', 'src/XtX/_design.py', 'src/XtX/_statistics.py', 'src/XtX/_group_transform.py', 'src/XtX/_diagonals.py', 'src/XtX/_formulaic.py', 'src/XtX/_fuse.py', 'src/XtX/_graph.py', 'src/XtX/_compressed_graph.py', 'src/XtX/_gram_operator.py', 'src/XtX/_numpy.py', 'src/XtX/_groups.py', 'src/XtX/_ops.py', 'src/XtX/_optional.py', 'src/XtX/_options.py', 'src/XtX/_pandas.py', 'src/XtX/_plan.py', 'src/XtX/_prepared.py', 'src/XtX/_qr.py', 'src/XtX/_qr_remote.py', 'src/XtX/_reduce.py', 'src/XtX/_remote.py', 'src/XtX/_remote_columns.py', 'src/XtX/_remote_dialects.py', 'src/XtX/_remote_groups.py', 'src/XtX/_remote_scaled.py', 'src/XtX/_remote_source.py', 'src/XtX/_rows.py', 'src/XtX/_sweep.py', 'src/XtX/_sparse.py', 'src/XtX/_cell_gram.py', 'src/XtX/_tiled.py', 'src/XtX/_explain.py', 'src/XtX/py.typed'],
  subdir: 'XtX')
