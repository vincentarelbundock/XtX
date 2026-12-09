project('xtx', 'c',
  version: '0.0.1',
  default_options: ['c_std=c99', 'buildtype=release', 'b_ndebug=if-release'])

py = import('python').find_installation(pure: false)
numpy_inc = run_command(py, ['-c', 'import numpy; print(numpy.get_include())'], check: true).stdout().strip()
openmp = dependency('openmp', required: false)

# The shared C core: src/xtx/core is a copy of c/ at the root of the
# repository (`make sync` there), so that the sdist builds on its own.
py.extension_module('_core',
  ['src/xtx/_core.c', 'src/xtx/core/structured.c', 'src/xtx/core/gsum.c'],
  include_directories: include_directories(numpy_inc, 'src/xtx'),
  dependencies: [openmp],
  install: true,
  subdir: 'xtx')

py.install_sources(
  ['src/xtx/__init__.py', 'src/xtx/_design.py', 'src/xtx/_formulaic.py', 'src/xtx/_ops.py'],
  subdir: 'xtx')
