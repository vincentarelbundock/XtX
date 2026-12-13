#!/bin/sh
# OpenMP for Apple's clang, which has no OpenMP runtime: the one R uses on
# macOS (https://mac.r-project.org/openmp, as r/configure does), universal
# (arm64 and x86_64) and for macOS 11 and later. For the Python wheels
# (python/pyproject.toml, [tool.cibuildwheel.macos]) and python.yml.
#
# The runtime goes to /usr/local, its install name, where delocate finds it
# to bundle it into the wheels. meson looks for Homebrew's libomp only
# (mesonbuild/compilers/mixins/apple.py): when brew has none, in
# /opt/homebrew/opt/libomp (arm64) or /usr/local/opt/libomp (x86_64), so the
# runtime is linked there too. Homebrew's own libomp is not used: it is
# built for the runner's macOS, newer than the wheels' minimum.
set -eu

v=19.1.5
f="openmp-${v}-darwin20-Release.tar.gz"
sha=b5cb9ea68b217f165f84e0d1aef115b11524ba5513c14517da52fc40e61ef4ea

if brew --prefix --installed libomp > /dev/null 2>&1; then
  echo "Homebrew's libomp is installed: meson would use it (brew uninstall libomp)" >&2
  exit 1
fi

tmp=$(mktemp -d)
curl -fsSL -o "${tmp}/${f}" "https://mac.r-project.org/openmp/${f}"
echo "${sha}  ${tmp}/${f}" | shasum -a 256 -c -
sudo tar -xzf "${tmp}/${f}" -C /
rm -rf "${tmp}"

if [ "$(uname -m)" = arm64 ]; then root=/opt/homebrew/opt/libomp; else root=/usr/local/opt/libomp; fi
sudo mkdir -p "${root}/lib" "${root}/include"
sudo ln -sf /usr/local/lib/libomp.dylib "${root}/lib/libomp.dylib"
for h in omp.h omp-tools.h ompt.h ompx.h; do
  sudo ln -sf "/usr/local/include/${h}" "${root}/include/${h}"
done
echo "libomp ${v} in /usr/local, linked from ${root}"
