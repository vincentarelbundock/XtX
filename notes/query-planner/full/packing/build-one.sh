set -eu
name=$1
cp -a "$2" "$name"
cp "$name"/c/src/*.c "$name"/c/include/*.h "$name/python/src/XtX/core/"
sed "s/for variant in \['base','test'\]:/for variant in ['$name']:/" instrument.py | python
meson setup "obj-$name" "$name/python" --buildtype=release >"$name.log"
meson compile -C "obj-$name" -j4 >>"$name.log"
cp "obj-$name"/_core*.so "$name/python/src/XtX/"
