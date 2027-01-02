from pathlib import Path
from shutil import copytree, copyfile, ignore_patterns
for name in ('noTiles','noCross'):
    copytree('after',name,ignore=ignore_patterns('.git'))
    root=Path(name)/'c/src'
    if name=='noCross':
        copyfile('before/c/src/tiles.c',root/'tiles.c')
    else:
        file=root/'reduce.c'
        old=Path('before/c/src/reduce.c').read_text()
        new=file.read_text()
        marker='typedef struct {\n    double metadata;'
        file.write_text(new[:new.index('static void product_tile(')] +
                        old[old.index('static void rectangle_tiles('):old.index(marker)] +
                        new[new.index(marker):])
