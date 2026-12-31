from pathlib import Path
for variant in ['base','test']:
 f=Path(variant+'/python/src/XtX/_core.c')
 s=f.read_text().replace('    struct arena_block *prev;','    struct arena_block *prev;\n    size_t bytes;')
 s=s.replace('static XTX_TLS arena_block *arena_head', '__attribute__((visibility("default"))) size_t xtx_probe_peak;\nstatic size_t live;\nstatic XTX_TLS arena_block *arena_head')
 s=s.replace('arena_head = b->prev;', 'live -= b->bytes;\n        arena_head = b->prev;').replace('b->prev = arena_head;', '''b->bytes = bytes;
    live += bytes;
    if (live > xtx_probe_peak) xtx_probe_peak = live;
    b->prev = arena_head;''')
 f.write_text(s)
