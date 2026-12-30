cd $W/proto; set -- $($S/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["include"], sysconfig.get_config_var("EXT_SUFFIX"))')
gcc -std=gnu99 -O2 -g -Wall -Wextra $SAN -shared -fPIC -I$W/repo/c/include -I$1 plan.c sched.c planpy.c -o _xtxplan$2
cp plan.c plan.h sched.c planr.c $W/repo/c/include/xtx_core.h rbuild/ && (cd rbuild && rm -f *.o && PKG_CFLAGS="-I. -Wall -Wextra" R CMD SHLIB -o planr.so plan.c sched.c planr.c 2>&1 | grep -i "error\|warning")
