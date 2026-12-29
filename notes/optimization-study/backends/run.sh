set -euo pipefail
unset PGHOST PGHOSTADDR PGPORT PGDATABASE PGUSER PGSERVICE
cd "$(dirname "$0")"
python=${PYTHON:-python3}
pgbin=${PGBIN:-}
unset XTX_BENCH_SOCKET
if [ -n "$pgbin" ] && [ -x "$pgbin/pg_ctl" ]; then
 export PATH="$pgbin:$PATH"
 mkdir -p -m700 pg
 if [ ! -e pg/db/PG_VERSION ]; then
    initdb -D pg/db --auth-local=trust --auth-host=reject --no-locale --encoding=UTF8 --no-sync >pg/init.log
 fi
 pg_ctl -D pg/db -o "-k $PWD/pg -h ''" -l "$PWD/pg/server.log" start
 trap 'pg_ctl -D pg/db -m fast stop' EXIT
 export XTX_BENCH_SOCKET="$PWD/pg"
fi
"$python" -u plan.py | tee "${OUTPUT:-timings.txt}"
