set -e
for pair in '4 main before final' '5 final before main' '6 before main final' '7 final main before'; do
    set -- $pair
    export ROUND=$1
    shift
    bash review/run.sh "$@"
done
