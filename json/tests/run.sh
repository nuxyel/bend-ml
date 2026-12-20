#!/usr/bin/env bash
# Each JSON file given: show.bend built for it, its output against canon.py's. Prints ok or the first difference.
#   json/tests/run.sh file.json ...
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
export BEND_NO_TELEMETRY=1
BEND=${BEND:-bend}
fail=0
for f in "$@"; do
  a=$(cd "$(dirname "$f")" && pwd)/$(basename "$f")
  sed "s|\"FILE\"|\"$a\"|" "$here/show.bend" > "$here/.show_one.bend"
  "$BEND" "$here/.show_one.bend" -o "$T/show" > "$T/build.log" 2>&1 || { echo "build failed"; tail -5 "$T/build.log"; rm -f "$here/.show_one.bend"; exit 1; }
  rm -f "$here/.show_one.bend"
  "$T/show" +RTS --threads 1 -RTS > "$T/bend.txt"
  python3 -I "$here/canon.py" "$a" > "$T/py.txt"
  if cmp -s "$T/bend.txt" "$T/py.txt"; then echo "ok   $f ($(wc -c < "$T/py.txt") bytes)"
  else echo "DIFF $f"; cmp "$T/bend.txt" "$T/py.txt" | head -1; fail=1; fi
done
exit $fail
