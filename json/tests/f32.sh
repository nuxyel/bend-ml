#!/usr/bin/env bash
# f32's test: f32.py writes 2,038 numbers (the SmolLM2 configs' floats, 2,000 random ones on the exact path, a few off
# it and at the edges), f32.bend reads them with bend-ml-json and prints each one's F32 bits, f32.py prints the exact
# rational rounding of each; the two must be the same, line for line.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
export BEND_NO_TELEMETRY=1
BEND=${BEND:-bend}
(cd "$here" && python3 -I f32.py --gen "$T/nums.json")
sed "s|\"FILE\"|\"$T/nums.json\"|" "$here/f32.bend" > "$here/.one.bend"
"$BEND" "$here/.one.bend" -o "$T/f32" > "$T/build.log" 2>&1 || { echo "build failed"; tail -5 "$T/build.log"; rm -f "$here/.one.bend"; exit 1; }
rm -f "$here/.one.bend"
"$T/f32" +RTS --threads 1 -RTS > "$T/bend.txt"
python3 -I "$here/f32.py" "$T/nums.json" > "$T/py.txt"
if cmp -s "$T/bend.txt" "$T/py.txt"; then echo "ok   f32: $(wc -l < "$T/py.txt") numbers, $(grep -c no "$T/py.txt") off the exact path"
else echo "DIFF f32"; cmp "$T/bend.txt" "$T/py.txt"; exit 1; fi
