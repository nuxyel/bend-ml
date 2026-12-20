"""The canonical text of a JSON document, as bend-ml-json's show prints it: minified, keys in the document's order
(repeats kept), strings escaped as json.dumps(ensure_ascii=False) escapes them, numbers as they are written.

  python3 -I canon.py <file.json>
"""
import json, sys


class Num(str):
    pass


class Obj(list):
    pass


def dump(v, out):
    if isinstance(v, Num):
        out.append(str(v))
    elif v is True:
        out.append("true")
    elif v is False:
        out.append("false")
    elif v is None:
        out.append("null")
    elif isinstance(v, str):
        out.append(json.dumps(v, ensure_ascii=False))
    elif isinstance(v, Obj):
        out.append("{")
        for i, (k, x) in enumerate(v):
            if i:
                out.append(",")
            out.append(json.dumps(k, ensure_ascii=False))
            out.append(":")
            dump(x, out)
        out.append("}")
    else:
        out.append("[")
        for i, x in enumerate(v):
            if i:
                out.append(",")
            dump(x, out)
        out.append("]")


def main():
    text = open(sys.argv[1], encoding="utf-8").read()
    v = json.loads(text, object_pairs_hook=Obj, parse_float=Num, parse_int=Num, parse_constant=Num)
    out = []
    dump(v, out)
    sys.stdout.write("".join(out) + "\n")


main()
