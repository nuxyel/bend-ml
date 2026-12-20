"""The reference for f32.bend: each number of a JSON array (FILE) rounded to the nearest F32 from its exact value
(ties to even), and "no" where bend-ml-json's f32 says it is off the exact path (m >= 2^24 or |e| > 10 after its
normalization), so that both lines must agree.

  python3 -I f32.py <numbers.json>          # the expected lines
  python3 -I f32.py --gen <out.json>        # writes the test set: the six configs' floats, random fast-path numbers
                                            # and numbers off the path
"""
import json, random, struct, sys
from fractions import Fraction


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_of_bits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def nearest_f32(q):
    """the F32 nearest to the rational q, ties to even, by exact comparison with the neighbours of a first guess"""
    if q == 0:
        return 0
    neg = q < 0
    a = abs(q)
    g = bits(float(a))  # float(Fraction) is correctly rounded to double; its F32 is within one ulp of the answer
    best = None
    for b in range(max(g - 2, 0), g + 3):
        v = Fraction(f32_of_bits(b))
        d = abs(v - a)
        if best is None or d < best[0] or (d == best[0] and b % 2 == 0):
            best = (d, b)
    return best[1] | (0x80000000 if neg else 0)


def normal(text):
    """m and e as f32's normalization leaves them: trailing zeros against a negative e, a positive e into m"""
    t = text.lower()
    neg = t.startswith("-")
    t = t.lstrip("-")
    man, _, ex = t.partition("e")
    ip, _, fp = man.partition(".")
    m = int(ip + fp)
    e = (int(ex) if ex else 0) - len(fp)
    while e < 0 and m > 0 and m % 10 == 0 and len(str(m)) > 0:
        m //= 10; e += 1
    while e > 0 and m * 10 < 2**24:
        m *= 10; e -= 1
    return neg, m, e


def expected(text):
    neg, m, e = normal(text)
    if not (m < 2**24 and -10 <= e <= 10):
        return "no"
    b = nearest_f32(Fraction(text))
    return str(b | 0x80000000 if neg and b == 0 else b)  # -0 is the negative zero


def gen(path):
    xs = []
    for model in ["smollm2-135m", "smollm2-360m", "smollm2-1.7b"]:
        for suffix in ["", "-instruct"]:
            try:
                c = json.load(open(f"../../../llama.bend/data/{model}{suffix}/hf/config.json"),
                              parse_float=lambda t: ("float", t))
            except FileNotFoundError:
                continue
            xs += [v[1] for v in c.values() if isinstance(v, tuple)]
    rnd = random.Random(7)
    for _ in range(2000):
        m = rnd.randrange(0, 2**24)
        e = rnd.randrange(-10, 11)
        s = str(m)
        if e < 0 and rnd.random() < 0.5 and len(s) > -e:
            xs.append(("-" if rnd.random() < 0.3 else "") + s[:e] + "." + s[e:])
        else:
            xs.append(("-" if rnd.random() < 0.3 else "") + s + "e" + str(e))
    xs += ["0", "-0", "0.0", "1", "100000.0", "10000.0", "1e-05", "1e-6", "0.02", "3.4028235e38", "1.17549435e-38",
           "123456789", "16777216", "16777217", "1e11", "1e-11", "0.1", "2.5E+3", "7e10", "8e-10"]
    open(path, "w").write("[" + ",".join(xs) + "]")  # the numbers as JSON numbers, unquoted


if sys.argv[1] == "--gen":
    gen(sys.argv[2])
else:
    xs = json.loads(open(sys.argv[1]).read(), parse_float=str, parse_int=str)
    print("\n".join(expected(x) for x in xs))
