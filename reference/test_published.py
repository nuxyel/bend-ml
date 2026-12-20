"""Imports every package from BendHub, at the version listed in the README, in a clean folder,
applies one proved law from each and runs a small computation. It catches a missing,
broken or mismatched publication.
"""
import os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEND = os.environ.get("BEND_BIN") or os.path.expanduser("~/.bend/bin/bend")
ENV = dict(os.environ, BEND_NO_TELEMETRY="1")

README = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
VERS = dict(re.findall(r"\[`(bend-ml-[a-z-]+)`\]\([a-z-]+\) \| (\d+\.\d+\.\d+\.\d+) \|", README))
NEED = ["bend-ml-nat-lemmas", "bend-ml-bpe-tokenizer", "bend-ml-tensor", "bend-ml-tensor-array", "bend-ml-autograd"]

PROGRAM = """import Base
import {nl}/main.bend as NL
import {bpe}/main.bend as BPE
import {t}/main.bend as T
import {ta}/main.bend as TA
import {ag}/main.bend as AG

# a law from each package, applied to symbolic arguments (type-checked against the statement)
def law_nat(a: Nat, +b: Nat) -> {{Nat.add(a, b) == Nat.add(b, a) : Nat}}:
  NL.add_comm(a, b)

def law_nat4(+a: Nat, +b: Nat, +c: Nat, +d: Nat) -> {{Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}}:
  NL.add4(a, b, c, d)

def law_bpe(+n: Nat, +corpus: List<&2, Nat>, +bs: List<&2, Nat>) -> {{BPE.decode(BPE.train(n, 0n, BPE.lift(corpus)), BPE.encode(BPE.train(n, 0n, BPE.lift(corpus)), BPE.lift(bs))) == bs : List<&2, Nat>}}:
  BPE.roundtrip_trained(n, corpus, bs)

def law_tensor(+r: Nat, +c: Nat) -> {{Nat.mul(r, c) == Nat.mul(c, r) : Nat}}:
  T.reshape_swap(r, c)

def law_bands(+n: Nat) -> {{n == Nat.add(TA.half(n), Nat.sub(n, TA.half(n))) : Nat}}:
  TA.half_cover(n)

def law_band(-r: Nat, +c: Nat, +rows: Nat, x: Array<F32>, w: Array<F32>) -> {{TA.bl_len(r, c, TA.bv_gemm(r, c, rows, rows, x, w)) == rows : Nat}}:
  TA.band_len(r, c, rows, x, w)

def law_tolist(+r: Nat, +c: Nat, m: TA.Mat<r, c>) -> {{TA.ML.len(r, c, TA.Mat.to_list(r, c, m)) == Nat.mul(r, c) : Nat}}:
  TA.to_list_len(r, c, m)

# 0.1.19.0's laws about Base's Array: a write keeps the size, and a read at the written index sees it
def law_set_size(a: Array<F32>, +i: U32, +v: F32) -> {{TA.ASet.sz(F32, Array.set(F32, a, i, v)) == TA.ASet.sz(F32, a) : U32}}:
  TA.size_set(F32, a, i, v)

def law_get_set(a: Array<F32>, +i: U32, +v: F32) -> {{Pair.snd(Array<F32>, F32, Array.get(F32, Array.set(F32, a, i, v), i)) == v : F32}}:
  TA.get_after_set(F32, a, i, v)

def law_ad(+e: AG.NE, +x: Nat) -> {{AG.nbwd(e, x, 1n) == AG.nfwd(e, x) : Nat}}:
  AG.reverse_eq_forward(e, x)

# a small computation per package; the shape errors are caught by the types
def prod() -> TA.MMul<2n, 3n, 4n>:
  TA.Mat.matmul(2n, 3n, 4n, 0n, TA.Mat.fill(2n, 3n, 2.0), TA.Mat.fill(3n, 4n, 3.0))

def len_of(-r: Nat, -c: Nat, x: TA.ML<r, c>) -> Nat:
  match x:
    case TA.ML{{m, l}}:
      List.length(&2, F32, l)

def after(x: TA.MMul<2n, 3n, 4n>) -> Nat:
  match x:
    case TA.MMul{{a, b, c}}:
      len_of(2n, 4n, TA.Mat.to_list(2n, 4n, c))

# 6 x 3 in 2^2 bands, times a vector of 3 numbers: 6 numbers
def bands_len(x: TA.BV<6n, 3n>) -> Nat:
  match x:
    case TA.BV{{b, y}}:
      len_of(1n, 6n, TA.Mat.to_list(1n, 6n, y))

# 0 x 5: no numbers, the empty list (0.1.18.0; 0.1.17.0 gave one number and the total 15n)
def main() -> Nat:
  Nat.add(Nat.add(after(prod()), bands_len(TA.Bands.matvec(6n, 3n, TA.Bands.zeros(2n, 6n, 3n), TA.Mat.fill(1n, 3n, 1.0)))), len_of(0n, 5n, TA.Mat.to_list(0n, 5n, TA.Mat.fill(0n, 5n, 1.0))))
"""


# bend-ml-binary-read is foreign code (no laws): read 1.0 and -2.5 back from a file, as F32 and then as BF16 at byte 8
# (0.2.0.0's read_bf16_at), on the JS and the C lane
READ = """import Base
import {br}/main.bend as R

def show3(r: Array<F32> & F32) -> String:
  match r:
    case Tuple{{a, x}}:
      F32.show(x)

def show2(r: Array<F32> & F32) -> String:
  match r:
    case Tuple{{a, x}}:
      F32.show(x) ++ " " ++ show3(Array.get(F32, a, 1))

def show(p: File & (Array<F32> & Result<&1, &1, U32 & String, U32>)) -> IO(Unit):
  match p:
    case Tuple{{f, Tuple{{a, r}}}}:
      do IO<Unit>:
        +n : U32 <- IO.pass(U32, r)
        File.close(f)
        IO.print(U32.show(n) ++ " " ++ show2(Array.get(F32, a, 0)))

def main() -> IO(Unit):
  do IO<Unit>:
    f : File <- IO.try(File, File.open("w.bin", "r"))
    p : File & (Array<F32> & Result<&1, &1, U32 & String, U32>) <- R.read_f32(f, 0, 2, Array.new(F32, 1n, 0.0))
    show(p)
    g : File <- IO.try(File, File.open("w.bin", "r"))
    q : File & (Array<F32> & Result<&1, &1, U32 & String, U32>) <- R.read_bf16_at(g, 0, 8, 2, Array.new(F32, 1n, 0.0))
    show(q)
"""


def check_read():
    br = f"bend-ml-binary-read@{VERS['bend-ml-binary-read']}"
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "w.bin"), "wb").write(bytes([0, 0, 128, 63, 0, 0, 32, 192, 128, 63, 32, 192]))
        f = os.path.join(d, "read.bend")
        open(f, "w").write(READ.format(br=br))
        js = subprocess.run([BEND, f], capture_output=True, text=True, env=ENV, cwd=d)
        cc = subprocess.run([BEND, f, "-o", os.path.join(d, "read")], capture_output=True, text=True, env=ENV, cwd=d)
        c = subprocess.run([os.path.join(d, "read")], capture_output=True, text=True, cwd=d) if cc.returncode == 0 else cc
    outs = [js.stdout.strip(), c.stdout.strip()]
    ok = outs == ["8 1 -2.5\n2 1 -2.5"] * 2  # read_f32 answers bytes, read_bf16_at whole numbers
    print(("ok   " if ok else "ERROR ") + f"published {br.replace('bend-ml-', '')} on the JS and C lanes")
    if not ok:
        print(outs, (js.stderr + c.stderr)[:800])
    return ok


# the tensor-array version a published package imports (its Mat types are that version's), read from the published
# source in Bend's package store (~/.bend/lib, names/<pkg>@<ver> holds the hash of its folder) after an import fetches
# it, so a newer local version on another tensor-array does not change what is checked; the local source if the store
# has no copy
LIB = os.path.expanduser("~/.bend/lib")

def ta_of(pkg):
    ver = f"{pkg}@{VERS[pkg]}"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "fetch.bend")
        open(f, "w").write(f'import Base\nimport {ver}/main.bend as P\n\ndef main() -> IO(Unit):\n  IO.print("")\n')
        subprocess.run([BEND, f], capture_output=True, text=True, env=ENV, cwd=d)
    try:
        h = open(os.path.join(LIB, "names", ver), encoding="utf-8").read().strip()
        src = open(os.path.join(LIB, h, "main.bend"), encoding="utf-8").read()
    except OSError:
        src = open(os.path.join(ROOT, pkg.replace("bend-ml-", ""), "main.bend"), encoding="utf-8").read()
    return re.search(r"import (bend-ml-tensor-array@[0-9.]+)/main.bend", src).group(1)


# bend-ml-tensor-fork is outside the proofs (no laws): a product at split_depth's threshold split in 4 blocks against tensor-array's in one,
# par1 over 4 blocks against one loop, and softmax_ce (0.1.6.0) with its rows in 4 blocks against tensor-array's (the loss and
# the gradient's sum), on the C lane at 4 threads
FORK = """import Base
import {ta}/main.bend as TA
import {tf}/main.bend as TF

def c_of(r: TA.MMul<128n, 512n, 128n>) -> Array<F32>:
  match r:
    case TA.MMul{{a, b, TA.Mat{{c}}}}:
      c

def sum(k: Nat, +i: U32, acc: F32, r: Array<F32> & F32) -> F32:
  match k r:
    case 0n Tuple{{a, x}}:
      acc
    case 1n+q Tuple{{a, +x}}:
      sum(q, (i + 1 : U32), (acc + x : F32), Array.get(F32, a, (i + 1 : U32)))

def tot(+n: Nat, a: Array<F32>) -> F32:
  sum(n, 0, 0.0, Array.get(F32, a, 0))

def dbl(k: Nat, +i: U32, a: Array<F32>) -> Array<F32>:
  match k:
    case 0n:
      a
    case 1n+q:
      dbl(q, (i + 1 : U32), Array.set(F32, a, i, U32.to_f32(i)))

def leaf(+e: Unit, +i0: U32, +k: Nat, a: Array<F32>) -> Array<F32>:
  dbl(k, i0, a)

# 64 x 1000 logits z[i] = i mod 997 / 100, labels i mod 10
def ramp(k: Nat, +i: U32, a: Array<F32>) -> Array<F32>:
  match k:
    case 0n:
      a
    case 1n+q:
      ramp(q, (i + 1 : U32), Array.set(F32, a, i, (U32.to_f32((i % 997 : U32)) / 100.0 : F32)))

def labs(k: Nat, +i: Nat) -> List<&2, Nat>:
  match k:
    case 0n:
      []
    case 1n+q:
      Nat.mod(i, 10n) <> labs(q, (i + 1n : Nat))

def logits() -> TA.Mat<64n, 1000n>:
  TA.Mat{{ramp(64000n, 0, Array.new(F32, TA.cap_depth(64000n), 0.0))}}

def ce(r: TA.MCE<64n, 1000n>) -> String:
  match r:
    case TA.MCE{{l, TA.Mat{{g}}}}:
      F32.show(l) ++ "/" ++ F32.show(tot(64000n, g))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(F32.show(tot(16384n, c_of(TF.matmul(128n, 512n, 128n, 2n, TA.Mat.fill(128n, 512n, 0.5), TA.Mat.fill(512n, 128n, 3.0))))) ++ " " ++ F32.show(tot(16384n, c_of(TA.Mat.matmul(128n, 512n, 128n, 0n, TA.Mat.fill(128n, 512n, 0.5), TA.Mat.fill(512n, 128n, 3.0))))))
    IO.print(F32.show(tot(1000n, TF.par1(~Unit, ~F32, ~leaf, Unit{{}}, 2n, 1000n, Array.new(F32, 10n, 0.0)))) ++ " " ++ F32.show(tot(1000n, dbl(1000n, 0, Array.new(F32, 10n, 0.0)))))
    IO.print(ce(TF.softmax_ce(64n, 1000n, 2n, logits(), labs(64n, 0n))) ++ " " ++ ce(TA.Mat.softmax_ce(64n, 1000n, logits(), labs(64n, 0n))))
"""


def check_fork():
    tf = f"bend-ml-tensor-fork@{VERS['bend-ml-tensor-fork']}"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "fork.bend")
        open(f, "w").write(FORK.format(ta=ta_of("bend-ml-tensor-fork"), tf=tf))
        cc = subprocess.run([BEND, f, "-o", os.path.join(d, "fork")], capture_output=True, text=True, env=ENV, cwd=d)
        c = subprocess.run([os.path.join(d, "fork"), "+RTS", "--threads", "4", "-RTS"], capture_output=True, text=True, cwd=d) if cc.returncode == 0 else cc
    lines = [l.split() for l in c.stdout.strip().splitlines()]
    ok = len(lines) == 3 and all(len(l) == 2 and l[0] == l[1] for l in lines)
    print(("ok   " if ok else "ERROR ") + f"published {tf.replace('bend-ml-', '')}: a split product, par1 and softmax_ce give the one-block bits")
    if not ok:
        print(c.stdout[:400], (cc.stderr + c.stderr)[:800])
    return ok


# bend-ml-tensor-gpu is outside the proofs (no laws): an offset fill against its cell function, and its product (one
# bang) against tensor-array's, on the C lane's CPU threads (the test builds without CUDA); the GPU's bits are checked
# by tensor-gpu/tests/bits.bend and fill.bend in make check
GPU = """import Base
import {ta}/main.bend as TA
import {tg}/main.bend as TG

def c_of(r: TA.MMul<128n, 512n, 128n>) -> Array<F32>:
  match r:
    case TA.MMul{{a, b, TA.Mat{{c}}}}:
      c

def sum(k: Nat, +i: U32, acc: F32, r: Array<F32> & F32) -> F32:
  match k r:
    case 0n Tuple{{a, x}}:
      acc
    case 1n+q Tuple{{a, +x}}:
      sum(q, (i + 1 : U32), (acc + x : F32), Array.get(F32, a, (i + 1 : U32)))

def tot(+n: Nat, a: Array<F32>) -> F32:
  sum(n, 0, 0.0, Array.get(F32, a, 0))

# 1,000 Gaussians of counter 7 from cell 37 (an odd offset: the first is a sine half), as one fill and cell by cell
def gsum(k: Nat, +s: U32, +i: U32, acc: F32) -> F32:
  match k:
    case 0n:
      acc
    case 1n+q:
      gsum(q, s, (i + 1 : U32), (acc + TG.rng_gauss(s, i) : F32))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(F32.show(tot(1000n, TG.fill_gauss_at(7, 37, 1000n, 10n))) ++ " " ++ F32.show(gsum(1000n, 7, 37, 0.0)))
    IO.print(F32.show(tot(16384n, c_of(TG.matmul(128n, 512n, 128n, 0n, TA.Mat.fill(128n, 512n, 0.5), TA.Mat.fill(512n, 128n, 3.0))))) ++ " " ++ F32.show(tot(16384n, c_of(TA.Mat.matmul(128n, 512n, 128n, 0n, TA.Mat.fill(128n, 512n, 0.5), TA.Mat.fill(512n, 128n, 3.0))))))
"""


def check_gpu():
    tg = f"bend-ml-tensor-gpu@{VERS['bend-ml-tensor-gpu']}"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "gpu.bend")
        open(f, "w").write(GPU.format(ta=ta_of("bend-ml-tensor-gpu"), tg=tg))
        cc = subprocess.run([BEND, f, "-o", os.path.join(d, "gpu")], capture_output=True, text=True, env=ENV, cwd=d)
        c = subprocess.run([os.path.join(d, "gpu"), "+RTS", "--threads", "4", "-RTS"], capture_output=True, text=True, cwd=d) if cc.returncode == 0 else cc
    lines = [l.split() for l in c.stdout.strip().splitlines()]
    ok = len(lines) == 2 and all(len(l) == 2 and l[0] == l[1] for l in lines)
    print(("ok   " if ok else "ERROR ") + f"published {tg.replace('bend-ml-', '')}: an offset fill gives its cells' words, its product tensor-array's bits")
    if not ok:
        print(c.stdout[:400], (cc.stderr + c.stderr)[:800])
    return ok


# bend-ml-json has no laws: a small document read back to its canonical text, a field and a number's F32 bits, on the JS
# and the C lane
JSON = """import Base
import {js}/main.bend as J

def bits(r: J.F32R) -> String:
  match r:
    case J.F32R{{x, True{{}}}}: U32.show(F32.bits(x))
    case J.F32R{{x, False{{}}}}: "no"

def main() -> IO(Unit):
  do IO<Unit>:
    +d : J.Json = J.parse("{{\\"a\\": [1, 1e-05, \\"\\\\u00e9\\"], \\"b\\": null}}")
    IO.print(J.show(d))
    IO.print(bits(J.f32(J.at(J.get(d, "a"), 1n))))
"""


def check_json():
    js = f"bend-ml-json@{VERS['bend-ml-json']}"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "json.bend")
        open(f, "w").write(JSON.format(js=js))
        a = subprocess.run([BEND, f], capture_output=True, text=True, env=ENV, cwd=d)
        cc = subprocess.run([BEND, f, "-o", os.path.join(d, "json")], capture_output=True, text=True, env=ENV, cwd=d)
        c = subprocess.run([os.path.join(d, "json")], capture_output=True, text=True, cwd=d) if cc.returncode == 0 else cc
    want = '{"a":[1,1e-05,"\u00e9"],"b":null}\n925353388'  # the escape read as \u00e9 and shown as it is; 1e-05's F32 bits
    outs = [a.stdout.strip(), c.stdout.strip()]
    ok = outs == [want] * 2
    print(("ok   " if ok else "ERROR ") + f"published {js.replace('bend-ml-', '')} on the JS and C lanes")
    if not ok:
        print(outs, (a.stderr + c.stderr)[:800])
    return ok


def main():
    missing = [p for p in NEED + ["bend-ml-binary-read", "bend-ml-tensor-fork", "bend-ml-tensor-gpu", "bend-ml-json"] if p not in VERS]
    if missing:
        sys.exit(f"ERROR: version missing from the README table: {missing}")
    src = PROGRAM.format(nl=f"bend-ml-nat-lemmas@{VERS['bend-ml-nat-lemmas']}",
                         bpe=f"bend-ml-bpe-tokenizer@{VERS['bend-ml-bpe-tokenizer']}",
                         t=f"bend-ml-tensor@{VERS['bend-ml-tensor']}",
                         ta=f"bend-ml-tensor-array@{VERS['bend-ml-tensor-array']}",
                         ag=f"bend-ml-autograd@{VERS['bend-ml-autograd']}")
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "published.bend")
        open(f, "w").write(src)
        r = subprocess.run([BEND, f], capture_output=True, text=True, env=ENV, cwd=d)
    out = (r.stdout + r.stderr).strip()
    ok = r.returncode == 0 and out == "14n"
    print(("ok   " if ok else "ERROR ") + "published packages " + ", ".join(f"{k.replace('bend-ml-', '')}@{v}" for k, v in VERS.items() if k in NEED))
    if not ok:
        print(out[:800])
    ok = check_read() and ok
    ok = check_fork() and ok
    ok = check_gpu() and ok
    ok = check_json() and ok
    sys.exit(0 if ok else 1)


main()
