"""Runs every bend-ml verification. Exit code 0 = everything is fine.

  reference/.venv/bin/python reference/check_all.py          # quick (~30 s)
  reference/.venv/bin/python reference/check_all.py --full   # also GPT-2 and 50 MNIST batches (~1.5 min extra)
"""
import os, re, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, "reference/.venv/bin/python")
BEND = os.environ.get("BEND_BIN") or os.path.expanduser("~/.bend/bin/bend")
# BEND_BIN and BEND_PIN run the checks on another Bend (for example a newer release before a bump)
BEND_PIN = os.environ.get("BEND_PIN") or "2.0.40"
ENV = dict(os.environ, BEND_NO_TELEMETRY="1", PATH=os.path.expanduser("~/.elan/bin") + ":" + os.environ["PATH"])
FULL = "--full" in sys.argv
results = []


def run(name, cmd, ok_if=None, timeout=3600, extra_env=None):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=dict(ENV, **(extra_env or {})), timeout=timeout)
    out = r.stdout + r.stderr
    ok = (r.returncode == 0) if ok_if is None else ok_if(out, r.returncode)
    results.append(ok)
    print(f"{'ok  ' if ok else 'ERROR'} {name} ({time.time() - t0:.0f}s)")
    if not ok:
        print("     " + out.strip().replace("\n", "\n     ")[-600:])
    return out


def outside_proofs(o):
    """The defs a file has outside the proofs, as the checker lists them ("defs that depend on @unsafe: a, b")."""
    return [d for l in re.findall(r"^defs that depend on [^:]+: (.+)$", o, re.M) for d in l.split(", ")]


def check_toolchain():
    """Fail early, with a clear message, when the pinned toolchain is not the one in use."""
    bv = subprocess.run([BEND, "version"], capture_output=True, text=True, env=ENV).stdout.split()
    if not bv or bv[-1] != BEND_PIN:
        sys.exit(f"ERROR: bend {BEND_PIN} is required (found {' '.join(bv) or 'none'}); run scripts/setup.sh")
    lv = subprocess.run(["lean", "--version"], capture_output=True, text=True, env=ENV)
    if "version 4.34.0" not in lv.stdout:
        sys.exit(f"ERROR: lean 4.34.0 is required for --verdict (found {lv.stdout.strip() or 'none'}); run scripts/setup.sh")


def main():
    check_toolchain()
    # 0. every runtime option given to a Bend program sits between +RTS and -RTS (Bend 2.0.38 passes one written without
    # them to the program and runs on the default thread count, silently); the self-test shows the check tells them apart
    run("scripts/check_rts.py --self-test", [PY, "scripts/check_rts.py", "--self-test"])
    run("runtime options inside +RTS ... -RTS (scripts/check_rts.py)", [PY, "scripts/check_rts.py"])
    # 1. proofs: checker and audited kernel, in each package
    for pkg in ["nat-lemmas", "bpe", "tensor", "tensor-array", "autograd", "json"]:
        f = f"{pkg}/main.bend"
        run(f"{f}: ALL PROOFS CHECK", [BEND, f], lambda o, c: "ALL PROOFS CHECK" in o and "FAIL" not in o)
        run(f"{f} --verdict (kernel em Lean)", [BEND, f, "--verdict"], lambda o, c: o.strip().endswith("ALL PROOFS CHECK"))
        src = open(os.path.join(ROOT, f)).read()
        clean = not re.search(r"@unsafe|^\s*\?\w+|sorry", re.sub(r"#.*", "", src), re.M)
        results.append(clean)
        print(f"{'ok  ' if clean else 'ERROR'} {f}: no @unsafe or ?TODO")

    # 1b. binary-read: the one package with foreign code, kept to its six reads and out of the packages with laws
    read_defs = ["read_f32", "size64", "read_f32_at", "read_bf16_at", "read_f32_into", "read_bf16_into"]
    run("binary-read/main.bend: its foreign defs are the six reads", [BEND, "binary-read/main.bend"],
        lambda o, c: f"{len(read_defs)} defs rely on unsafe or foreign code" in o and outside_proofs(o) == read_defs)
    laws = [f"{p}/main.bend" for p in ["nat-lemmas", "bpe", "tensor", "tensor-array", "autograd"]]
    clean = not any("binary-read" in open(os.path.join(ROOT, f)).read() for f in laws)
    results.append(clean)
    print(f"{'ok  ' if clean else 'ERROR'} no package with laws imports binary-read")
    want = "".join(l[3:] for l in open(os.path.join(ROOT, "binary-read/tests/read_f32.bend")) if l.startswith("#| "))
    run("binary-read/tests/read_f32.bend on the JS lane", [BEND, "binary-read/tests/read_f32.bend"], lambda o, c: o.strip() == want.strip())
    with tempfile.TemporaryDirectory() as d:
        rf = os.path.join(d, "rf")
        run("compile binary-read/tests/read_f32.bend", [BEND, "binary-read/tests/read_f32.bend", "-o", rf])
        run("binary-read/tests/read_f32.bend on the C lane", [rf], lambda o, c: o.strip() == want.strip())
        ra = os.path.join(d, "ra")
        run("compile binary-read/tests/read_at.bend", [BEND, "binary-read/tests/read_at.bend", "-o", ra])
        run("binary-read: 64-bit offsets, BF16 and _into reads on the C lane", [PY, "binary-read/tests/test_read_at.py", ra],
            lambda o, c: c == 0 and o.strip().endswith("PASS (C)"))
    run("binary-read: 64-bit offsets, BF16 and _into reads on the JS lane", [PY, "binary-read/tests/test_read_at.py", "--js"],
        lambda o, c: c == 0 and o.strip().endswith("PASS (JavaScript)"))

    # 1c. tensor-fork: the one package whose parallel blocks share arrays through Base's @unsafe Array.fork; its unsafe
    # defs are exactly the blocks, the fork tree, the cells that read with Array.get_unchecked and what reaches them, no
    # package with laws imports it, and it gives tensor-array's bits
    fork_defs = ["blocks1", "join2", "blocks2", "join3", "blocks3", "join4", "blocks4", "par1", "par2", "par3", "par4", "pk_par", "u8_dot", "u8_cell", "u8_cols", "u8_rows", "u8_seq", "rblock", "cbrows", "rpar", "cpar", "t8_tree", "t8_go", "gemm_fork", "gemm_rows", "gemm_any2", "gemm_any", "matmul", "matmul_acc", "matmul_nt", "matmul_nt_acc", "matmul_tn", "matmul_tn_acc", "mp_s3", "mp_s2", "mp_step", "mp_go", "mm_precise2", "matmul_precise", "ce_par3", "softmax_ce2", "softmax_ce"]
    run("tensor-fork/main.bend: its @unsafe defs are the fork tree, the unchecked cells and what reaches them", [BEND, "tensor-fork/main.bend"],
        lambda o, c: f"{len(fork_defs)} defs rely on unsafe or foreign code" in o and outside_proofs(o) == fork_defs)
    clean = not any("tensor-fork" in open(os.path.join(ROOT, f)).read() for f in laws)
    results.append(clean)
    print(f"{'ok  ' if clean else 'ERROR'} no package with laws imports tensor-fork")
    with tempfile.TemporaryDirectory() as d:
        tf = os.path.join(d, "tf")
        run("compile tensor-fork/tests/bits.bend", [BEND, "tensor-fork/tests/bits.bend", "-o", tf])
        for t in ["1", "16"]:
            run(f"tensor-fork gives tensor-array's bits, A and B intact: 14,832 products, the six public ones, three big ones, par1..par4 ({t} threads)",
                [tf, "+RTS", "--threads", t, "-RTS"], lambda o, c: o.split() == ["0", "0", "14832"] + ["0"] * 13)
        run("tensor-fork/tests/bits.bend refuses a bare --threads 16 (a runtime option outside +RTS ... -RTS)", [tf, "--threads", "16"],
            lambda o, c: c == 2 and "+RTS" in o)
        run("the runtime takes the thread count: one core on +RTS --threads 1 -RTS, several on 16 (scripts/rts_probe.py)",
            [PY, "scripts/rts_probe.py", tf])
        tfp = os.path.join(d, "tfp")
        run("compile tensor-fork/tests/precise.bend", [BEND, "tensor-fork/tests/precise.bend", "-o", tfp])
        for t in ["1", "16"]:
            run(f"tensor-fork's matmul_precise gives tensor-array's bits: 21 products ({t} threads)", [tfp, "+RTS", "--threads", t, "-RTS"],
                lambda o, c: o.strip() == "0 21")
        tfc = os.path.join(d, "tfc")
        run("compile tensor-fork/tests/ce.bend", [BEND, "tensor-fork/tests/ce.bend", "-o", tfc])
        for t in ["1", "16"]:
            run(f"tensor-fork's softmax_ce with the rows in blocks gives tensor-array's bits: 11 cases at par 0..6 ({t} threads)",
                [tfc, "+RTS", "--threads", t, "-RTS"], lambda o, c: o.strip().strip('"').split() == ["0"] * 11 + ["77"])
    if FULL:
        run("tensor-fork/tests/bits.bend on the JS lane", [BEND, "tensor-fork/tests/bits.bend"],
            lambda o, c: re.findall(r"^[0-9 ]+$", o, re.M) == ["0 0 14832", "0 0 0 0 0 0", "0 0 0 0 0 0 0"])

    # 1d. tensor-gpu: tensor-array's products as one bang each (Base's @unsafe Array.fork/join, upstream's one-block
    # pattern; Renan's decision, 2026-10-18); its unsafe defs are the tree, its leaves and what reaches them, no package
    # with laws imports it, and it gives tensor-array's bits on the CPU threads and, when CUDA is there, on the GPU
    gpu_defs = ["mm", "put", "tile", "leaf_if", "leaf", "tree", "tree_new", "bang_new", "bang", "run_e", "gemm_new", "gemm", "matmul", "matmul_acc", "matmul_nt", "matmul_nt_acc", "matmul_tn", "matmul_tn_acc", "join2", "join3", "join4", "tree1", "root1", "root1_new", "go1", "go1_new", "run1", "run1_new", "tree2", "root2", "root2_new", "go2", "go2_new", "run2", "run2_new", "tree3", "root3", "root3_new", "go3", "go3_new", "run3", "run3_new", "tree4", "root4", "root4_new", "go4", "go4_new", "run4", "run4_new", "blocks_acc", "precise_c", "mm_precise3", "mm_precise2", "matmul_precise", "fill_uniform_at", "fill_gauss_at", "fill_uniform", "fill_gauss", "uniform_mat", "gauss_mat", "uniform_mat_at", "gauss_mat_at"]
    run("tensor-gpu/main.bend: its @unsafe defs are the bang's tree and what reaches it", [BEND, "tensor-gpu/main.bend"],
        lambda o, c: f"{len(gpu_defs)} defs rely on unsafe or foreign code" in o and outside_proofs(o) == gpu_defs)
    clean = not any("tensor-gpu" in open(os.path.join(ROOT, f)).read() for f in laws)
    results.append(clean)
    print(f"{'ok  ' if clean else 'ERROR'} no package with laws imports tensor-gpu")
    gpu_want = ["0", "0", "2958"] + ["0"] * 9
    # tests/fill.bend: the fills against their cell functions (0 differing words), the offset fills against theirs and
    # against slices of a full fill (0 0 twelve times), mlbend-generative's uniform (0), the
    # ulp of ln, sin and cos against libm (2, 1 1), Box-Muller against libm's, and the moments; the same lines on every
    # lane, since the numbers are + - * / and sqrt only
    fill_want = ["0 0"] * 6 + ["0"] + ["0 0"] * 12 + ["0", "2", "1 1", "0.0000013113022",
                                "0.0009277552 0.9998181 0.6830969 0.95434856 0.99730206 ok", "0.4998817 0.08327992 1 1 1 ok"]
    with tempfile.TemporaryDirectory() as d:
        tg = os.path.join(d, "tg")
        run("compile tensor-gpu/tests/bits.bend", [BEND, "tensor-gpu/tests/bits.bend", "-o", tg])
        for t in ["1", "16"]:
            run(f"tensor-gpu gives tensor-array's bits, A and B intact: 2,958 products, the six public ones, three big ones ({t} CPU threads)",
                [tg, "+RTS", "--threads", t, "-RTS"], lambda o, c: o.split() == gpu_want)
        tk = os.path.join(d, "tk")
        run("compile tensor-gpu/tests/kernels.bend", [BEND, "tensor-gpu/tests/kernels.bend", "-o", tk])
        for t in ["1", "16"]:
            run(f"tensor-gpu's run1..run4 and run1_new..run4_new give their leaf's bits, inputs intact: 5 sizes ({t} CPU threads)",
                [tk, "+RTS", "--threads", t, "-RTS"], lambda o, c: o.split() == ["0"] * 10)
        tf = os.path.join(d, "tf")
        run("compile tensor-gpu/tests/fill.bend", [BEND, "tensor-gpu/tests/fill.bend", "-o", tf])
        for t in ["1", "16"]:
            run(f"tensor-gpu's fills and offset fills give their cell functions' bits, near libm, sane moments ({t} CPU threads)",
                [tf, "+RTS", "--threads", t, "-RTS"], lambda o, c: o.splitlines() == fill_want)
        cuda = os.environ.get("CUDA_HOME") or os.path.expanduser("~/.local/cuda12")
        if os.path.isdir(cuda):
            tgg = os.path.join(d, "tgg")
            env = {"CUDA_HOME": cuda, "LD_LIBRARY_PATH": os.path.join(cuda, "lib")}
            run("compile tensor-gpu/tests/bits.bend for CUDA", [BEND, "tensor-gpu/tests/bits.bend", "-o", tgg], extra_env=env)
            run("tensor-gpu gives tensor-array's bits on the GPU", [tgg], lambda o, c: o.split() == gpu_want, extra_env=env)
            tkg = os.path.join(d, "tkg")
            run("compile tensor-gpu/tests/kernels.bend for CUDA", [BEND, "tensor-gpu/tests/kernels.bend", "-o", tkg], extra_env=env)
            run("tensor-gpu's run1..run4 and run1_new..run4_new give their leaf's bits on the GPU, inputs intact", [tkg],
                lambda o, c: o.split() == ["0"] * 10, extra_env=env)
            tfg = os.path.join(d, "tfg")
            run("compile tensor-gpu/tests/fill.bend for CUDA", [BEND, "tensor-gpu/tests/fill.bend", "-o", tfg], extra_env=env)
            run("tensor-gpu's fills give the CPU threads' bits on the GPU", [tfg], lambda o, c: o.splitlines() == fill_want, extra_env=env)
            tgp = os.path.join(d, "tgp")
            run("compile tensor-gpu/tests/precise.bend for CUDA", [BEND, "tensor-gpu/tests/precise.bend", "-o", tgp], extra_env=env)
            run("tensor-gpu's matmul_precise gives tensor-array's bits on the GPU: 21 products", [tgp],
                lambda o, c: o.strip() == "0 21", extra_env=env)
            run("tensor-gpu's matmul_precise gives tensor-array's bits on the CPU threads: 21 products", [tgp, "+RTS", "--gpu", "off", "--threads", "16", "-RTS"],
                lambda o, c: o.strip() == "0 21", extra_env=env)
        else:
            print("skip  tensor-gpu on the GPU: no CUDA toolkit (CUDA_HOME)")
    if FULL:
        run("tensor-gpu/tests/bits.bend on the JS lane", [BEND, "tensor-gpu/tests/bits.bend"],
            lambda o, c: re.findall(r"^[0-9 ]+$", o, re.M) == ["0 0 2958", "0 0 0 0 0 0", "0 0 0"])
        run("tensor-gpu/tests/fill.bend on the JS lane", [BEND, "tensor-gpu/tests/fill.bend"],
            lambda o, c: o.splitlines()[-len(fill_want):] == fill_want)

    # 2. shape errors that MUST fail to check
    for f, msg in [("tensor/tests/bad_matmul.bend", "expected"), ("tensor/tests/bad_reshape.bend", "expected"), ("tensor-array/tests/bad_matmul.bend", "expected"), ("tensor-array/tests/bad_grad.bend", "expected"), ("examples/runtime_batch_bad.bend", "expected"), ("examples/symbolic_reshape_bad.bend", "expected"), ("examples/square_transpose_bad.bend", "expected"), ("tensor-array/tests/bad_bands.bend", "expected")]:
        run(f"{f} must be a type error", [BEND, f], lambda o, c, m=msg: "SOME PROOFS FAIL" in o and m in o)
    run("tensor/tests/ok.bend compiles and runs", [BEND, "tensor/tests/ok.bend"], lambda o, c: "18 18 18 18" in o)
    run("tensor-array/tests/ok.bend compiles and runs", [BEND, "tensor-array/tests/ok.bend"], lambda o, c: o.strip() == "8n")
    run("tensor-array/tests/array_laws.bend: the Array laws used, and the unbalanced tree's 9.0", [BEND, "tensor-array/tests/array_laws.bend"],
        lambda o, c: c == 0 and o.strip() == "(1.5, 2.5, 9.0)")
    run("tensor-array/tests/array_laws.bend --verdict", [BEND, "tensor-array/tests/array_laws.bend", "--verdict"], lambda o, c: o.strip().endswith("ALL PROOFS CHECK"))
    # the same laws on perfect trees only, so the C lane runs them too (it fail-stops on array_laws.bend's unbalanced tree)
    run("tensor-array/tests/array_laws_c.bend: the Array laws used on perfect trees", [BEND, "tensor-array/tests/array_laws_c.bend"],
        lambda o, c: c == 0 and o.strip() == "(1.5, 2.5, 3.0, 9.0)")
    run("tensor-array/tests/array_laws_c.bend --verdict", [BEND, "tensor-array/tests/array_laws_c.bend", "--verdict"], lambda o, c: o.strip().endswith("ALL PROOFS CHECK"))
    with tempfile.TemporaryDirectory() as d:
        alc = os.path.join(d, "alc")
        run("compile tensor-array/tests/array_laws_c.bend", [BEND, "tensor-array/tests/array_laws_c.bend", "-o", alc])
        run("tensor-array/tests/array_laws_c.bend on the C lane", [alc], lambda o, c: c == 0 and o.strip() == "(1.5, 2.5, 3.0, 9.0)")
    run("tensor-array/tests/apart.bend: 21,590 pairs of distinct indices through depth 7, 0 failures", [BEND, "tensor-array/tests/apart.bend"],
        lambda o, c: c == 0 and o.strip() == "apart_pairs: 21590\napart_failures: 0")
    with tempfile.TemporaryDirectory() as d:
        apart = os.path.join(d, "apart")
        run("compile tensor-array/tests/apart.bend", [BEND, "tensor-array/tests/apart.bend", "-o", apart])
        run("tensor-array/tests/apart.bend on the C lane", [apart], lambda o, c: c == 0 and o.strip() == "apart_pairs: 21590\napart_failures: 0")
    with tempfile.TemporaryDirectory() as d:
        roundtrip = os.path.join(d, "roundtrip")
        run("compile tensor-array/tests/roundtrip.bend", [BEND, "tensor-array/tests/roundtrip.bend", "-o", roundtrip])
        run("Mat.of_list -> Mat.to_list returns the same numbers, empty included", [roundtrip], lambda o, c: o.strip() == "0")
    run("examples/symbolic_reshape.bend reshapes Mat<3, 6> into Mat<6, 3>", [BEND, "examples/symbolic_reshape.bend", "--", "3"], lambda o, c: "regroup(x) : Mat<6, 3>" in o and "15 16 17" in o)
    # the list-based baselines of the demos: nothing else builds them (train.bend went unchecked from v0.3 to v1.2.2)
    with tempfile.TemporaryDirectory() as d:
        run("demos/gpt2/gpt2.bend (lists) compiles", [BEND, "demos/gpt2/gpt2.bend", "-o", os.path.join(d, "g")])
        run("demos/mnist/train.bend (lists) compiles", [BEND, "demos/mnist/train.bend", "-o", os.path.join(d, "m")])
    with tempfile.TemporaryDirectory() as d:
        c_out = os.path.join(d, "par_bands.c")
        run("Bands.matvec compiles to a parallel join (no sequential fallback)", [BEND, "tensor-array/tests/par_bands.bend", "-o", c_out],
            lambda o, c: c == 0 and os.path.exists(c_out) and re.search(r"FID_\w*_bmv_j\d+", open(c_out).read()) is not None)
    with tempfile.TemporaryDirectory() as d:
        t8 = os.path.join(d, "t8")
        run("compile tensor-array/tests/t8.bend", [BEND, "tensor-array/tests/t8.bend", "-o", t8])
        run("the products in cells of 8 give the scalar loop's bits (tensor-array/tests/t8.bend)", [t8], lambda o, c: o.strip().strip('"') == "0 0 0 0 0 0 0 0")
        dot4 = os.path.join(d, "dot4")
        run("compile tensor-array/tests/dot4.bend", [BEND, "tensor-array/tests/dot4.bend", "-o", dot4])
        run("the dot product unrolled by four gives dotr's bits (tensor-array/tests/dot4.bend)", [dot4], lambda o, c: o.strip().strip('"') == "0 0 0 0")
        tolist = os.path.join(d, "tolist")
        run("compile tensor-array/tests/tolist.bend", [BEND, "tensor-array/tests/tolist.bend", "-o", tolist])
        run("Mat.to_list and Mat.read_row give the numbers in row order (tensor-array/tests/tolist.bend)", [tolist], lambda o, c: o.strip().strip('"') == "0 0 0 0 0 0 0 0")
        acc = os.path.join(d, "acc")
        run("compile tensor-array/tests/acc.bend", [BEND, "tensor-array/tests/acc.bend", "-o", acc])
        run("the accumulating products give the bits of Mat.add(C, A·B) (tensor-array/tests/acc.bend)", [acc], lambda o, c: o.strip().strip('"') == "0 0 0 0 0 0")
        cea = os.path.join(d, "ce_array")
        run("compile tensor-array/tests/ce_array.bend", [BEND, "tensor-array/tests/ce_array.bend", "-o", cea])
        run("Mat.softmax_ce over the array gives the list version's bits (tensor-array/tests/ce_array.bend)", [cea], lambda o, c: o.strip().strip('"') == "0 0 0 0 0 0")
        cap = os.path.join(d, "cap")
        run("compile tensor-array/tests/cap.bend", [BEND, "tensor-array/tests/cap.bend", "-o", cap])
        run("cap_depth equals cap_pair, and Mat.of_list rejects depth-32 shapes without allocating (tensor-array/tests/cap.bend)", [cap], lambda o, c: o.strip() == "0")
        split = os.path.join(d, "split")
        run("compile tensor-array/tests/split.bend", [BEND, "tensor-array/tests/split.bend", "-o", split])
        run("split_depth picks 0 or par, and par 4 gives par 0's bits (tensor-array/tests/split.bend)", [split, "+RTS", "--threads", "16", "-RTS"],
            lambda o, c: o.strip() == "0 3 0 0 3 0 4\n0 0 0 0 0 0")
        parseq = os.path.join(d, "parseq")
        run("compile tensor-array/tests/parseq.bend", [BEND, "tensor-array/tests/parseq.bend", "-o", parseq])
        run("parallel = sequential: 11,664 products at depths 1-4 give depth 0's bits (tensor-array/tests/parseq.bend)", [parseq, "+RTS", "--threads", "16", "-RTS"],
            lambda o, c: o.strip() == "0 11664")
        onerow = os.path.join(d, "onerow")
        run("compile tensor-array/tests/onerow.bend", [BEND, "tensor-array/tests/onerow.bend", "-o", onerow])
        run("one row at par 4 runs the scalar loop: 50,257 x 768 gives par 0's bits (tensor-array/tests/onerow.bend)", [onerow, "+RTS", "--threads", "16", "-RTS"],
            lambda o, c: o.strip() == "0 0 0")
        blocks = os.path.join(d, "blocks")
        run("compile tensor-array/tests/blocks.bend", [BEND, "tensor-array/tests/blocks.bend", "-o", blocks])
        run("matmul_precise sums k in blocks of 1024 from dotr; up to 1024 it is matmul (tensor-array/tests/blocks.bend)", [blocks, "+RTS", "--threads", "16", "-RTS"],
            lambda o, c: o.strip() == "0 22")
    run("tensor-array/tests/checked.bend rejects wrong label counts", [BEND, "tensor-array/tests/checked.bend"], lambda o, c: o.strip() == "[1n, 0n, 0n, 1n, 0n, 0n]")

    # 3. tests against the Python references
    run("bpe vs Python reference (train/encode/decode)", [PY, "reference/test_bpe.py"])
    run("tensor vs PyTorch", [PY, "reference/test_tensor.py"])
    run("tensor-array vs PyTorch", [PY, "reference/test_tensor_array.py"])
    run("tensor-gpu's random fills vs a NumPy float32 twin, word for word", [PY, "reference/test_rng.py"])
    run("json: a document of escapes, surrogates, empty containers and a repeated key, byte for byte with Python's json",
        ["json/tests/run.sh", "json/tests/small.json"], extra_env={"BEND": BEND})
    run("json: f32 on 2,000 random numbers, the edges and any SmolLM2 config at hand, against an exact rational rounding", ["json/tests/f32.sh"], extra_env={"BEND": BEND})
    run("runtime batch size (examples/runtime_batch.bend) vs NumPy", [PY, "reference/test_runtime_batch.py"])
    run("autograd vs PyTorch (gradient checking)", [PY, "reference/test_autograd.py"])
    cases = "80" if FULL else "30"
    run(f"autograd on {120 if FULL else 30} random expression trees vs PyTorch", [PY, "reference/test_autograd_random.py"], extra_env={"FUZZ_CASES": "120" if FULL else "30"})
    run(f"BPE fuzz ({cases} random corpora) vs the Python reference", [PY, "reference/test_fuzz_bpe.py"], extra_env={"FUZZ_CASES": cases})
    run("published packages import from BendHub and apply their laws", [PY, "reference/test_published.py"])

    # 4. GPT-2 tokenizer vs tiktoken
    data = os.path.join(ROOT, "demos/gpt2/data/merges_num.txt")
    if os.path.exists(data):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "tok")
            run("compile the GPT-2 tokenizer", [BEND, "demos/gpt2/tok.bend", "-o", exe])
            run("GPT-2 tokenizer vs tiktoken", [PY, "reference/test_gpt2_tok.py", exe])
    else:
        print("skipped: GPT-2 tokenizer (run reference/gpt2_prep.py first)")
    if os.path.isdir(os.path.join(ROOT, "demos/gpt2/data/w")):
        run("GPT-2 demo's weights load bit for bit (pinned hash, 1 and 16 threads)", [PY, "reference/test_gpt2_load.py"])
    else:
        print("skipped: GPT-2 weight hash (run reference/gpt2_prep.py --split first)")

    # 5. full demos (--full)
    if FULL:
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "gpt2")
            run("compile GPT-2 (Array)", [BEND, "demos/gpt2/fast.bend", "-o", exe])
            run("GPT-2 (Array) in Bend vs PyTorch (11 prompts)", [PY, "reference/test_gpt2.py", exe])
            mn = os.path.join(d, "mnist")
            run("compile MNIST (Array)", [BEND, "demos/mnist/fast.bend", "-o", mn])
            out = run("MNIST (Array) in Bend, 50 batches", [mn, "1", "50", "0.1"], lambda o, c: "test_correct=7829/10000" in o)
            run("MNIST in PyTorch, 50 batches", [PY, "reference/mnist_torch.py", "--epochs", "1", "--max-batches", "50"], lambda o, c: "test_acc=0.7829" in o)
            ml = os.path.join(d, "mnist_lists")
            run("compile MNIST (lists)", [BEND, "demos/mnist/train.bend", "-o", ml])
            run("MNIST (lists) in Bend, 10 batches, same loss as PyTorch", [ml, "1", "10", "0.1"],
                lambda o, c: "train_loss=2.2162626" in o and "test_correct=4934/10000" in o)
            run("MNIST in PyTorch, 10 batches", [PY, "reference/mnist_torch.py", "--epochs", "1", "--max-batches", "10"],
                lambda o, c: "train_loss=2.216263" in o and "test_acc=0.4934" in o)

    failures = results.count(False)
    print(f"\nTOTAL: {len(results) - failures}/{len(results)} checks ok")
    sys.exit(1 if failures else 0)


main()
