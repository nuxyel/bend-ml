# NOTES — Phase 0 (reconnaissance)

Date: 2026-10-03. Everything below was verified on the machine or in a primary source (the installed guide, `base.bend`, the official repository, the site). What was **not** verified is marked *(not verified)*.

## Pinned version

- **Bend 2.0.40** (`bend version`), since 2026-11-06 (2.0.39 from 2026-10-24, 2.0.38 from 2026-10-23, 2.0.37 from 2026-10-13, 2.0.36 from 2026-10-10, 2.0.35 before). Pin this version until further notice.
- Official repository: `github.com/bendlang/bend` (not `HigherOrderCO/Bend`, which is Bend 1).
- Installed with `curl -fsSL https://bend-lang.com/install.sh | sh` (script read before running: it downloads the GitHub release, checks the SHA256, installs only into `~/.bend`, no sudo).
- Update: `bend update` (runs the installer again). Do not update without recording it here, since Bend 2 changes fast.
- Telemetry: one query per day to bend-lang.com (version, OS, CPU). Turn it off with `export BEND_NO_TELEMETRY=1`.
- PATH: `export PATH="$HOME/.bend/bin:$PATH"`.

## Where things are

| What | Where |
|---|---|
| Language guide (677 lines) | `bend guide` or `~/.bend/guide/GUIDE.md` |
| Effects (custom C/JS) | `bend guide effects` |
| Shaders / parallel code | `bend guide shaders` |
| Base (3009 lines) | `~/.bend/bend2/base.bend` or `bend base [name]` |
| Lean proof kernel | `~/.bend/bend2/bendtt.lean` |
| Examples and demos | only in the GitHub repo: `demos/` (not shipped by the installer) |
| Papers | `paper/BendTT.pdf`, `paper/BendRT.pdf` in the repo |

Demos relevant to us: `proof_numerics` (proof of `add_comm`, `add_assoc`, `mul_comm`, `mul_dist` and `divmod` over `Nat`; it is the model for `nat-lemmas`), `proof_typed_eval`, `proof_insertion_sort`, `pure_par_sum`, `pure_par_sort`.

## What a proof project looks like

- `LAWS.bend`: the human writes the laws (`law name: for x: T  {a == b : T}`).
- `PROOF.bend`: imports `LAWS.bend` and proves each law with a `def` of the same name.
- `bend PROOF.bend` prints `ALL PROOFS CHECK` or `SOME PROOFS FAIL`. It is the gate before committing.
- There are no tactics: a proposition is a type, a proof is a `def`. `{==}` is reflexivity, `%e : P` rewrites, a recursive call is the induction hypothesis.
- `?name` prints the goal; `?TODO` leaves the proof open.
- Checker speed: the `add_zero` test over `Nat` took **0.17 s** in total.

## What Base offers

- Types: `Nat` (unary: `Zero`/`Succ`), `U32`, `F32`, `Char`, `String` (a list of `Char`), `List`, `Array` (binary tree, in-place mutation), `Map` (`String` keys), `Maybe`, `Result`, `Sigma`, `Either`, `Equal`.
- **Existing lemmas (very few):**
  - Equality: `Equal.cong`, `Equal.sym`, `Equal.trans`.
  - Nat: `Nat.ge_refl`, `Nat.max_ge_l`, `Nat.max_ge_r`.
  - Word/U32: `Word.add_comm`, `U32.add_comm`.
- **Not in Base:** `Nat.add_comm`, `add_assoc`, `mul_comm`, `mul_assoc`, distributivity, no `List` lemma (`append_assoc`, `length_append`, `reverse_reverse`...), nothing about `product`. **Conclusion: the `nat-lemmas` package is necessary**, and probably `List` lemmas too.
- The `proof_numerics` demo already proves the Nat lemmas above, so it can be used as a starting point (read it before rewriting).
- `List` operations: `map`, `length`, `append`, `reverse`, `take`, `drop`, `zip`, `foldl`, `foldr`, `filter`, `sort`, `range`, `replicate`.

## Numbers

- Only **`Nat`, `U32` and `F32`** exist. There is no `U64`, `I32`, `I64` or `F64` (a Metal limitation, according to the README).
- **There is no "byte" type.** Bytes will be `U32` (value 0–255) in a `List<U32>`; the bound is our own proof/invariant.
- `F32` operations: `add sub mul div mod pow neg abs sqrt exp log log2 log10 sin cos tan asin acos atan atan2 sinh cosh tanh floor ceil trunc round min max clamp lerp`, comparisons, `show`, `read`, `from_nat`, `to_nat`. Tested: `F32.exp(1.0)` prints `2.7182817`.
- **The `F32` operations are primitive `law`s, with no proof**: in Base they appear as `law F32.add: for a: F32 for b: F32  F32`. That is, they are opaque to the prover. This matches rule 5 of `CLAUDE.md` (do not prove anything numerical about floats).
- Consequence for Phase 3: accumulating loss and large sums in `F32` loses precision; without `F64`, gradient checking needs larger tolerances.
- A `Nat` literal above `256n` becomes `U32.to_nat`, capped at `4294967295n`. Beware of unary `Nat` in large dimensions (e.g. 784, 50257); a performance test is needed before deciding the shape representation.

## Backends

- It compiles to **C** (needs clang 14+; 19+ for `!`), **JS**, **Metal** (macOS) and **CUDA** (Linux). Lua, Luau and Python are planned.
- The GPU is enabled per call with `!` (e.g. `f!(x)`); in a native binary, `./prog --gpu off` forces the CPU and `--gpu 4GB` limits the GPU heap.
- **On this machine:**
  - clang 22.1.8 installed (ok).
  - `nvidia-smi` shows an RTX 4050 Laptop, 6141 MiB, driver 610.57.04.
  - **The CUDA Toolkit is not installed** (`nvcc` missing; `/usr/local/cuda` and `/opt/cuda` do not exist). The guide says that on Linux it needs **CUDA 12 at `/usr/local/cuda`**.
  - That is: the GPU does **not** run yet. CUDA 12 must be installed and tested with `pow2!`. *(not verified whether Arch/Omarchy's CUDA 12 works with driver 610 and the RTX 4050; test before planning Phase 3 on the GPU.)*
  - Without a GPU, `!` runs in parallel on the CPU, so the code still works.
- Without unified memory (a discrete card), moving data CPU↔GPU has a cost; the Apple Silicon gain described in the guide does not apply here.

## IO

- `File.open`, `File.read`, **`File.read_bytes`**, `File.read_at`, `File.size`, `File.write`, `File.write_bytes` (this one takes `List<U32>`), `File.close`. Enough to load MNIST and weights.
- There is also `IO.args`, `IO.now` (for benchmarks), `IO.random_u32`, `IO.get_env`, `IO.fork/join`, `IO.thread_count`, TCP/UDP, `Process.run`.
- Custom effects in C/JS are possible (`bend guide effects`), but the C API has no ABI promise: rebuild on every update.
- State of loading large files (GPT-2 has ~500 MB of weights) *(not verified)*: a `U32` list uses a lot of memory; evaluate `Array` and block reading.

## Proofs and trust

- `bend X.bend --verdict` re-checks with the Lean-proved kernel. **It requires `lean` v4.34.0** (via elan) or `$BENDTT` pointing to the compiled kernel. **It is not installed here**; the command failed with `Executable not found in $PATH: "lean"`. Install elan before publishing, to be able to say "verified by the audited kernel".
- `@unsafe def` skips the termination check and the checker shows `SOME PROOFS FAIL`. **Forbidden without a warning** (rule 4). Without `@unsafe`, there is no way to "work around" a proof, except leaving `?TODO`, which the checker flags.
- Mutual recursion is forbidden; the shrinking parameter must come first (the termination check reads from left to right).
- There is no `if`; use `match` on `True{}`/`False{}`.
- `match` only inspects a parameter or a pattern variable, never a computed value (`match f(x):` is refused). You have to go through a helper function.
- Variables are **affine** (used at most once); `+x` allows reuse if the type is `Data`. This will affect autograd a lot (a value used in the forward and the backward pass needs `+`). Warn Renan already: it is the strangest part for someone coming from Python.

## BendHub

- Site: `hub.bend-lang.com` ("mini Hacker News": Packages and Posts tabs, search, `/post/new`, `/auctions`).
- Login: `bend login`, **GitHub only**. Publish: `bend file.bend --publish name@version` (publishes the file and everything it imports). Without a name: `--publish` returns the hash and the line `import 0x<hash>/main.bend as P`.
- Import: `import name@version/main.bend as P`, or by hash.
- Publication is **public and permanent**; dependents reference by hash. Put a `LICENSE` next to the entry file (first line `SPDX-License-Identifier: MIT`). Without a `LICENSE`, it becomes MIT-0. Adding a `LICENSE` later changes the hash and requires a new version.
- **Names:** names with **12+ characters** are free (first come); short names are sold at auction. **`bpe`, `tensor` and `nat-lemmas` are too short or close to it** (`nat-lemmas` has 10). Use long names, for example `bend-ml-bpe-tokenizer` and `bend-ml-nat-lemmas`. Names can be withdrawn within 14 days if no version has been linked; they cannot be transferred.
- **Does something similar already exist?** *Not verified.* The hub page loads the list with JavaScript and the fetch only showed the tab titles. The hub still has to be looked at in a browser (search for `tokenizer`, `bpe`, `tensor`, `autograd`, `matrix`, `nat`) before deciding between contributing and differentiating. Action for Renan.

## Recorded debts and risks

- No proof debt yet (no code has been written).
- Risk: `--verdict` unavailable until Lean is installed.
- Risk: GPU unavailable until CUDA 12 is installed.
- Risk: unary `Nat` can be slow for large dimensions.
- Risk: the affinity (single use) of variables complicates autograd and tensors.

## Recommendation of adjustments to the plan

1. **Before Phase 1, an action for Renan (≈15 min):** open `hub.bend-lang.com` and search for `bpe`, `tokenizer`, `tensor`, `autograd`, `nat`. If a tokenizer already exists, decide between contributing and differentiating.
2. **Package names:** replace `bpe`/`tensor`/`nat-lemmas` with names of 12+ characters (see above). Choose and reserve early.
3. **Reverse the priority of `nat-lemmas`:** it is a real prerequisite of Phase 2 and also helps Phase 1 (proofs about `List`). Suggestion: build a mini `nat-lemmas` + `list-lemmas` right at the start of Phase 1, starting from the `proof_numerics` demo. It is the smallest publishable deliverable and gives the first BendHub package early (traction).
4. **Phase 1 (BPE):** bytes are `U32` in a `List<U32>`; there is no byte type. The roundtrip law needs a definition of "well-formed table" that the proof uses. Start with the simplest possible law (empty table → identity) and grow from there.
5. **Phase 2 (tensor):** represent the shape as `List<Nat>` in the type, but validate the cost of unary `Nat` and of affine variables in a small proof of concept (a vector with its size in the type + `dot`) before committing. If it is too heavy, use `Nat` only in the type (erased at run time with `-`) and `U32` in the data.
6. **Phase 3:** install CUDA 12 and test `pow2!` before promising a GPU. Plan B: parallel CPU (`./prog --threads N`), which is already the default. MNIST on the CPU should be enough for the demo. GPT-2 in `F32` with 6 GB of VRAM is feasible in size (124M × 4 B ≈ 500 MB), but depends on `File.read_bytes` handling the file.
7. **Install elan + Lean 4.34.0** to use `--verdict`. It enters the "ready to send to Taelin" criterion.

## Suggested next steps

1. Renan: check BendHub in the browser (item 1).
2. Renan: install CUDA 12 (`/usr/local/cuda`) and/or elan (`--verdict`) if desired; I can help with the commands.
3. `git init` and a GitHub remote (today the directory is not a repository).
4. Proof of concept: a vector with its size in the type, to decide the shape representation.
5. Start `nat-lemmas`.

## v0.1 — nat-lemmas (2026-10-03)

- 15 laws proved in `nat-lemmas/main.bend` (Nat: addition/multiplication; List: append/length; `product_append`). `bend nat-lemmas/main.bend` → `ALL PROOFS CHECK`. No `@unsafe` or `?TODO`. No proof debt.
- **Discovery:** an `import ... as NL` only exposes the defs of the file itself, it does not re-export. That is why the publishable package is **a single file**, with `law` and proof side by side (the `LAWS.bend`/`PROOF.bend` split is for application projects, not for libraries).
- **Discovery:** in `%e : P`, `_` marks where the right-hand side `b` of `e : {a == b}` is; the goal becomes `P` with `a`. When the goal has `a` and not `b`, use `Equal.sym` first.
- **Discovery:** list lemmas where elements are used more than once need `for +xs` and `Con{+h, +t}`.
- `--verdict` not run yet (Lean 4.34.0 missing).
- **Published on BendHub:** `bend-ml-nat-lemmas@0.1.0.0`, hash `0xa7aa06c09e97c6747c12cc64bb5203d9` (2026-10-03). BendHub versions have **four numbers** (`0.1.0.0`). Import: `import bend-ml-nat-lemmas@0.1.0.0/main.bend as NL`. Verified in a clean folder.
- The usage comment in `nat-lemmas/main.bend` was fixed to `0.1.0.0` after publication; only a comment changed, but the published hash is that of the previous file.

## Environment and v0.2 — shape PoC (2026-10-03)

- `reference/.venv`: torch 2.14.1+cpu, tiktoken 0.14.0, numpy 2.5.3, safetensors. Lean via elan did not install directly (a DNS failure in elan), but `bend --verdict` built its own kernel and **`nat-lemmas/main.bend --verdict` gives ALL PROOFS CHECK** (first run ~1 min, then 0.2 s).
- CUDA: Arch's package is **CUDA 13.3**; Bend asks for **CUDA 12 at `/usr/local/cuda`**. I did not install it (it needs sudo and the version is wrong). Everything stays on parallel CPU for now.
- **Vec(n) by type recursion** (`def Vec(n) -> Data: match n`, like `Word(n)` in Base): it works and a size error is a type error, but it **overflows the stack at n ≈ 50 thousand** (8192 is fine). It serves small dimensions, not data of 38M floats.
- **Representation decision:** `type Mat<-r, -c> is Type: Mat{data: Array<F32>}`. Dimensions are **erased** type parameters; data in an `Array<F32>`, row by row (index `i*c + j`). An incompatible dimension is a type error (`poc/mat_shape_error.bend`, message in `docs/shape-error-matrix.txt`). Row×column product of 784 elements: 0.002 s native.
- Honest limit: the `Array` size (a power of 2) is **not** tied to the type; the invariant `|data| >= r*c` holds by construction through the package's constructors, not by proof. The shape proof is about the algebra (`reshape` requires equal `product`, with `nat-lemmas`).
- Bend rules learned: `match` only opens **parameters**, so a pair returned by `Array.get` needs its own function or to be passed as an argument (the `Array.map.go` pattern); no mutual recursion; pairs match as `Tuple{a, b}` in `match`; functions must be defined above where they are used; types with `Array` are `Type` (affine), not `Data`.

## v0.3 — bend-ml-bpe-tokenizer (2026-10-03)

- Published: `bend-ml-bpe-tokenizer@0.1.0.0`, hash `0x3333bd5274f4ce66fdf8fe0c26c6b532`. Laws `roundtrip`, `vocab_bound`, `dec_append` proved and accepted by the kernel (`--verdict` ALL PROOFS CHECK). Import verified in a clean folder, including using the published law.
- **The design that made the proof feasible:** tokens `B{n}`/`M{k}` (no index arithmetic), each rule carries its id, the table goes from the oldest rule to the newest and the `done` accumulator of `encode.go` evolves exactly like Base's `List.reverse.go`. The expansion (`exp`) is recursive over the list of rules (it only looks at older rules), with no vocabulary table and no fuel. The "well-formed table" condition is just "distinct ids" (`wf`).
- ~20 auxiliary lemmas (`ext_dec`, `mp`, `kp`, `enc_dec`...). Techniques learned: `match` only on parameters ⇒ pass a `hit: Bool` computed by the caller and prove `hit == peek(...)`; only structural recursion, with the shrinking argument FIRST; `%e : P` needs `_` on the right-hand side `b` of `e`, so use `Equal.sym` to rewrite in the other direction; refute `True == False` with the motive `BD(b, t, f)`.
- Tests: `reference/test_bpe.py` compares `train/encode/decode` in Bend with `reference/bpe_ref.py` on 4 corpora × 4 samples (English, accents, mixed UTF-8 with emoji/CJK, empty): 0 failures.
- The published `bpe/LICENSE` has no `SPDX-License-Identifier` line (the installer showed "License: see LICENSE"); `nat-lemmas` has it. Identical MIT text.
- Pending for GPT-2: a regex pre-tokenizer and loading the official `merges.txt` (a table of 50 thousand rules, base ids in `bytes_to_unicode` order).

## v0.4 — bend-ml-tensor (2026-10-03)

- Published: `bend-ml-tensor@0.1.0.0`, hash `0xf9837737d2c3f58ae1d0c5df42255584`. `ALL PROOFS CHECK` and `--verdict` OK; import and shape error verified from BendHub in a clean folder.
- **Final representation:** `Vec<-n>` and `Mat<-r,-c>` with erased dimensions, data in `List<&2, F32>` / a list of rows (copyable and parallelizable). Measured: 10 M multiply-adds in 0.23 s on one thread (~44 M/s). Discarded `Array` (log n index with `Array.size` on every access) and `Vec(n)` by type recursion (the stack overflows near 50 thousand).
- A shape error = a type error: `docs/shape-error-bad_matmul.txt` (`expected Mat<3,5>, got Mat<4,5>`) and `docs/shape-error-bad_reshape.txt` (`expected 12, got 15`). That is the content of the video.
- Laws: `reshape_swap` (r·c = c·r) and `reshape_flat` (r·c = 1·(r·c)), proved with `mul_comm` and `mul_one_l` from the published nat-lemmas.
- Numerical tests: `reference/test_tensor.py` compares with PyTorch: matmul (4 shapes), transpose, relu, softmax (including values ±1000), gelu (tanh), layernorm. Maximum error ≈ 1e-6, 0 failures.
- New rules: a parameter also used in the type counts as a use (it needs `+` if used again); defs must come before their use (no free ordering); `match` in binder order.

## v0.5 — bend-ml-autograd (2026-10-03)

- Published: `bend-ml-autograd@0.1.0.0`, hash `0x174ef0d27bc1c621ddb9961c7f224de1`. `ALL PROOFS CHECK` and `--verdict` OK.
- **Proved law `reverse_eq_forward`**: autodiff reverse mode == forward mode, over `Nat` expressions (constants, X, sum, product). Proof by induction of the stronger result `reverse(e,g) = g × forward(e)`, using `mul_comm`, `mul_assoc`, `mul_dist`, `mul_zero`, `mul_one_*` from the published nat-lemmas and a derived `dist_l` (left distributivity).
- Scalar autograd in `F32` (GCst, GVar, GAdd, GMul, GRelu, GTanh, GExp) and layers with typed backward (`linear_bwd` returns `Mat<n,i> & (Mat<i,o> & Vec<o>)`; swapping a dimension does not compile).
- Gradient checking: `reference/test_autograd.py` compares with PyTorch's autograd, 21 checks (5 expressions × 3 points, linear_bwd ×3, relu_bwd, cross-entropy ×2), maximum error ≈ 5e-7, 0 failures.
- Bend: negative command-line arguments need `--` (`bend cli.bend -- scalar 1 -1.3 ...`).

## v0.6 — MNIST (in progress)

- `demos/mnist/train.bend` (784-128-10 MLP, SGD, batches of 100) and the twin `reference/mnist_torch.py` with the same initial weights (`demos/mnist/data/init/*.txt`) and the same batch order.
- **Correctness validation:** after 50 steps, Bend: `train_loss=1.6616005`, `7829/10000`; PyTorch: `train_loss=1.661600`, `test_acc=0.7829`. Identical.
- Performance (honest): ~0.84 s per batch of 100 on one thread (≈ 24 M effective multiply-adds/s). The parallelism of `x y = f g` scales well in `pow2` (8x with 16 threads), but the row-wise list `matmul` only reached ~1.8x (with or without data sharing); cause unresolved. `bend -o` + `--threads N` is the mechanism.
- `tensor@0.1.1.0` adds `Mat.matmul_t` (an already-transposed operand) for GPT-2.

## v0.6 and v1.0 — MNIST, GPT-2 and delivery (2026-10-03)

- **MNIST (1 full epoch, 600 batches of 100, lr 0.1):** Bend loss `0.52047706`, 9129/10000, 544.3 s; PyTorch loss `0.520477`, 9129/10000 (9128 with 1 thread), 0.21 s (16 threads) / 0.30 s (1 thread). Identical correctness; Bend is ~1800x slower for lack of BLAS and because it uses lists. Details and hardware in `demos/mnist/BENCHMARK.md`.
- **GPT-2 small (124 M) in Bend:** weights loaded in ~10 s (bytes -> F32 by the bitcast `U32{w}` -> `F32{w}`, in 1 MB blocks); ~3 s per token with a KV cache; ids identical to PyTorch's over 22 tokens (3 prompts), logits within 2e-4. `reference/test_gpt2.py`.
- **GPT-2 tokenizer in Bend:** the regex pre-tokenizer over bytes + the 50,000 rules via `bend-ml-bpe-tokenizer`; 16/16 texts identical to `tiktoken`. The equivalence "applying the rules in order == GPT-2's rank-based algorithm" was confirmed against the real tiktoken (`reference/gpt2_prep.py`). Limit (lifted later, see the Unicode pre-tokenizer in the stability work): bytes >= 128 counted as letters.
- **Published packages:** `bend-ml-nat-lemmas@0.1.0.0` (`0xa7aa06c0...`), `bend-ml-bpe-tokenizer@0.1.0.0` (`0x3333bd52...`), `bend-ml-tensor@0.1.0.0` (`0xf9837737...`) and `0.1.1.0` (`0xdbe1000e...`, adds `matmul_t`), `bend-ml-autograd@0.1.0.0` (`0x174ef0d2...`). All import from BendHub in a clean folder and the laws are reusable (`BPE.roundtrip`, `AG.reverse_eq_forward`).
- `reference/check_all.py --full`: 25/25 checks ok (proofs + kernel, expected shape errors, Python references, tokenizer, GPT-2, MNIST).

### Debts and known limits

- **No proof debt**: no `@unsafe`, no `?TODO` published.
- **Parallelism unresolved:** the guide's `pow2` scales ~8x with 16 threads, but the row-wise `matmul` over lists only reached ~1.8x (with or without shared data, at any depth). Discarded hypotheses: laziness (strict sums at the leaves), sharing (private data per task). Not investigated: shared allocator, pointer-based memory access. Worth reporting on Bend's GitHub.
- **GPU not used:** Bend asks for CUDA 12 at `/usr/local/cuda`; Arch's `cuda` package is 13.3 and installing it needs sudo. The RTX 4050 (6 GB) stayed out of the benchmarks.
- The invariant "rows with `c` numbers" of `Mat<r,c>` is not in the type.
- The published `bpe/LICENSE` has no SPDX line (only the MIT text).
- For Renan: (1) open hub.bend-lang.com and look for third-party tokenizer/tensor/autograd packages (the list is loaded by JS and I could not read it); (2) record the video and post the thread (`docs/launch/`); (3) if you want the GPU, install CUDA 12 at `/usr/local/cuda`; (4) the `bend login` token is at `~/.bend/bender.json` (permission 600); the `bend-ml` key was revoked.

## v2 — performance experiments (2026-10-04)

Plan in `docs/v2-plan.md`; micro-benchmarks in `bench/` (`timeit.py` measures the median of 3 runs per number of threads).

### Exp. 1-2: lists vs `Array<F32>` (100 M multiply-adds, 1 thread)

| | time | multiply-adds/s |
|---|---|---|
| lists (`bench/mm_list.bend`, like `bend-ml-tensor` 0.1.x) | 2.274 s | 44 M |
| `Array<F32>` with `Array.get` (`bench/mm_array_check.bend`, distinct data) | **0.046 s** | **2,200 M** |

- **A ~49x gain just by changing the data structure.** Result checked against NumPy (`1024010000` for 128001 products of 8000.79; the small deviation is `F32` rounding).
- Back-of-the-envelope for MNIST: ~18 G multiply-adds per epoch (3 products per batch × 600 batches). At 2.2 G/s that is ~8 s per epoch, against 544 s with lists and 0.3 s for 1-thread PyTorch. **The distance to PyTorch would drop from ~1800x to ~30x**, before any parallelism. This is an estimate, not a measurement of the full training.
- Cost of `Array`: it is affine (`Type`), so each read returns the array together with the element, and `Array.get` recomputes `Array.size` (log n). It still gained a lot.
- The v1 conclusion ("Bend is ~1800x slower") was an effect of the data structure, not of the language.

### Exp. 3-5: parallelism, cache, clone and distance to PyTorch (2026-10-04)

All numbers: 1 thread unless stated, median of 3 runs, Intel Core Ultra 7 155H (6 P + 8 E + 2 LP-E cores, 22 threads), `bend -o`. Code in `bench/`.

- **Indexing beats walking the tree:** `Array.get` by index: 2,200 M multiply-adds/s; walking both trees together and rebuilding them (`bench/tree_dot.bend`): 31 M/s (70x worse). In Bend, the fast path of `Array` is the indexed one.
- **`Array.clone` is cheap** (~17 µs per array of 131,072 elements, with the result's read forced). **The hypothesis "clone shares nodes and reads become contended atomics" was refuted:** 16 tasks reading clones of one pair scale like 16 tasks with private arrays (`bench/share_test.bend`: ~4.1x with 16 threads in both cases).
- **Parallelism, order of magnitude:** with independent work and small arrays (784 elements), 16 threads give ~4 to 6x (3.2 G multiply-adds: 0.88 s on 1 thread, 0.13 s on 22). On the 100×784×128 product in blocks of rows (`bench/mm_par.bend`), ~2.1x with 8 threads, the same for 2^d = 8 or 16 blocks. It does not depend on tiling (`bench/mm_tile.bend`: 1, 8, 16 and 32 blocks of columns, the same time) nor on the clone cost (22% of the time). The guide's `pow2` reaches 8x, so the limit is the type of workload. Hybrid CPU: the practical ceiling is below 22x.
- **The size of the `Array` costs:** the same product with arrays of 2^20 slots instead of 2^17 was ~60% slower (1.9 s -> 3.1 s for 4 G multiply-adds): the tree depth enters every `get`. Allocate the smallest possible array.
- **Distance to PyTorch on the 100×784×128 product:** PyTorch 1 thread = 0.162 ms (62 G multiply-adds/s); 16 threads = 0.047 ms (212 G/s). Bend: lists 44 M/s (**~1400x behind**), `Array` 1 thread 2.3 G/s (**~27x behind**), `Array` with parallel blocks ~4.5 G/s (**~47x behind parallel PyTorch**). What is left: scalar code against AVX/FMA with BLAS.

### Exp. 6: full MNIST over `Array` (`demos/mnist/fast.bend`, 2026-10-04)

Flat matrices in `Array<F32>`, `gemm` with strides (covers `X·W`, `H·Wᵀ` and `Xᵀ·dZ` without transposing), bias/relu/mask/SGD in place by index, softmax and cross-entropy per row with lists of 10, batches read from the file at each step (`File.read_at`). 1 thread.

| 50 batches | loss | hits | time |
|---|---|---|---|
| lists (`train.bend`) | 1.6616005 | 7829 | ~42 s |
| **`Array` (`fast.bend`)** | **1.6616004** | **7829** | **0.9 s** |
| PyTorch | 1.661600 | 7829 | 0.02 s |

| 1 epoch (600 batches) | loss | hits | time |
|---|---|---|---|
| lists | 0.52047706 | 9129 | 544.3 s |
| **`Array`** | **0.5204771** | **9129** | **11.5 s** (47x faster) |
| PyTorch 1 thread | 0.520477 | 9128 | 0.30 s |
| PyTorch 16 threads | 0.520477 | 9129 | 0.21 s |

Distance to PyTorch (1 thread): from ~1800x to **~38x**. Correctness preserved (same loss and same hits).
The ~19 ms per batch split into ~9 ms of `gemm` (20 M multiply-adds at 2.3 G/s) and ~10 ms of everything else (builds `X` with 78,400 `set`s, reads 78 KB, bias/relu/mask/SGD over ~100 thousand elements with get+set).

### Exp. 7: parallel `gemm` in MNIST (`fast.bend` now uses 2^3 blocks in the two large products)

Blocks of rows of C, each with a copy of A and B (`Array.clone`), results in lists written into C at the end. Same correctness (50 batches: 1.6616004 and 7829; epoch: 0.5204771 and 9129).

| 1 epoch | time |
|---|---|
| `Array`, sequential | 11.5 s |
| `Array`, parallel gemm, 2^2 blocks, 8 threads | 7.2 s |
| `Array`, parallel gemm, 2^3 blocks, 16 threads | **6.3 s** |
| `Array`, parallel gemm, 2^4 blocks, 16 threads | 7.5 s |

Distance to PyTorch: 6.3 s against 0.21 s (16 threads, ~30x) and 0.30 s (1 thread, ~21x). What is left is the sequential part (data loading ~2 s per epoch; bias/relu/mask/SGD over ~100 thousand elements): Amdahl's law.

### Exp. 8: the `bend-ml-tensor-array` package and MNIST with the typed API (2026-10-04)

- Published: `bend-ml-tensor-array@0.1.0.0` (MIT, `--verdict` ok, no `@unsafe`). `Mat<r,c>` over a flat `Array<F32>`; `matmul`, `matmul_nt`, `matmul_tn` with parallel blocks; bias, relu, `relu_bwd`, SGD, column sums, `softmax_ce`, `count_correct`. 39 checks against PyTorch (`reference/test_tensor_array.py`, maximum error ≈ 1.4e-6). Imports from BendHub in a clean folder.
- **A shape error in the gradient too:** `tensor-array/tests/bad_grad.bend` (`dW` requested as 128×784 instead of 784×128) does not compile (`docs/shape-error-array-*.txt`).
- `demos/mnist/fast.bend` now uses only the typed API (importing from BendHub): 50 batches 1.6616004 / 7829; **1 epoch 0.5204771 / 9129 in 7.6 s** (the raw-kernels version took 6.3 s: the extra cost is the list <-> Array conversions in the `of_list`/`scale255` wrappers, not yet optimized).
- Bend rules learned: `Mat` is `Type` (affine), so `Maybe<&1, Mat<...>>` and not `&2`; one record `MMul{a, b, c}` per operation solves "return what it read"; a nested `&`/`Tuple` pattern in `match` fails ("annotated term (cannot infer)"), use records with their own `type`.

### Exp. 9: GPT-2 over `Array` and why parallelizing with copies does not pay off in matrix · vector (2026-10-04)

`demos/gpt2/fast.bend`: the matrix · vector products (`matmul_nt` with `n = 1`: qkv, projection, MLP and logits; 124 M multiply-adds per token) over `bend-ml-tensor-array`; attention, LayerNorm and GELU stay in lists. Ids and logits identical to PyTorch's (`reference/test_gpt2.py`, 22 tokens, |Δlogit| ≤ 2e-4).

| GPT-2 small, "The capital of France is", 8 tokens | per token | total |
|---|---|---|
| lists (`gpt2.bend`) | ~3 s | 49.8 s (10 s of loading + 8 tokens) |
| `Array`, products in 2^3 blocks of columns (`par = 3`) | ~1.1 s | 22 s |
| `Array`, sequential (`par = 0`) | **~0.1 s** | **11.1 s** (9 s of loading + 1.2 s for the 8 tokens) |
| PyTorch (CPU, no KV cache): forward pass of 11 tokens, 16 threads / 1 thread | 21 ms / 55 ms | 1.3 s in `gpt2_ref.py` (includes ~1 s of weight loading) |

- **Sequential beats parallel by 10x.** Isolated with `bench/mv.bend` (768×2304, 100 repetitions): sequential 0.76 ms per product (2.3 G multiply-adds/s); `par = 3` 10 ms per product, **the same with 1, 8 or 16 threads**. The cause is cost, not contention: each node of the task tree does an `Array.clone` of the **whole** weight matrix (28 clones per call); cloning costs ~0.1 ns per element and, in matrix · vector, each weight is read only once (~0.4 ns), so copying P times costs more than computing. In matrix · matrix products (MNIST: each weight is read 100 times) the copy is negligible and parallelism wins.
- Future solution (not done): split the weight matrix **without copying**, destructuring `ANode{xs, ys}` into subtrees and giving one to each task. It requires rows aligned to a power of 2 (zero padding, ~1.3 to 1.8x memory).
- Distance to PyTorch: from ~150x per token (v1: 3 s against 21 ms) to **~5x** (v2: ~0.1 s against 21 ms, 16 threads) and ~2x against 1-thread PyTorch (55 ms). **Correction:** an earlier version of this note estimated PyTorch at ~0.15 s per token; that was the total time divided by 8 (it includes loading weights), not the *forward pass*. Bend's total is still dominated by weight loading (9 s against ~1 s).
- Memory: the process reserves ~10 GB of address space while loading (trees of nodes, not contiguous vectors), but the resident peak was 2.3 GB, and 1.5 GB after streaming the blocks into the arrays (WP6; measured with `scripts/peak_rss.sh`). The "~10 GB" in earlier text was the virtual size.

### Final MNIST with the typed API (3 runs, 16 threads; `demos/mnist/fast.bend`, `bend-ml-tensor-array@0.1.1.0`)

| | 1 epoch | 3 epochs (loss / hits) |
|---|---|---|
| v1, lists | 544.3 s | |
| v2, typed `Array`, 16 threads | **6.6 s** (6.6 / 6.7 / 6.6) | 0.5204771 / 9129; 0.27043572 / 9298; 0.2156194 / 9418 |
| v2, typed `Array`, 1 thread | 18.1 s | |
| PyTorch (16 threads) | 0.19 to 0.21 s | 0.520477 / 9129; 0.270433 / 9298; 0.215613 / 9418 |

A ~82x gain over v1; distance to PyTorch (16 threads) ~33x, (1 thread, 0.30 s) ~22x. The same losses and hits across the three epochs.

### Axis 2 (guarantees) and closing v2 (2026-10-04)

- **`bend-ml-bpe-tokenizer@0.1.1.0`** (published): `train_wf` (the table from `train` is always well formed, by induction over `train.go` with the invariant "all ids already used are smaller than the next one", using 4 `Nat` lemmas: `lt_succ`, `lt_ne`, `lt_up`, and list lemmas: `below_has`, `below_up`, `below_cons`, `below_fresh`) and `roundtrip_trained` (a direct consequence: roundtrip for any trained table, no hypothesis). `--verdict` ok. Imported from BendHub in a clean folder, with the law applied.
- The `bpe` README used to say "train has no proof"; now it does.
- Packages in v2: nat-lemmas 0.1.0.0, bpe 0.1.1.0, tensor 0.1.1.0, **tensor-array 0.1.1.0 (new)**, autograd 0.1.0.0. `reference/check_all.py`: 27/27 (quick) and 32/32 (`--full`).
- Pending for Renan: (1) review the tone of the thread and record the video (`docs/launch/`); (2) if you want the GPU, install CUDA 12 at `/usr/local/cuda` and I will measure `!`; (3) the parallel gain in matrix · vector requires partitioning the `Array` without copying (idea in exp. 9) — worth a report to the Bend team: `Array.clone` is O(n) and `Array.fork` is `@unsafe`.
- **Finding for the GPU attempt:** the Bend binary honors the `CUDA_HOME` environment variable (default `/usr/local/cuda`) and only needs `include/nvrtc.h` (plus `cuda.h`) and `lib64/libnvrtc` from that directory, then links with `-lcuda -lnvrtc`. A user-local CUDA 12 toolkit could therefore be tried without sudo. Not done.

### English republication (2026-10-04)

The whole repository was translated to English (documentation, comments, CLI and demo messages, commit messages), so each package was republished with English source comments and README. The proofs and the API are unchanged; every package passes `ALL PROOFS CHECK` and `--verdict`.

| Package | New version | Hash |
|---|---|---|
| `bend-ml-nat-lemmas` | 0.1.1.0 | `0x2bbe4207657ea8b1158567d930651411` |
| `bend-ml-bpe-tokenizer` | 0.1.2.0 | `0xa071a92aabcffe6fc04dc3a60f0096ba` |
| `bend-ml-tensor` | 0.1.2.0 | `0x48e80e20946abebea50e06561806a40d` |
| `bend-ml-tensor-array` | 0.1.2.0 | `0x83d7a8813f8d06d870224fde14ffb05a` |
| `bend-ml-autograd` | 0.1.1.0 | `0x0ed882696c6c048c64c66242a999a426` |

The older versions stay on BendHub (publication is permanent). The demos and benchmarks now import the new versions; `reference/check_all.py --full` is 32/32.

The test inputs that contain accented Portuguese words (`reference/test_bpe.py`, `test_gpt2_tok.py`, `gpt2_prep.py`) were kept on purpose: they exercise multi-byte UTF-8.

Commit history: rewritten on 2026-10-04 to remove the `Co-Authored-By` trailers, translate the messages to English and split the work into small commits (the content of each commit is unchanged; the tags `v0.1.0` and `v1.0.0` point to the equivalent commits).

### Exp. 10: GPU with a user-local CUDA 12 (2026-10-04)

- **Setup works without sudo:** the Bend binary honors `CUDA_HOME`; the NVIDIA redistributable archives `cuda_cudart` 12.9.79 and `cuda_nvrtc` 12.9.86 (headers and `libnvrtc` only) unpacked into `~/.local/cuda12` were enough. The driver 610.57.04 supplies `libcuda`. Steps in `docs/gpu-setup.md`. The guide's `pow2!(26n)` builds (`prog.gpu` is written next to the binary), runs on the RTX 4050 and returns the right value.
- **But the GPU is slower than the CPU for every kernel I tried** (22-thread CPU vs `!` on the GPU, same program, `--gpu off` for the CPU):

| workload (each task builds its own data) | GPU | CPU | GPU / CPU |
|---|---|---|---|
| dot products on `Array`, 32 tasks | 0.40 s | 0.022 s | 18x slower |
| dot products on `Array`, 1024 tasks, k = 20,000 | 3.13 s | 1.00 s | 3.1x slower |
| dot products on `Array`, 1024 tasks, k = 200,000 | 29.6 s | 9.3 s | 3.2x slower |
| dot products on lists, 1024 tasks, k = 3,000 | 18.1 s | 2.5 s | 7.3x slower |
| dot products on lists, 1024 tasks, k = 30,000 | 178.6 s | 24.3 s | 7.3x slower |

  There is no crossover as the work grows: the ratio is flat. The shared-`Array` matrix product (`bench/mm_par.bend` with `par!`) aborts on the GPU with `memory fault`, while it runs on the CPU. The guide itself says GPU work shines on uniform numeric kernels (mandelbrot, n-body) and that data is "managed" memory that faults across PCIe on first touch; our kernels are long sequential loops over heap structures, which is the opposite.
- **First conclusion was too hasty.** Those runs used 32 to 1,024 tasks, but the guide says a `!` call should fan out to ~16,384 leaves (one per lane) and end in *flat* loops (scalars only, tail calls). With a flat numeric kernel and 2^14 leaves (`/tmp/flat.bend`: `spin` over `F32`), the GPU **does win**, and the gap grows with the work per lane (the ~0.2 s fixed cost is NVRTC compilation and start-up):

| 16,384 leaves, flat `F32` loop | GPU | CPU (22 threads) |
|---|---|---|
| 20,000 iterations each (0.33 G total) | 0.217 s | 0.054 s |
| 200,000 iterations each (3.3 G total) | 0.254 s | 0.300 s |
| 2,000,000 iterations each (33 G total) | **0.479 s** | 1.808 s (GPU **3.8x faster**) |

- **What loses is memory-bound work.** 16,384 dot products of 784 elements over lists built before the `!`: GPU 0.79 s vs CPU 0.23 s (whole program, including building the data). Repeating the `!` over the same data (so it is already on the device) costs ~0.05 s per repetition on the GPU against ~0.034 s on the CPU, i.e. still no gain: each list or `Array` element is a dependent pointer load, and Bend's heap is "managed" memory (pages migrate across PCIe on first touch). Our tensor kernels are exactly that shape, so the arithmetic advantage of the GPU never shows.
- **Conclusion:** the GPU path is not broken (compute-bound flat loops run 3.8x faster than the 22-thread CPU), but with matrices stored as lists or `Array` trees, the matrix products are memory-bound and the CPU is the faster target in Bend 2.0.35. The benchmarks in this repository therefore use the CPU. A GPU-friendly matrix product would need data laid out so each lane streams scalars (as in the guide's shader demo), which is a different design from the `Array`-backed `Mat`.

## Stability work for v2.1 (2026-10-04)

Goal: a stranger can clone the repository, reproduce every claim, and see it verified on every push.

- **Reproducibility:** `make setup` installs Bend 2.0.35 (tarball SHA256-checked), Lean 4.34.0 (elan), a Python venv and the MNIST and GPT-2 data without sudo; `check_all.py` fails early if `bend` is not 2.0.35 or `lean` is not 4.34.0. A fresh clone with an empty `HOME` passed `make setup && make check`.
- **CI** (`.github/workflows/ci.yml`, ubuntu-latest, Python 3.13, runner with 4 vCPU and ~15 GB RAM): push, pull request, manual and weekly. Run of 2026-10-04 (`Link the audit guide`): 9 min 21 s in total = toolchain and data cache 33 s, setup 33 s, quick checks 2 min 19 s, full checks 5 min 43 s. All checks pass, GPT-2 included.
- **Checks:** `make check` runs 31 checks (~1.6 min locally); `make check-full` runs 36 (~4.7 min locally, adds GPT-2 and MNIST). They include: the five packages with `--verdict`, no `@unsafe`/`?TODO`, four shape errors that must not compile, tensor and tensor-array against PyTorch (random shapes, all `par` levels), autograd on 120 random expression trees against PyTorch, 80 random BPE corpora against a Python reference, the GPT-2 tokenizer against `tiktoken` on 79 texts (49 fixed with symbols, emoji, CJK, NBSP, plus 30 random Unicode strings), 11 GPT-2 prompts against PyTorch, and the import of each package from BendHub (`test_published.py`).
- **Tested dependency versions** (`reference/requirements.txt` has ranges): Python 3.14.7 locally and 3.13 in CI, numpy 2.5.3, torch 2.14.1 (CPU), tiktoken 0.14.0, safetensors 0.8.0, regex 2026.9.29, requests 2.34.2, clang 22.1.8 locally, Bend 2.0.35, Lean 4.34.0.
- **Proved now:** `cap_ok` (`2^cap_depth(n) >= n`) for the `Array` capacity of `Mat`. What stays trusted: that `Array.new(d)` allocates `2^d` slots. 24 laws in 5 packages (`reference/list_laws.py`).
- **Checked at run time:** `Mat.softmax_ce_checked` and `Mat.count_correct_checked` return `None` when `length(labels) != n`; the BPE CLI and the GPT-2 demos refuse a merges table with an odd number of ids or a reference to an id that does not exist yet (`wf` holds by construction because the CLI numbers the rules).
- **Pre-tokenizer:** it decodes UTF-8 and classifies each code point with a table generated from the `regex` module (`reference/gen_unicode_table.py`, 939 ranges, `demos/gpt2/unicode.bend`); whitespace backs off a whole character. It matched `tiktoken` on every text, including 180 random Unicode strings. Remaining limits: code points above U+1FFFF and invalid UTF-8 count as letters.
- **Memory:** the "~10 GB while loading" figure was the **virtual** size. Resident peak of `fast.bend` was 2.3 GB, and 1.5 GB after streaming 1 MB blocks straight into the arrays (`Mat.fill_at`); loading went from 15 s to 10 s. Output (ids and logits) is unchanged.
- **MNIST timing:** an epoch of the local `tensor-array` and of the published 0.1.2.0 version both took 16.0 s on a loaded machine (load average ~2.5, the 6.6 s figure was taken on an idle machine), so the proved `cap_depth` costs nothing measurable.
- **Republished:** `bend-ml-tensor-array@0.1.3.0`, hash `0xa78e1f1609ed090d0092c5fff6f9bac7`. The usage comment in `tensor-array/main.bend` was updated to 0.1.3.0 after publication (comment only).
- **History:** the repository history was rewritten on 2026-10-04 (English messages, smaller commits, no attribution lines); old clones must be cloned again.

## README and video (2026-10-04)

- The README images are generated, not drawn: `scripts/capture_outputs.sh` stores the real command outputs in `docs/media/outputs/`, `docs/media/shoot.mjs` renders them as terminal screenshots, `docs/media/charts.mjs` builds the charts, the package diagram and the banner from `docs/media/numbers.json`, and `docs/media/render_video.mjs` renders `docs/media/video/scene.html` into a 60 s MP4 with headless Brave and ffmpeg (`make media`).
- Numbers re-measured for them on an idle machine: MNIST epoch 7.0, 7.0, 7.2 s (6.6 s in the original runs; 12.5 s once under load), PyTorch 0.18 to 0.20 s (0.55 s once), so PyTorch is ~35x ahead rather than the ~22 to 33x quoted before; GPT-2 loads in 7 s and generates the prompt plus 8 tokens in 1.2 s.
- The stale label "3 prompts" of the GPT-2 check was fixed: `test_gpt2.py` has always run all 11 prompts.
- The MP4 (~10 MB) is attached to the v2.1.0 release instead of the repository, so it does not stay in the history forever.
- Visual identity (second version, after the first looked like a generic terminal theme): the colours are bend-lang.com's own CSS tokens, the only typeface is a subset of iA Writer Mono S (SIL OFL; renamed "Bend ML Mono" because a modified font may not keep the reserved names "iA Writer" and "Plex"; license in `docs/media/fonts/LICENSE.md`), and the SVG figures embed it so GitHub renders them as designed. Charts use Bend's own style: vertical bars on a linear scale, Bend in violet, the rest in grey, values off the chart hatched.

## v3: answering the launch feedback (2026-10-05)

Plan: `docs/v3-plan.md`. The launch post (2026-10-05) asked: "dfdx already does compile-time shapes?",
"compile times on deeper nets?", and kazzzz520 (Bend-Conv) pointed at copying as the real cost of
parallel work. Plans after v3 (llama.bend, a training framework) are in my private notes.

### Exp. 11: `Bands<r, c>`, matrix · vector in parallel without copying the weights

- **Idea** (Bend-Conv's band storage, typed): keep the weight matrix as a tree of row bands, each band its
  own `Array`. `Array` is a plain ADT in Base (`ALeaf`/`ANode`), so a `match` hands each task its band in
  O(1), with no `@unsafe`; only the input vector (c numbers) is cloned per split.
- **Types:** `BNode{x: Bands<half(r), c>, y: Bands<r - half(r), c>}`, an indexed type that Bend 2.0.35
  accepts (a wrong row count does not compile). Law `half_cover`: `n == half(n) + (n - half(n))`, via
  `half_le` and `add_sub`. Every function that walks the tree carries an erased proof `rr == r` tying the
  row count used at run time to the type (`eq_half`, `eq_rest`).
- **Two traps that kept it sequential** (found by reading the emitted C, `bend X.bend -o x.c`):
  1. **An erased parameter at the end of the parameter list turns the parallel let into two sequential
     calls.** `bmv(+c, -r, b, xp, +rr, -e)` had no join task in the C; `bmv(+c, -r, b, +rr, -e, xp)` has one.
     Minimal repro: `erased_last_{ok,bad}.bend`, linked from the issue (16 leaves of a flat loop: ok 0.054 s → 0.011 s
     with 16 threads; bad 0.053 s → 0.055 s). Reported as
     [bendlang/bend#1374](https://github.com/bendlang/bend/issues/1374); cause and fix in
     [bendlang/bend#1377](https://github.com/bendlang/bend/pull/1377) (merged 2026-10-07; see "Upstream PR for #1374").
  2. **A non-tail recursive helper in the fork tree halves the gain.** `half(n) = 1 + half(n - 2)` called at
     every node: 50257 × 768, 40 products, 16 threads, 0.69 s; the same with a tail loop (or `Nat.div`)
     0.36 s. `half` is now `half.go(n, acc)`, a flat loop.
- **Result** (`bench/mv_bands.py`, per product with the matrix already built; full table with 1, 4, 8 and 16
  threads in `bench/results/mv_bands-2026-10-05.txt`, measured with the list-in/list-out API; the typed
  `Mat<1, c>` API adds a `from_list`/`to_list` per call: 0.39 ms against 0.32 ms in one run on 2304 × 768, 16 threads, 2^4 bands):

| W | `matmul_nt` sequential | `matmul_nt`, par = 3 (clones W) | Bands 2^4, 16 threads | Bands 2^5, 16 threads |
|---|---|---|---|---|
| 2304 × 768 | 0.80 ms | 10.4 ms | 0.32 ms | 0.33 ms |
| 768 × 768 | 0.26 ms | 4.76 ms | 0.16 ms | 0.15 ms |
| 3072 × 768 | 1.07 ms | 23.5 ms | 0.42 ms | 0.40 ms |
| 768 × 3072 | 1.26 ms | 22.7 ms | 0.45 ms | 0.42 ms |
| 50257 × 768 | 25.1 ms | 337 ms | 6.1 ms | 4.5 ms |

  2 bands never helped (the same time as 1); 4 bands give ~1.6x on 4 threads; 16 to 32 bands give 2.1x to
  5.6x. Small products are dominated by waking the threads.
- **Bit-identical:** each band runs the same dot-product kernel as `matmul_nt`, so `Bands.matvec` equals
  `Mat.matmul_nt(1n, ..)` bit for bit (`reference/test_tensor_array.py` checks it on 15 shapes and all depths),
  and GPT-2's 11 prompts give the same ids and the same logits as v2.1, digit for digit.
- **Loading:** streaming 1 MB blocks through `Bands.fill_at` cost +1.2 s on the 48 layer matrices (a block
  that crosses a band boundary is walked by both bands; ~720 crossings), while the logits matrix (15
  crossings) was unaffected. The demo now reads each band from its own range of the file (`load_tree`,
  `get_band`), so no block crosses a boundary.
- **Published:** `bend-ml-tensor-array@0.1.4.0`, hash `0x1e52188e4a40cfe41a87f1688743dff4`.
- **GPT-2** (`demos/gpt2/fast.bend`, weights in 2^4 bands): "The capital of France is" + 8 tokens, 13 forward
  passes. The machine had background load (an Android emulator and a Gradle daemon), so v2.1 and v3 were run
  alternately, 5 times each (`bench/results/gpt2-v21-vs-v3-2026-10-05.txt`):

| | v2.1 (`Mat`, sequential) | v3 (`Bands`), 16 threads | v3 (`Bands`), 1 thread |
|---|---|---|---|
| 13 forward passes, median | 1.7 s | 1.4 s | 1.9 s |
| per token | ~0.13 s | ~0.11 s | ~0.15 s |
| loading (noisy) | 10-12 s | 8-12 s | 8-12 s |

  In a quieter moment earlier the same comparison gave 1.2 s against 0.7 s (~0.09 s against ~0.054 s per
  token). On one thread v3 is ~12% slower: the typed API converts y to a `Mat` and the demo converts it back
  to a list, and the bands' lists are appended at every node. The README keeps the v2 numbers until an idle
  re-measure.

### Shape checking with run-time sizes (answer to "dfdx already does this?")

dfdx (Rust, const generics; last release v0.13.0, July 2023) checks constant shapes at compile time and
falls back to `assert_eq!` at run time once a size is a `usize` (matmul, `reshape_like`). New examples:
`examples/symbolic_reshape.bend` (n from the command line, `Mat<n, 6>` → `Mat<n·2, 3>` with
`mul_assoc` as the proof, for every n), `symbolic_reshape_bad.bend` (`Mat<n, 5>`: no proof, does not
compile) and `square_transpose_bad.bend` (a 768 × 768 weight used as `X·W` instead of `X·Wᵀ`: compiles with
constant sizes, does not compile when the layer is written for any `d_in`, `d_out`). All in `check_all.py`.
README section 01 has the comparison with links to dfdx's source.

### Compile times (answer to "how bad do compile times get on deeper nets?")

`scripts/compile_times.py`, table in `bench/results/compile-times-2026-10-05.md` (the machine was not idle):
checking takes 0.22 s for 8 distinct typed layers and 0.27 s for 128; the build (mostly clang) 1.1 s and
4.7 s. GPT-2 checks in 0.38 s and builds in 5.5 s.

### Corrections

- The README said GPT-2's logits match PyTorch "within 2e-4" on 11 prompts. That bound came from v1's
  3 prompts; over the 11 prompts the largest difference is 5.8e-4 (`import numpy as np\n\n`), in v2.1 and v3
  alike (logits are of order 100; the test's tolerance is 5e-2). Fixed in the README, `docs/AUDIT.md` and
  `demos/gpt2/BENCHMARK.md`.

### Upstream drafts (Renan posts them)

- The compiler bug above, with the repro. Posted as
  [bendlang/bend#1374](https://github.com/bendlang/bend/issues/1374); fix in [#1377](https://github.com/bendlang/bend/pull/1377).
- [bendlang/bend#1376](https://github.com/bendlang/bend/issues/1376): a read-only `Array` borrow that does not need `@unsafe`
  (`Array.fork`, the answer to #885, is `@unsafe`, and `--check-only` then reports
  `SOME PROOFS FAIL: 1 def relies on unsafe or foreign code`).

## v3.1 (2026-10-06)

Plan: `docs/v3.1-plan.md`. From now on work happens on the `devel` branch; `main` only receives releases
through a pull request, and tags are made on `main` (rule in `CLAUDE.md`).

### Exp. 12: loading GPT-2's weights

v3.0 profile: `wte` (38.6 M numbers) 1.9 s, the 12 layers (85 M) 4.8 s, ~50 ns per number, spent turning
1 MB blocks into a list of bytes, then a list of `F32`, then writing the array.

- **Decoding straight into the array** (`fill_bytes` in `demos/gpt2/fast.bend`: 4 bytes → `F32` → `Array.set`,
  no intermediate `F32` list): load 5.1-5.6 s → 3.8-4.3 s, alternated runs, the same machine state (-25%).
- **`IO.fork` does not parallelize pure work (negative result).** Loading the 12 layers with one `IO.fork`
  each, joined in order, took 6.6-7.1 s instead of 5.1-5.6 s, the same with 1 and 16 threads. A minimal test
  (`io_fork_parallel.bend`, linked from the issue below: 4 forks of a flat loop of 4 G steps seeded at run time): 1.86 s with 1 thread,
  1.73 s with 16, user time equal to real time. In Bend 2.0.35 `IO.fork` interleaves computations on one core;
  the guide's "each runs its pure code (in parallel, on every core)" does not hold across forks. Parallelism
  across cores comes from parallel lets in pure code. Reverted; reported as
  [bendlang/bend#1375](https://github.com/bendlang/bend/issues/1375).
- **Size check at the boundary:** every weight file must hold exactly `r*c*4` bytes (`check_size` with
  `File.size`), otherwise the program stops: `h3.fw.bin: expected 9437184 bytes, found 1000000; run
  reference/gpt2_prep.py --split again` (tested with a truncated copy in a temporary tree of links).

### The one-thread regression of v3.0, fixed

On one thread v3.0 was slower than v2.1 (36 forward passes: 5.2 s against 4.7 s). Two causes: the typed API
converts `y` to a `Mat` and the demo back to a list (`Bands.matvec_l` removes that: 5.0 s), and the bands
themselves (their results are appended at every node and `x` is cloned per node). With 2 threads or fewer
the demo now uses one band (`depth_for(IO.thread_count())`), which runs exactly v2.1's kernel: 4.8 s against
4.7-5.0 s for v2.1. With 16 threads: 3.6-3.8 s (v3.0: 3.8-4.2 s; v2.1: 4.7 s). Over 36 forward passes the
attention over the key/value cache, still in lists, takes a growing share, so the end-to-end gain is smaller
than the per-product gain. `bench/results/gpt2-v31-2026-10-06.txt`. The 11 prompts give the same ids and
logits as v3.0 and v2.1, digit for digit.

### Laws: one band yes, the whole tree not yet

- Proved (`bend-ml-tensor-array@0.1.5.0`): `leaf_len` (the kernel of a band puts one number per row on its
  list), `band_len` (a band of `rows` rows gives `rows` numbers), and the helper `join_len` (joining two halves
  adds their lengths). 27 laws in 5 packages.
- **Open:** "`Bands.matvec_l` gives exactly r numbers". The induction applies `join_len` to the two recursive
  results and needs the induction hypotheses about the same calls; that mentions each band's `Array` twice at
  run-time positions, and the affine checker refuses it (`x2 (consumed more than once)`, even in the rewrite
  motive). Erased copies do not help: a rewrite needs a non-erased proof, and an erased scrutinee may only be
  matched "in a dead region". Covered by tests (20 shapes, all depths, every number).
- A trick that worked: pass the expression that mentions the arrays only in an erased argument (the length
  `-s` of `len_step`, `succ_out`, `zero_out`) and the arrays themselves once.

### Robustness

- `reference/check_all.py` compiles `tensor-array/tests/par_bands.bend` to C and requires the join task of
  `bmv` (`FID_..._BMV_J..`). Checked against a mutant with the erased parameter last: no join, the check fails.
- `reference/test_tensor_array.py`: 280 checks, now with empty bands (r = 3, d = 5), one row, one column,
  blocks of one number, a block larger than the matrix, and `matvec_l` equal to `matvec` bit for bit.
- `make bench` writes `bench/results/mv_bands-<date>.txt` and `compile-times-<date>.md`.
- CI pinned to `ubuntu-24.04`, actions on Node 24 (`checkout@v7`, `setup-python@v7`, `cache@v6`,
  `upload-artifact@v7`), and it runs on `devel` too.
- Published `bend-ml-tensor-array@0.1.5.0`, hash `0x8c5737e1fd0b5ceef704ad97770f38ee`.

### Not done

- An idle-machine measurement: Renan's Android emulator and Gradle daemon ran the whole session (load average
  1-4), and they are his to close. The README chart keeps v2's numbers; `make bench` on an idle machine, then
  `docs/media/numbers.json` and `make media`, is the remaining step.
- Cheaper concatenation (a tree of lists flattened once): not needed once one thread uses one band.
- Loading in parallel: needs a pure parallel decode (for example splitting a band's `Array` by its `ANode`
  halves and decoding each half in a parallel let); not tried in v3.1, see exp. 13.

### For Renan to post upstream (all three posted on 2026-10-06; see "Upstream issues opened" below)

- The parallel let made sequential by an erased last parameter:
  [bendlang/bend#1374](https://github.com/bendlang/bend/issues/1374), fix in [#1377](https://github.com/bendlang/bend/pull/1377).
- A read-only `Array` borrow without `@unsafe`:
  [bendlang/bend#1376](https://github.com/bendlang/bend/issues/1376).
- `IO.fork` does not run pure work on several cores (exp. 12), although the guide says it does. Reported, with
  the repro, as [bendlang/bend#1375](https://github.com/bendlang/bend/issues/1375).

### v3.1 measurements added at the end (2026-10-06)

- `bench/results/mv_bands-2026-10-06.txt` (not idle, load 2-4): the list API (`matvec_l`) is a little faster
  than the typed one with bands (50257 × 768, 2^5 bands, 16 threads: 5.1 ms against 6.7 ms). With **one band**,
  on the 50257-row logits matrix, `matvec_l` takes 29.6 ms against 23.5 ms for `Mat.matmul_nt` (~25% slower; ~1%
  on the smaller matrices). It is the residual one-thread cost (36 forward passes: 4.8 s against 4.7 s). Not
  investigated; probable cause: the 50k-number result built as a list and reversed, against array writes.
- Peak resident memory (`scripts/peak_rss.sh`, "Hi" + 1 token, 16 threads): v2.1 1462 MB, v3.0 895 MB,
  v3.1 903 MB. The peak *virtual* size of v3.1 is 41 GB (v2.1 and v3.0: 10.6 GB): address space reserved, not
  memory used; cause not investigated.
- `IO.fork` control: the same loops as parallel lets scale (1.69 s → 0.85 s); `io_fork_parallel_control.bend`, linked from #1375.

### Upstream issues opened (2026-10-06, by Renan)

- [bendlang/bend#1374](https://github.com/bendlang/bend/issues/1374): an erased last parameter makes a parallel let sequential.
- [bendlang/bend#1375](https://github.com/bendlang/bend/issues/1375): `IO.fork` computations run their pure work on one core (not a duplicate of #831, which was about parallel lets after closure calls and is fixed in 2.0.13).
- [bendlang/bend#1376](https://github.com/bendlang/bend/issues/1376): a read-only `Array` borrow without `@unsafe`.

### Upstream PR for #1374 (2026-10-07, by Renan)

- [bendlang/bend#1377](https://github.com/bendlang/bend/pull/1377) (from `nuxyel/bend`, branch
  `fix/1374-erased-last-fork`), announced on [#1374](https://github.com/bendlang/bend/issues/1374#issuecomment-6030940652).
  #1375 and #1376 stay with the Bend team.
- **Merged** 2026-10-07 12:29 UTC as `f76c251a`, approved by a maintainer with no requested changes; the diff
  is the one submitted, and #1374 is closed. Not in a release yet: 2.0.36 was cut before the merge, so
  bend-ml stays on 2.0.35 with its workaround until a release carries the fix.
- **Cause** (found with temporary logs in `anf`, `bend2/comp.ts`): `anf`'s `spine` cut the call prefix before
  every argument, live or erased. In `tree(q, i, z)` with `z` erased, the prefix `tree(q, i)` already carries
  every live argument, so `term_spine` reads it as a complete call; `anf` cut it into a sequential
  `h = tree(q, i)`, and the parallel let's values became plain variables (continuations, no join). With the
  erased parameter in the middle, the prefix before it is not a complete call, so nothing was cut.
- **Fix** (5 lines, +9 ttok, `comp.ts` 63,858 of its 64,000 cap): only a live argument over-applies a call, so
  the prefix is cut only before one. Side effect: a tail call into a non-flat def with an erased last
  parameter is a tail call again (`Word.add_comm.go` → `Word.add_comm.arm` lost 8 continuations).
- **Measured** (this machine, main 0ad47fc): the #1374 repro 1.013 s → 0.169 s on 16 threads; bend-ml's `bmv`
  with `-e` last gets its join (`BMV_J27`). No regression found: C/JS/.mjs/binaries for all 1,659 files under
  Bend's `tests/`, `bench/runtime/` and `demos/` byte-identical except `proof/word_add_comm` and one renamed
  local; the three lanes print the same on all 1,593 tests; the 17 runtime benches build identical binaries
  (SEQ 0.999, PAR 1.004 geomean); compile time 1.007; checker benches 0.97-1.00. Cluster gates not run.
- **Test** `tests/compile/fork_erased_last.bend`: its C gains the join, but stdout can't see a fork, so it does
  not catch a revert (said in its header and in the PR, following Bend's review practice).
- Once a Bend release carries the fix, bend-ml's workaround (a runtime parameter after `-e` in `bmv`) is no
  longer needed, but the CI check on the join stays; a version bump goes in this file (CLAUDE.md rule 1).

## Upstream outcome (2026-10-08)

- [bendlang/bend#1375](https://github.com/bendlang/bend/issues/1375) closed by
  [#1415](https://github.com/bendlang/bend/pull/1415), a guide change, not a scheduler change: IO computations
  take turns on one event loop, `IO.fork` returns a result channel and is not a CPU-parallel job, and pure work
  goes on several cores only through parallel lets. The maintainers re-ran our repro: 4 forks 1.79 s with 1 and
  16 threads, the same jobs one after another 1.80 s, two parallel lets 0.90 s with 16. So parallel loading
  has to be a pure parallel decode (exp. 13).
- [bendlang/bend#1374](https://github.com/bendlang/bend/issues/1374): fixed by
  [#1377](https://github.com/bendlang/bend/pull/1377), merged 2026-10-07; 2.0.36 (2026-10-07 04:53 UTC) was cut
  before the merge, so it waits for the next release.
- [bendlang/bend#1376](https://github.com/bendlang/bend/issues/1376) (read-only `Array` borrow): open.

### Exp. 13: a pure parallel decode for loading (negative, 2026-10-08)

With `IO.fork` ruled out (#1415), the remaining route was to read the bytes sequentially and decode them in
parallel lets. Measured on this machine (load average 1.5-2.2, background load), "Hi" + 1 token, the load
time printed by `demos/gpt2/fast.bend`, alternated runs; prototypes in `.scratch/e13/` (not committed).

- **Where the time goes.** A variant that walks each 1 MB block 4 bytes at a time without building any `F32`
  or writing the array loads in 4.2-5.0 s, the same as the real loader (4.1-5.1 s). Building the numbers and
  `Array.set` cost next to nothing; the cost is producing and walking the byte lists (`File.read_at` builds a
  `List<U32>` with one cons per byte in C, `io_list`). A variant that drops each list unread is much slower
  (11.3-13.8 s): erasing a 1 M-cell list costs more than walking it.
- **Two-phase loading** (`load_tree` reads the byte blocks of every band of a subtree into a tree shaped like
  the bands, then `decode` fills the bands with a parallel let per node; a subtree is split while its bytes
  exceed a budget). The C has the join (`FID_DECODE_J404`). Load times: budget 4 MB 4.8-5.2 s with 1 thread,
  5.7-5.9 s with 16; 16 MB 4.7-5.2 s / 5.2-5.4 s; 64 MB 5.0-5.2 s / 4.9-5.5 s. Current loader: 5.0-5.2 s /
  4.2-4.7 s. Peak resident memory with 64 MB: 1725 MB (current: 894 MB).
- **Conclusion:** no gain and twice the memory, so the stop criterion of the plan applies; the demo keeps the
  streaming loader. The walk that a parallel decode can split is a small part; the per-byte list built by the
  host and held across the IO steps is the cost. The lever left is upstream: a read that gives denser data
  (for example `File.read_at` into an `Array<U32>`, or 4 bytes per `U32`). An idea, not a draft yet.

### Bend main checked ahead of the release (2026-10-08)

- `make check-full` against Bend main `60fa05d` (2026-10-08, carries #1377; run with `bun bend2/main.ts`
  through a copy of `check_all.py` whose `BEND` points at it and whose version pin is skipped): **43/43 ok**,
  including the C join check of `bmv`, GPT-2 against PyTorch on 11 prompts and `--verdict` on every package.
  Nothing to fix before the bump.

### Checklist for the bump to the release that carries #1377

1. Read the release notes and `bend guide` for changes; `bend update`, then `bend version`.
2. `scripts/setup.sh`: `BEND_VERSION` and the two SHA256 sums (from the release's checksums).
3. `reference/check_all.py` (`check_toolchain`), `.github/workflows/ci.yml` (step name), the README badge and
   setup line, the `Bend:` line of each package README, CLAUDE.md rule 1 and the pitfalls title, this file's
   "Pinned version".
4. CLAUDE.md pitfall and README section 05: the erased-last-parameter bug becomes history (fixed in the new
   version); the C join check stays.
5. `make check-full`, `make bench` and the GPT-2 timings on an idle machine; a short entry here.
6. Packages: republish only if their source changes (the `Bend:` line alone is not a reason); then the
   release PR `devel` → `main`, tag `v1.2.1` on `main` (numbering: `docs/VERSIONING.md`).

### Idle measurement (2026-10-08, pending since v3.1)

Nothing else running (I closed Brave first), on AC power, `performance` profile; the load average of
1.2-1.5 comes from the runs themselves.

- GPT-2, 36 forward passes, alternated 5 times (`bench/results/gpt2-idle-2026-10-08.txt`): v2.1 load 5-7 s,
  1 thread 4.9-5.3 s, 16 threads 4.8-5.2 s; v3.1 load 3.8-5.4 s, 1 thread 5.2-5.5 s, 16 threads 3.7-4.3 s. On one
  thread v3.1 is 3-6% slower than v2.1 here (under load on 2026-10-06 it looked equal: 4.8 against 4.7 s).
- `make bench` (`mv_bands-2026-10-08.txt`): within a few percent of the 2026-10-06 numbers taken under load;
  logits 50257 × 768 sequential 31.8 ms, list API with 2^5 bands on 16 threads 5.5 ms. Compile times
  (`compile-times-2026-10-08.md`) are lower than under load: 128 layers check in 0.14 s and build in 3.3 s.
- Peak resident memory of the current demo: 894 MB (`scripts/peak_rss.sh`).
- README, `demos/gpt2/BENCHMARK.md` and `docs/media/numbers.json` updated (the figure now says 27 laws).

## Renumbering of the releases (2026-10-09)

My call: a major version must mean a large change in what bend-ml is, not every big step. The rule and
the old → new table are in `docs/VERSIONING.md` (v2.1 → v1.0, v3.0 → v1.1, v3.1 → v1.2; the next is v1.2.1).
New tags on the same commits; the GitHub releases moved to them with a "formerly" line; the old tags stay, and
the old `v1.0.0` is the only tag that moved (to the old v2.1.0 commit). The old `v2.1.0` tag keeps a pre-release
with only `bend-ml.mp4`, so posted links to the video still work (both URLs checked: 200). Dated entries in this
file keep the names they were written with.

From here on this file is written in the first person (I measured, my call), like the README; the entries
above keep "Renan" as they were written.

### Exp. 14: the one-thread gap against v1.0 (2026-10-09)

v1.2 (old v3.1) was 3-6% slower than v1.0 on one thread, although with ≤ 2 threads it uses one band, which was
meant to be v1.0's kernel. My earlier guess (`matvec_l` on the logits matrix) did not hold: the idle per-product
bench shows the list API with one band within a few percent of `Mat.matmul_nt`, worth ~1 ms of the ~7 ms per pass.

- **Harness** (`.scratch/e14/`, not committed): local copies of each demo printing times in ms, alternated runs,
  one thread pinned to a performance core with `taskset -c 3`. Unpinned, two copies of the same binary differed
  by 1.7% and runs spread 10% (the 155H mixes P- and E-cores); pinned, the spread is ~1-2%.
- **Bisect**, each variant puts one v1.0 piece back into the v1.2 demo (36 passes, 1 thread, median of 5):
  v1.0 4856 ms, v1.2 5134; loader of v1.0 (`get_mat`, `Mat.fill_at`) 5165; no `Array.clone` of `x` on one band
  5154; `Mat.read_row` for the embedding 5165; **products through `Mat.matmul_nt` 4961**. Only the products move it.
  Products through `matmul_nt` for the logits only: 4956; for the layers only: 4924. The two effects do not add
  up (both: 4913), and putting a single 1 × 1 `matmul_nt` in the program off the hot path gives 5161, so most of
  the gain comes from the kernel itself (writing into an `Array`, then `read_l`), not from code layout.
- **Fix** in `bend-ml-tensor-array@0.1.6.0` (hash `0x793d6e22f8bd33acb2636b33544424bc`): `bv_mat` runs `gemm`
  with n = 1 into a fresh `Array` and reads it back (`bv_gemm`, `bv_g`, `bv_g2`); `bv_rows`/`bv_leaf` are gone.
  The laws were proved again over the new code: `leaf_len` (reading `m + 1` numbers back gives `m + 1`, by
  induction on `m`), `band_len` (a band of `rows` rows gives `rows` numbers; `g_len` opens the single-constructor
  `G` so the gemm's result need not be computed). 27 laws, `--verdict` ok. A first try with
  `Nat.sub(1 + p, 1)` did not reduce to `p` in the checker; passing `p` directly fixed it.
- **Results** (one session, idle, `bench/results/gpt2-versions-2026-10-09.txt`): 1 thread v1.0 5168, v1.1 5777,
  v1.2 5509, v1.2.1 5280 ms; 16 threads v1.0 5198, v1.1 3986, v1.2 3815, v1.2.1 3689 ms; load and resident peak
  unchanged (932 MB). Per product (`mv_bands-2026-10-09.txt`): 16 threads, 2^4 bands, list API 19-32% faster;
  one band within noise. Same ids and logits; 280 tensor-array checks bit for bit.
- **Open:** ~2% on one thread against v1.0. Skipping the clone of `x` gave 0.6%, within noise.
- A correction: I first read a drop of the peak *virtual* size (41 GB → 10.6 GB) as an effect of the fix; it came
  from a shorter prompt. With the same prompt v1.1, v1.2 and v1.2.1 all reserve 41 GB.

## Next: llama.bend (2026-10-09)

I started step 1 of my plans after v1.2 in its own private repository, `nuxyel/llama.bend`: SmolLM2-135M in
Bend, using `bend-ml-tensor-array@0.1.6.0` and `bend-ml-bpe-tokenizer@0.1.2.0` from BendHub. Its findings live in
its own `NOTES.md`; bend-ml's README will mention it when it goes public.

## Leads from Stelliferous v0.0.2 (2026-10-10)

kazzzz520 renamed Bend-Conv to Stelliferous and published v0.0.2 on BendHub (`stelliferous@0.0.2.0`;
[post](https://x.com/kazzzz520/status/2108962063846645902), repository read at `ad83301`). YOLOv5n forward in
110 ms on one thread and 43 ms on four (PyTorch 49 and 15 ms; EPYC 9B45, Bend 2.0.36, Clang 19). I quoted it
([post](https://x.com/nuxyel/status/2108968007506513990)). Nothing below is measured on bend-ml yet; each item is
a lead to test, with where it comes from.

1. **Leaf work as a fork-free task** (their `docs/toolchain_rules.md`, rule H4). In the grow turn a worker that
   reaches a leaf inlined into the forking recursion runs that whole leaf there, so four leaves take the time of
   two. Their remedy: the parallel let calls a def that neither forks nor calls a closure (bit 2 of its row in
   the `FID_T` table; their `scripts/toolchain_rules/fork_flags.py` prints it), with the hot loop in a flat def
   one level below (rule F6: a def called directly by a parallel let becomes a task, so its loop is a worklist
   self-jump, not a C loop). They measured 171 → 121 ms at four threads. This may explain exp. 11's "2 bands
   never helped" and the 1.6x of 4 bands on 4 threads. Test: read `bmv`'s emitted C for which tasks are fork-free
   and where the band loop sits, move the leaf behind a fork-free def, rerun `bench/mv_bands.py` at 2, 4 and 16
   threads with 2^1 to 2^5 bands; bit-identity must hold since the kernel does not change.
2. **Clang vectorizes 8-wide records** (their `lib/tensor_lanes.bend`, `Tile8`). There is no SIMD type in Bend;
   they read 8 values into a flat record, write the 8 operations out, and write them back, compiled with
   `-O3 -march=native -ffp-contract=off`. Their GEMM is 4 output channels by 8 positions with local
   accumulators. Test on `gemm`'s inner dot: 8 partial sums instead of one. It changes the summation order, so
   `Bands.matvec` stays equal to `Mat.matmul_nt` only if both change together, and the PyTorch comparisons must
   stay within their tolerances. First check which C flags `bend` passes and whether they can be set.
3. **Inlining of small `spin_N` chains** (rule F7) and **shared constructors** (G2, G3): a helper inlined in a
   small program can become a real call per element once more operations are linked, and a value used twice can
   make every constructor of its type shared. Every build prints `N of M constructors shared`; record it for the
   GPT-2 demo and the bench.
4. **Own `exp`/`tanh`/`log` in F32** (their `lib/math_fp32.bend`): Cephes/Chebyshev polynomials with F32
   coefficients, special cases by bit selection, checked against MPFR over every F32 input (max 0.8 ULP for
   `exp`, 1.06 for `tanh`; their GELU is not accurate yet). For bend-ml: softmax and GELU that do not depend on
   the C library, and the same exhaustive check (2^32 inputs) for any scalar function I write.
5. **Multi-file packages on BendHub**: users import one file of a package, `stelliferous@0.0.2.0/tensor_f32.bend`.
   My rule "a publishable package is one file" came from the missing re-export; importing each file directly
   avoids it. Worth trying for llama.bend before its files grow.
6. **`.npy` loading** (their `lib/tensor_file.bend`): blocks of 16384 values through the official `File` effects,
   bytes gathered into little-endian words. Exp. 13 found the per-byte list to be the cost of my loader, and
   this reads the same lists, so I expect the same limit; time it on GPT-2's weights before adopting anything.
7. **Bend 2.0.36** (released 2026-10-07 04:53 UTC) does **not** carry #1377 (merged 12:29 UTC the same day), so
   the bump checklist above still waits for the next release. 2.0.36 does change the scheduler ("the work pass
   after a grow runs each lane's own ring", bendlang/bend#1132), which touches lead 1; measure on it before
   drawing conclusions from 2.0.35 alone.

## Testing the Stelliferous leads on Bend 2.0.35 and 2.0.36 (2026-10-10)

Setup: Bend 2.0.36 installed next to 2.0.35 (release tarball, SHA256 checked against the release; run through a
wrapper that sets `HOME` to `~/.cache/bend-2.0.36/home`, since the `bend` binary reads `~/.bend` and not
`BEND_HOME`). The scripts now take `BEND_BIN` (every `reference/` and `bench/` script) and `BEND_PIN`
(`check_all.py`). Brave was open during the runs (load average 0.5-3, mostly from the builds); every comparison
alternates its variants in the same session.

- **2.0.36:** `BEND_BIN=… BEND_PIN=2.0.36 make check-full` passes 43/43, `--verdict` included. It still compiles
  with `clang -std=c11 -O3` (no `-march`), and per-product times match 2.0.35 within noise (tables below).
  Base gains `Poll` and the `try_` channel and socket operations, and `Chan.send` now answers a `Result`; none of
  it touches bend-ml.

### Exp. 15: the leaf as a fork-free task (lead 1, negative)

- **Diagnosis:** in the C of `tensor-array/tests/par_bands.bend` the only task of the product is `BMV`, marked
  "may fork", with the leaf's `gemm` inlined in it: the shape rule H4 warns about. Fork flags read with
  Stelliferous's `scripts/toolchain_rules/fork_flags.py`.
- **Change tried:** a node whose two bands are leaves calls `bmv_leaf` (a def that neither forks nor calls a
  closure) in its parallel let; the C then shows `BMV_LEAF` as fork-free on both versions, and the leaf pair no
  longer clones `x`. Proofs unchanged.
- **Result** (`bench/results/exp15-leaf-task-2026-10-10.txt`, list API, 1/2/4/8/16 threads, 2^1 to 2^5 bands,
  three shapes, both versions; then the logits product with 60 products and 7 runs): old and new agree within
  ~2% everywhere. The old kernel already scaled: 768 × 768 with 2 bands goes 0.288 → 0.178 ms on 2 threads, and
  the logits product with 4 bands on 4 threads takes ~7 ms against ~26 ms on one. The effect H4 describes does
  not show in this kernel; I did not find why. Change reverted, so the package does not change.

### Exp. 16: shared constructors and inlining (lead 3, nothing to fix)

C of `demos/gpt2/fast.bend` (both versions): 128 `spin` functions, all `INLINE`, none `FAR`. 33 of them call
`ctr_take` (a match on a shared value); the ones with F32 work are list folds (a sum, a sum of squares) over
vectors of 768 or 3072 numbers. The inner loop of `dotg` has no `ctr_take`. Bend 2.0.35 does not print a
"constructors shared" line; that line comes from Stelliferous's own launcher.

### Exp. 17: the dot product with rotating accumulators (lead 2)

- **Change tried:** `dotr` keeps 4 (or 8) partial sums and rotates them at every step, so each one gets every
  4th product; the end sums them pairwise. Still one tail-recursive def; `dotg` calls it, so `gemm`,
  `Mat.matmul_nt` and the bands all use it and stay equal to each other.
- **Per product** (`bench/results/exp17-dot-accumulators-2026-10-10.txt`, 5 runs; "native" is the emitted C
  compiled by hand with `-march=native`, a ceiling that users of `bend` do not get):

| W | bands, threads | current | 4 accumulators | 8 accumulators |
|---|---|---|---|---|
| 768 × 768 | 1, 1 | 0.283 ms | 0.249 | 0.308 |
| 2304 × 768 | 1, 1 | 0.796 | 0.701 | 0.849 |
| 2304 × 768 | 2^4, 16 | 0.233 | 0.172 | 0.209 |
| 50257 × 768 | 1, 1 | 24.4 | 23.4 | 25.3 |
| 50257 × 768 | 2^4, 16 | 4.22 | 3.61 | 3.78 |

  `-march=native` did not help any variant: the loop is bound by the array access of every element (the
  `blk_loc` check, the index mask, the read), not by the vector width.
- **GPT-2** (36 passes, alternated 5 times; one thread pinned with `taskset -c 3`): 1 thread 4914 → 4686 ms
  (median, -4.6%); 16 threads 3798 → 3812 ms (no change).
- **Numbers:** the 11 prompts give the same ids and text, and the logits move closer to PyTorch: the largest
  difference drops on 9 of the 11 prompts (for example 5.8e-4 → 2.8e-4, 2.0e-4 → 8e-5). The summation order
  changes, so the logits are no longer bit for bit those of v1.2.1.
- **Adopted** (my call, 2026-10-10) with four accumulators, in `bend-ml-tensor-array@0.1.7.0`, together with the bump to
  Bend 2.0.36. Before that call: Short term: -5% on one thread, nothing on 16 for GPT-2, logits closer to
  PyTorch. Medium and long term: llama.bend and a training framework would inherit the kernel, and any future
  proof about the dot product's value would be about this order.

### Lead 4: our own exp and tanh (closed for speed)

Replacing GELU by the identity in a copy of the demo changes 36 passes on one thread from 4832 to 4803 ms
(medians of 5, within noise), and softmax runs over at most 36 positions. Neither is worth replacing for
speed; an own `exp`/`tanh` would only matter for results that do not depend on the C library.

### Lead 5: BendHub packages with several files (confirmed)

`import stelliferous@0.0.2.0/math_fp32.bend as M` works on 2.0.35: BendHub stores the whole package directory
(`~/.bend/lib/<hash>/` holds all of its `.bend` files) and the file's own `./` imports resolve inside it. A
package can have several files; what Bend lacks is re-export, so a user imports each file they call.

### Lead 6: Stelliferous's `.npy` loader (no gain)

`load_npy` of a 50257 × 768 F32 array (154 MB) takes 4.7-5.3 s, about 30 MB/s. My GPT-2 loader reads the
498 MB of weights in ~4.2 s, about 120 MB/s, so there is nothing to take for loading.

### Idle measurement for v1.2.2 (2026-10-11)

Nothing else running (one terminal session), AC power, `performance` profile. The 0.1.7.0 candidate is the
`tensor-array` source of `c2c12d9`, imported locally (it is not published yet); the bench and the demo point to it
through copies in `.scratch/`.

- **GPT-2** (`bench/results/gpt2-v122-2026-10-11.txt`), v1.2.1 kernel and candidate, each built with Bend 2.0.35
  and 2.0.36, alternated: 16 threads (7 runs) 3678 / 3671 ms for v1.2.1 and 3564 / 3516 ms for the candidate;
  1 thread pinned (5 runs) 4962 / 4920 and 4677 / 4678 ms. So 2.0.36 times like 2.0.35, and the candidate is
  4-5% faster on both thread counts. Peak resident 932 MB (v1.2.1: 936 MB). A first batch of 5 runs right after
  the builds gave 4161 against 4058 ms on 16 threads, with a wide spread (min 3626); I left it out and reran with
  more runs.
- **Per product** (`bench/results/mv_bands-2026-10-11.txt`, against `mv_bands-2026-10-09.txt`, different
  sessions): `Mat.matmul_nt` on one thread 5-12% faster (logits 31.6 → 27.9 ms); list API with 2^4 bands on 16
  threads 10-21% faster (logits 4.0 → 3.2 ms).
- **Compile times** (`bench/results/compile-times-2026-10-11.md`, Bend 2.0.36): 128 layers check in 0.13 s and
  build in 3.3 s, as on 2.0.35.
- README, `demos/gpt2/BENCHMARK.md` and `docs/media/numbers.json` updated (the charts do not show the Bend version,
  so the media were not rendered again).
- **Published:** `bend-ml-tensor-array@0.1.7.0`, hash `0x373e5f0e1b2ccdc5e9e1fe2004c1644c` (2026-10-11). The GPT-2 demo,
  `bench/mv_bands*.bend` and the README table now use it; `test_published.py` reads the version from the README.

## Evidence run of every release (2026-10-11)

I measured every release from v0.2.0 to v1.2.2 in one session, next to PyTorch, NumPy, llama.cpp, llm.c, candle and dfdx,
with one protocol. Harness, raw data and report are kept privately (material for a paper). Every release gives the same GPT-2 tokens as PyTorch; the worst logit
difference is 5.82e-4 from v0.3 to v1.2.1 and 3.20e-4 in v1.2.2; the law count goes 21, 23, 24, 25, 27, 27, 27, and every
package of every release passes `--verdict`.

- **Debt: `demos/mnist/train.bend` has not type-checked since v0.3.** It imports `bend-ml-tensor@0.1.2.0`, while
  `bend-ml-autograd@0.1.1.0` was published against `bend-ml-tensor@0.1.0.0`, and Bend treats the two `Mat` types as
  different types (`expected 0xf983…/main.Mat<784n, 128n>, observed T.Mat<784n, 128n>` in `s5`). No check builds it, so
  nothing caught it; `demos/mnist/README.md` still calls it the kept baseline. Fix: import the tensor version autograd was
  built on (or publish autograd against 0.1.2.0), and add a build of `train.bend` to `check_all.py`. Only v0.2's list
  baseline could be measured: 885 ms per batch, or 531 s for 600 batches, close to the 544 s per epoch on record.
- **Fixed (2026-10-11).** `demos/mnist/train.bend` imports `bend-ml-tensor@0.1.0.0`, the version `bend-ml-autograd@0.1.1.0`
  was published against; the translation to 0.1.2.0 changed no API, only the comments, so nothing else moves. It gives the
  same loss and hits as PyTorch after 10 batches (2.2162626 and 4934/10000). `check_all.py` now builds both list baselines
  (`gpt2.bend`, `train.bend`) in the quick check, and runs those 10 batches in the full one: 40 and 48 checks, all passing.

### README and media rewritten around the evidence (2026-10-11)

The README still had the structure of the first proof of concept. It now leads with the evidence of every release: frames
in the launch video's identity rendered by `docs/media/deck.mjs` from `numbers.json` ("evidence", copied from the run by a
script; the source tables are kept privately with the raw data). The two PoC charts (`benchmarks.svg`, `findings.svg`)
are retired; the launch video stays linked as the v1.0 video and is rendered only with `make media` `--video`.
- **Correction (2026-10-11).** Exp. 17 above and the v1.2.2 notes said the largest logit difference drops on 9 of the 11
  prompts. Counted prompt by prompt (the same values), it drops on 10: only "The capital of France is" moves the other way
  (8.0e-5 → 9.0e-5). The worst case over all prompts goes from 5.82e-4 to 3.20e-4.

## Next steps (2026-10-11)

- **Bend 2.0.37**: done on 2026-10-13 (below), except `bmv`'s comment, which waits for the next change to
  tensor-array's source.
- **The per-element cost of `Array`.** On every product the time goes to the array access of each element (locating the
  block, the index mask, the load; corrected on 2026-10-13, below), not to the multiply-add: four partial sums gave 4-5%, eight were slower,
  and `-march=native` changed nothing (exp. 17). Two directions: storage the C compiler can vectorize (a contiguous leaf
  of several numbers per access, or a primitive for a dense block), and a read-only borrow of an `Array` across a
  parallel let, which would remove the per-split clone of the input vector (bendlang/bend#1376, open). Measure each
  against `bench/mv_bands.py` and the GPT-2 timings before changing a published package.
- **llama.bend** depends on both: its next step (a key/value cache in flat Arrays) is in its own NOTES.

## Bend 2.0.37 (2026-10-13)

Bend 2.0.37 carries my #1377 (an erased last parameter no longer makes a parallel let sequential) and #1479 (a slow
grow's forks go to idle threads). The checklist above, step by step:

- **Pin.** `scripts/setup.sh` (version and both SHA256 sums), `check_all.py`, the CI step, the README badge and setup
  line, the `Bend:` line of each package README, CLAUDE.md and "Pinned version". The Python venv had to be rebuilt: it
  still pointed at the repository's old path.
- **Pitfall.** CLAUDE.md and the README's upstream section say the bug is fixed in 2.0.37; the C join check stays.
- **`bmv`'s comment stays.** It sits in tensor-array's source, which is published as 0.1.7.0: changing a comment would
  make the repository differ from the package, and a comment alone is not worth a new version. It goes with the next
  real change to tensor-array. The parameter order it explains is still valid.
- **`make check-full`: 48/48**, with "Bands.matvec compiles to a parallel join".
- **GPT-2 timings, the same commit (`124a0aa`) built with 2.0.36 and 2.0.37**, 7 alternated rounds in one session on
  mains power (the evidence harness, `gpt2` block; medians and interquartile ranges, ms per token): one thread 129.8
  (121.8-145.9) on 2.0.36 against 130.1 (122.9-134.0) on 2.0.37; 16 threads 111.0 (102.2-118.2) against 117.1
  (106.3-122.2). No difference beyond the spread. For #1377 that is expected (`bmv` already had the workaround); I did
  not look further into why #1479 changes nothing here. The 2.0.37 binary is less than half the size (0.41 MB
  against 0.93 MB).
- **Packages.** No source changed, so none is republished.

## Correction: an `Array` access is not a tree descent (2026-10-13)

These notes (exp. 17, "Next steps") said that each element of a product costs "a depth-bounded descent, an index mask, a
load". Wrong about the descent. In Base, `Array` is defined as a binary tree (`ALeaf`/`ANode`), but the compiler
recognizes the array operations and emits a flat block: `Array.get` becomes `blk_loc` (the block's address, following
one redirect when the array is shared), `blk_at` (the index masked to the block's size) and `blk_read` (a packed 32-bit
load for `F32`). Bend v2.0.37, `bend2/comp.ts`: `arr_op` and `arr_cells` (lines 1730-1780), `blk_at` (4045), `blk_read`
(4030). What exp. 17 measured stands: the loop is bound by the access, not by the floating-point unit, and
`-march=native` changed nothing for one element per access. What changes is the direction: a contiguous buffer already
exists, so the lead is to read several numbers per access. A record of 8 `F32` per array cell (`Tile8`), with the same
four rotating sums (the same order of additions), made an isolated 49152x576 product about 3x faster on one thread, and
clang emitted packed SSE for it (a Codex research run, reproduced here: 313-326 ms against 88-116 ms for 20 products,
indicative timings). Not integrated or measured in a demo yet.

## Upstream: a dense file read (2026-10-14)

Exp. 13's lever, taken upstream: [bendlang/bend#1573](https://github.com/bendlang/bend/issues/1573) asks for a file read
into an `Array<U32>` (four little-endian bytes per word) instead of a `List<U32>` with one cell per byte. The repro
(`read_at_bytes.bend`, `read_at_bytes.c`) is in `docs/upstream/`. The standalone repro, Bend 2.0.37,
one thread pinned to CPU 3, five alternated runs: reading and summing 384 MiB in 1 MiB blocks takes 1.52-1.57 s with
`File.read_at` and 56-58 ms with `pread` in C, the same sum. The work per byte is one addition in both, so the gap is
the list. The gain would be in loading only (llama.bend's 1.7B: 66 s); the cost per token does not change.

## Products in cells of 8 (tensor-array 0.1.8.0; 2026-10-15)

Products with two or more rows pack A's rows and B's columns once into cells of 8 F32 (`T8`), so the inner loop reads 8
numbers per array access instead of one (the lead of 2026-10-13, checked first with sizes read at run time: 3.0-3.3x on
an isolated product). The additions keep `dotr`'s order, so every result is the same bits as 0.1.7.0's apart from NaN
payloads (`tensor-array/tests/t8.bend`); one-row products (`Bands.matvec*`, llama.bend's direct `gemm` calls) keep the
scalar loop. Result, on an MLP training epoch on MNIST (784-128-10, SGD, batches of 100, 5 alternated rounds): 8.7 to
4.8 s on one thread, 6.0 to 4.7 s on 16; the exact outputs of that training program and of llama.bend unchanged. A first version that built each
cell through a list was 2.3x slower than 0.1.7.0: packing has to read the 8 numbers directly. The parallel path still
copies its operands per block (next: B2).

- Published: `bend-ml-tensor-array@0.1.8.0`, hash `0x3283e28131a46d2d98db11347f49016c` (`--verdict` ok, no `@unsafe`). From a
  clean folder, `tests/t8.bend` against the published package gives `0 0 0 0 0 0 0 0`; `reference/test_published.py` ok.
  `bench/mv_bands*.bend` point at it; `demos/gpt2/fast.bend` waits (it has uncommitted local changes).

## The parallel products without per-block copies (tensor-array 0.1.9.0; 2026-10-15)

The parallel path in cells of 8 copied both packed operands at every node of the fork tree. Now the larger operand
(A's rows or B's columns, whichever is longer) is packed straight into one piece per block, and the smaller one is
copied once per node (`2^d - 1` copies); the split is by rows or by columns of C to match. The inner loop also passes
its four sums as arguments instead of building a record per step. Same bits (`tests/t8.bend`, and the training program's
exact outputs). The MNIST training epoch, 5 alternated rounds: 4.9 to 3.9 s on one thread, 5.0 to 4.0 s on 16. More threads still add
little at this size: a 100 x 784 by 784 x 128 product is about 1.3 ms of work, and splitting it in 8 measured 1.5x
faster at best in isolation (a version where every leaf owns all its data reached 2.8x), so the fork, the packing and
the writes of C weigh as much as the work. A coarser grain (a whole step, or several products at once) is the lead.

- Published: `bend-ml-tensor-array@0.1.9.0`, hash `0x4b971e2f6428dc3f80dcd5a04dedc5f2` (`--verdict` ok, no `@unsafe`). From a
  clean folder, `tests/t8.bend` against the published package gives `0 0 0 0 0 0 0 0`; `reference/test_published.py` ok.

## v1.2.5 and v1.2.6 (2026-10-16)

v1.2.5 released the faster products. It also carried, by mistake, a work-in-progress `demos/gpt2/fast.bend` whose loader
imports a file that is not in the repository, so the GPT-2 demo did not compile. CI did not catch it: the full-checks
step piped `make check-full` through `tee`, which hid the exit status, and the job passed with 48 of 50 checks. v1.2.6
puts the demo back to v1.2.4's loader and runs that step with `pipefail`; its CI ran 50/50, including the GPT-2 demo
against PyTorch. v1.2.5's release notes point to v1.2.6.

## Accumulating products (tensor-array 0.1.10.0; 2026-10-16)

A training loop accumulates its weight gradient, `dW += Xᵀ · dY`, and with the products it had to do that in two steps:
`Mat.matmul_tn` into a new matrix, then `Mat.add` into the gradient, a second pass over every weight plus an allocation.
`Mat.matmul_acc`, `Mat.matmul_nt_acc`, `Mat.matmul_tn_acc` and `Mat.col_sums_acc` take the destination and add each cell
of the product into it. The cell is computed exactly as before and added once, `c + x`, so the result has the bits of
`Mat.add(c, A·B)`: `tests/acc.bend` checks it word for word on every path (one row, scalar and parallel by columns;
cells of 8, sequential, parallel by rows and by columns), every layout and every k from 0 to 19, with special values in
C; `reference/test_tensor_array.py` compares the four functions with NumPy. The code is one flag through the writers of
C; `gemm` and `gemm_t8` keep their signatures and the other functions their bits.

`dW += dYᵀ·X` repeated, idle machine, 9 alternated rounds, medians, one thread:

| n x o x i | two steps | accumulating | ratio |
|---|---|---|---|
| 32 x 1536 x 576 (an MLP projection of SmolLM2-135M, 32 tokens) | 260 ms | 184 ms | 0.71 |
| 8 x 1536 x 576 | 359 ms | 159 ms | 0.44 |
| 128 x 1536 x 576 | 176 ms | 152 ms | 0.86 |
| 100 x 128 x 784 (MNIST's first layer) | 175 ms | 154 ms | 0.88 |

The pass it removes is proportional to the weights and the product to the weights times the rows, so the gain grows as
the batch shrinks. On an MLP training epoch on MNIST the whole run is 3% faster (4.25 to 4.12 s, 15 rounds). At these
sizes the parallel product (8 blocks, 16 threads) was slower than one thread for both versions (455 against 260 ms at
32 x 1536 x 576): with few rows, splitting and joining costs more than it saves.

The same version also changes how a new array's capacity is computed. `cap_depth(n)`, the smallest `d` with
`n <= 2^d`, came from `cap_pair`, a recursion on `n` (not a tail call) where each step compares two unary numbers, up to
`n` steps: quadratic in `n` when it runs at run time. In the JavaScript build it overflowed the stack on any array of more
than ~40,000 numbers, and with a larger stack it was 98% of the time of an MNIST run (247 s for 50 batches against 4.3 s
with the fix). `cap_dbl` doubles a power of two until it holds `n`, log2(n) steps in a tail loop. Its fuel is `n`,
always enough; if it ran out the answer would be `cap_pair`'s, so the law `cap_ok` (`n <= 2^cap_depth(n)`) is proved by
the same lemmas and no arithmetic about the number of doublings (`--verdict` ok). `tests/cap.bend` checks that both give
the same depth for every `n` up to 2000 and that the depth is the smallest at four large sizes. Native builds gain
too, a little: an MNIST training epoch 4.26 to 4.19 s on one thread.


## binary-read: the weights straight into an Array (2026-10-16)

Exp. 13's lever without waiting for Base. bendlang/bend#1430 proposed a read into an array for Base and was closed:
Base keeps thin wrappers over system calls. So `binary-read/` is a library effect, `read_f32(file, offset, n, a)`, in C
(`pread` straight into the array's block) and JavaScript (a buffer viewed as float32). It is foreign code, so
`--verdict` fails for whatever imports it; `make check` checks that it is the package's only foreign def and that no
package with laws imports it. The test runs on both lanes and found one difference before it was fixed: on a read cut
short in the middle of a number, the C lane wrote the bytes it had and the JS lane wrote nothing; both now write the
bytes over the cell's bits.

GPT-2 small's matrices now load with it (`demos/gpt2/fast.bend`), against the committed loader on the same
tensor-array 0.1.7.0, idle machine, 5 alternated rounds, medians: weights loaded in 4.7 → 0.8 s on one thread, 4.1 →
0.6 s on 16; generation unchanged (4.6 s and 3.5 s for 32 tokens); peak memory 1463 → 1416 MB. The output is the same,
logit for logit, and the 11 prompts match PyTorch as before (`make check-full`: 59/59).

The same morning, the GPT-2 demo built with tensor-array 0.1.7.0, 0.1.9.0 and the local 0.1.10.0 (7 alternated rounds):
the same output in all 42 runs, the same generation time, and the load 4.7 → 4.3 s on one thread with 0.1.10.0, the
capacity by doubling.

- Published: `bend-ml-tensor-array@0.1.10.0`, hash `0xbb78793a12728b7aa5a6f9756c65086a` (`--verdict` ok, no `@unsafe`), and
  `bend-ml-binary-read@0.1.0.0`, hash `0x90859c4c8057ca356750f70618fd2ed4` (4 files: the Bend declaration, the C and the
  JavaScript effect, the license). From a clean folder, `tests/acc.bend`, `tests/t8.bend` and `tests/cap.bend` against the
  published tensor-array give their expected lines, and `tests/read_f32.bend` against the published binary-read gives the
  same lines on both lanes; `reference/test_published.py` checks both; `make check-full` 59/59 with the GPT-2 demo on
  both packages from BendHub.

## v1.3.0 (2026-10-16)

A minor release with tensor-array 0.1.10.0 (accumulating products, the capacity by doubling) and the new
binary-read 0.1.0.0. CI on the release pull request (#10): 59/59.

## The split depth from the work (tensor-array 0.1.11.0; 2026-10-16)

At 8-32 rows against SmolLM2-sized weights the parallel products were slower on 16 threads than on one (B3's
measurement). A sweep of the three products at depths 0-4 on 16 threads (2026-10-16,
18 shapes from MNIST, the tiny Llama and a SmolLM2-135M fine-tune, 3 rounds) shows two things:

- `matmul` and `matmul_nt` gain only from 2^23 multiply-adds up (100 x 784 x 128: 1.2x at depth 4; 128 x 576 x 1536:
  2.5x), and mostly at depth 4; depths 1-3 often lose against 0. The best case on 16 threads is 2.5x.
- `matmul_tn` with a short inner dimension, a weight gradient over a few tokens, loses at every depth: 1536 x 8 x 576
  takes 2.8 ms sequentially and 7.7-10.2 ms split. Each block hands its rows of C back as a list that is then written
  into C, a cost per cell of C that 8 or 32 multiply-adds per cell do not pay for.

`split_depth(par, n, m, k)` gives `par` when the product does at least 2^23 multiply-adds and k >= 64, and 0 otherwise;
the six public products use it, and the kernels keep the depth they are given (so `tests/t8.bend` and `tests/acc.bend`
still cover every parallel path). The bits do not depend on the depth: `tests/split.bend` checks the rule on its edges
and par 4 against par 0 on 128 x 100 x 784 for the six products, on 1 and 16 threads. `make check-full` 61/61.

Public API, published 0.1.10.0 against this, 16 threads, 5 rounds, ms per product at par 3: 1536 x 8 x 576 (tn) 9.28 ->
2.82; 1536 x 32 x 576 (tn) 10.23 -> 5.89; 576 x 32 x 1536 (tn) 6.49 -> 5.83; 8 x 576 x 1536 (nt) 2.18 -> 1.77; 100 x
128 x 10 (nt) 0.083 -> 0.034; the larger ones unchanged within the spread (1536 x 128 x 576 15.9 -> 16.3, 100 x 784 x 128
1.39 -> 1.41, 128 x 576 x 1536 8.50 -> 8.50). BendTorch on it: `make check` the same counts, `make bits` identical; an
MNIST epoch is unchanged (3.60 s on one thread, 3.30 on 16), since both of its large products stay above the threshold.
Passing par 4 instead of 3 to MNIST's first layer was slower in the whole run (3.50 against 3.30 s on 16 threads), though
faster in the micro-benchmark, so BendTorch keeps its `par` values. Left: on one thread a caller's `par` still splits.

## BPE encoding 2x faster: an accumulator only the proofs read (bpe-tokenizer 0.1.3.0; 2026-10-16)

Found by Mathews Fernando (@MattCozendey) with his linter, [bend-lint](https://github.com/MattCozendey/bend-lint)
(rule `performance/dead_accumulator`), which he ran on bend-ml and llama.bend. `encode.go` kept the rules already
applied in `done`, a list that only grows and that only the proofs (`enc_known`, `enc_dec`) read; at run time it was
built and freed for every word, up to the whole table. `done` is now erased (`-done`): the checker keeps it for the
proofs (`--verdict` ok, `roundtrip` and the others unchanged), and the compiled program never builds it.

19 KB of text (the first 19,000 bytes of tiny Shakespeare), one thread pinned to CPU 3, 3 alternated rounds: the GPT-2
tokenizer 25.2 -> 12.3 s, the SmolLM2 tokenizer (llama.bend's `demo/tok.bend`) 24.9 -> 12.2 s, the same ids. Against
tiktoken (`reference/test_gpt2_tok.py`) and `tokenizers` (llama.bend's `test_tok.py`, `test_detok.py`): 0 failures.
`make check-full` 61/61. 

The same run of his linter over the whole repository (performance rules): the other findings are in code that runs
once or never at run time (`has`, `knl`, `wf.go`, `ids_ok`, the autograd's `Nat` model, the band constructors), or in
benchmarks and upstream drafts; he measured `missed_fork` on tensor-array and `repeated_call` on the tokenizer as no
change.

- Published: `bend-ml-bpe-tokenizer@0.1.3.0`, hash `0x559a0abb492a951db15be435191b6d0a`, and `bend-ml-tensor-array@0.1.11.0`,
  hash `0xcd90bcc8501745cf08bdce89fc915900` (`--verdict` ok for both). From a clean folder, `tests/split.bend` against the
  published tensor-array gives its expected lines; the demos, the benchmarks and the README point at both, and `make
  check-full` is 61/61 with the GPT-2 tokenizer against tiktoken on the published 0.1.3.0.

## v1.3.1 (2026-10-16)

A patch release with bpe-tokenizer 0.1.3.0 (encoding 2x faster) and tensor-array 0.1.11.0 (the split depth from the
work). CI on the release pull request (#11): 61/61.

## The README measured again for v1.3.2 (2026-10-16)

The README's figures were measured on 2026-10-11 on v1.2.2. v1.3.2 (this commit's demos: the GPT-2 demo with
binary-read, the MNIST demo moved from tensor-array 0.1.3.0 to 0.1.11.0) was measured with the same protocol next to
v1.2.2, PyTorch and NumPy again; those three came out within 2% of 2026-10-11 (GPT-2 v1.2.2 138.2 / 111.1 ms per token
against 140.4 / 108.9, PyTorch 18.55 against 18.5, NumPy 18.42 against 18.5; MNIST v1.2.2 29.94 / 12.84 ms per batch
against 30.2 / 12.5), so llama.cpp, llm.c, dfdx and candle keep their numbers of 2026-10-11 and the figures say so.
v1.3.2: GPT-2 138.8 ms per token on one thread, 107.1 on 16 (unchanged), the small run (load and one token) 1.0 s against
5.4, peak 831 MB against 1,464 on one thread; MNIST 20.0 ms per batch against 29.9 on one thread, 7.7 against 12.8 on 16,
peak 107 MB. Every output the same as before. `numbers.json` ("evidence", "rerun_2026_10_16") holds them; the deck
(`docs/media/deck/readme.mjs`) shows v1.3.2.

## v1.3.2 (2026-10-16)

The MNIST demo on tensor-array 0.1.11.0 and the README measured again (pull request #12, CI 61/61).

## Parallel = sequential, as a property (laws track L1; 2026-10-16)

`tensor-array/tests/parseq.bend` checks that every split depth 1-4 gives depth 0's bits on a grid (n, m 1-9, six values
of k, three layouts, plain and accumulating): 11,664 products, all equal, in `make check`. Against 8 deliberate faults in
the split, it caught three the other tests missed (a one-row product's right columns starting at the larger half; empty
row and column blocks). The reason they were missed: `tests/acc.bend` compares two outputs of the same parallel code,
and `reference/test_tensor_array.py`'s small shapes have run at depth 0 since `split_depth` (0.1.11.0), so the public
API's tests no longer reached the parallel paths. A law that the split never changes a bit is the next step (L2).

## One row runs the scalar loop (tensor-array 0.1.12.0; 2026-10-16)

Found while measuring a shared-array matrix · vector (not adopted, below): `Mat.matmul_nt` with one row at `par` 4
split by columns (`gemm_par_cols`), which clones both operands at every node of the fork tree, 2^(d+1) - 2 copies of the
weight matrix. One row of 768 against GPT-2's 50,257 x 768 output projection at par 4 ran out of the default heap in a
benchmark that also held its inputs, and peaked at 9.5 GB in `tests/onerow.bend`; at 8192 x 2048 it took 124 ms on 16
threads against 10 ms sequentially. The demos never took this route (they use `Bands`), but any caller of the public
products with one row and a large matrix did.

Two fixes measured, 16 threads, par 4, per product: routing one row to the cells of 8 fixed the crash but packing the
matrix costs more than the product, which reads each weight once (50,257 x 768: 64.6 ms, 842 MB; the packing was 62% of
the profile); routing it to the scalar loop at every depth gives 24.4 ms and 268 MB (49,152 x 2048: 62.6 ms and 531 MB
against 162 ms and 1.6 GB; 8192 x 2048: 9.9 ms and 72 MB against 124 ms and 2.7 GB for the published route), the same
checksums, and no change at shapes that never split (768 x 768: 0.235 against 0.238 ms). 0.1.12.0 takes the second.
Matrix · vector in parallel stays `Bands.matvec`.

`tests/onerow.bend`: one row at par 4 against par 0 for `matmul_nt` and `matmul_nt_acc` at 50,257 x 768 and `matmul` at
1 x 768 x 3072, "0 0 0" (0.56 s and 565 MB on 16 threads; 0.1.11.0 gives the same bits at 2.34 s and 9.5 GB). `make
check-full` 65/65.

- Published: `bend-ml-tensor-array@0.1.12.0`, hash `0xf94fab1939abde90f6dd66413a7964d8` (`--verdict` ok). From a clean
  folder, `tests/onerow.bend` and `tests/split.bend` against the published package give their expected lines. The demos,
  the benchmarks and the README point at it; the demos never multiply one row through `Mat`, so their numbers stand.

Not adopted from the same measurements: a matrix · vector whose operands are shared through Base's `@unsafe`
`Array.fork` (no clone of x per node, no lists) was 25-36% faster than `Bands` at short rows on 16 threads but not end to
end (inside llama.bend's generation: -9.9% at SmolLM2-135M, -1.0% at 360M, +13.5% at 1.7B); `Bands` stays. The general
product over the same fork tree is much faster in training (an MNIST epoch 4.3 → 2.9 s on 16 threads, 11.8 → 6.0 s on
one, the same loss and hits) but makes a package's check fail (`@unsafe`), so it goes into a separate package outside the
proved ones, not into tensor-array.

## bend-ml-tensor-fork 0.1.0.0: the products over a shared fork tree, outside the proofs (2026-10-16)

The general product over Base's `@unsafe` `Array.fork`, measured above, as its own package (Renan's decision: the same
bits and a large gain in training, but `@unsafe`, so outside the packages with laws, as `binary-read` is for foreign
code). `tensor-fork/main.bend` takes tensor-array 0.1.12.0's `Mat` values and returns its result types; the six products
keep tensor-array's signatures and go through its `split_depth`. Two or more rows that split: A and B packed once into
cells of 8, the packed operands and C shared through `Array.fork` down the tree, each leaf running tensor-array's
`t8_rows`/`t8_cols` into its rows or columns of C (by rows when n >= m, as tensor-array splits). Everything else runs
tensor-array's sequential code. The GPU route and the one-row tree of the prototype were left out.

- `bend tensor-fork/main.bend`: 14 defs rely on unsafe code, the five of the tree and what reaches it; `make check`
  pins that list, checks that no package with laws imports it, and runs `tests/bits.bend` at 1 and 16 threads
  (`make check-full` adds the JS lane, which needs `main` as IO: a pure `main` overflowed the JS stack).
- `tests/bits.bend`: 14,832 products against tensor-array at depth 0 (every layout, both modes, the `parseq` grid at
  depths 0-4 and six larger shapes at 0-6), 0 differing words in C and in A and B; the six public products at par 4
  against tensor-array's at par 0, 0. Three planted faults caught (5,282, 60,557 and 22,740 differing words).
- MNIST epoch with the demo's seven products from the package, 5 alternated rounds on the idle machine, medians: 12.0 →
  6.2 s on one thread, 4.4 → 3.0 s on 16, loss 0.52047706 and 9129 hits in every run (two rounds on one thread ran 2 s
  slower in both builds, a terminal redrawing; the medians match the copy measured earlier, 11.8 → 6.0 and 4.3 → 2.9).
- Published: `bend-ml-tensor-fork@0.1.0.0`, hash `0xd8eb8357f30e6c7a242507aee97fab7e`. BendHub accepts a package whose
  check fails on `@unsafe` code. The MNIST timing above already imports the published package.

## v1.4.0 (2026-10-17)

`bend-ml-tensor-fork` 0.1.0.0 (new, outside the proofs) and tensor-array 0.1.12.0 (one row runs sequentially), released
through pull request #13 (CI green, 71/71).

## bend-lint on every change since its last pass (2026-10-17)

Mathews Fernando's bend-lint is now a dev dependency (`package.json`, `bend-lint.json` with its 12 performance rules,
`make lint`), run before each release; a finding is measured before it is taken (Renan, 2026-10-17). Its last pass
here was on `a3063bd` (2026-10-11). On the 19 Bend files changed since: 16 findings, none taken:

- tensor-array: `missed_fork` on `Bands.zeros`, `bfill`, `blist` (built once at load; he measured forking them as no
  change), `repeated_call` on `pow2` (only in proofs' types, never run).
- bpe: `eager_branch` on `has`, `knl`, `wf.go`, `below` and `missed_fork` on `exp.go` (training-time checks and proofs,
  run once per call of `train`, or never at run time).
- GPT-2 demo: `list_index_loop` on `slice64(q, off)` in `attn` (12 slices of a 768-list per layer, against 124 M
  multiply-adds per token: below the noise), `eager_branch` on `ids_ok` and `repeated_call` on `lcl` in the tokenizer
  (he measured `lcl` in llama.bend's copy as no change).

Found next to it, not by a rule: a profile of GPT-2 generation (one thread, 40 tokens) spends 18.6% in `span_fade` and
12.8% in `term_drop`, the runtime taking apart list nodes that are shared (the attention reads the key/value cache, lists
passed with `+`, for every head). llama.bend keeps its cache in arrays; the GPT-2 demo is the list baseline, so this
stays as it is.

## The CLI's table check without `BPE.wf` (2026-10-17)

From bend-lint's `eager_branch` on `has`/`wf.go`, measured at GPT-2's 50,000 merges (my private notes,
`experiments/2026-10-17-lint-scale`): `bpe/cli.bend` checked every merges table it read with `ids_ok` and `BPE.wf`,
and `wf` walks the rules before each rule, O(n²): 4,395 ms per `encode` of one line, against 55 ms without it (10,000
merges: 212 → 14 ms), the same output. `wf` holds by construction there, since `rules.go` numbers the rules 0, 1,
2... (the demos' tokenizers already skip it for that reason), so `table_ok` is `ids_ok` alone. The lint's own fix
(`has`/`wf` with a `match` instead of `Bool.or`/`Bool.and`) gained 18% and is not taken: `has` and `wf` are the
predicates of the package's laws, and the package does not change. `reference/test_bpe.py` 0 failures, the six
malformed-merges cases still refused; fuzz 30/30; `make check` 62/62.

## bend-ml-tensor-fork 0.1.1.0: blocks of any kernel, packing in blocks (2026-10-17)

From BendTorch's phase 3 (parallelism where it pays), measured on one decoder block at SmolLM2's sizes (BendTorch's
`demo/smol_block.bend`: 512 rows, AdamW under MSE; 16 threads, 3 steps a run, 3 runs). A `perf` profile on 16 threads,
cut into 1 ms slices and counting the threads at work in each, showed 43% of the step's wall time with three threads or
fewer at work; the largest share inside this package was packing A and B (sequential) and `TA.cap_depth` sizing the
output arrays.

- `par1`..`par4`: any kernel `f(e, i0, cnt, arrays)` over 2^d blocks of a range, on up to four arrays shared through
  `Array.fork` (`@unsafe`), `e` a reusable record (`Data`) with what else `f` needs. The kernel writes only its block's
  range; then the bits are those of one loop over the whole range, at every depth and thread count. BendTorch runs its
  optimizer step and its element-wise layers on them.
- Packing in blocks of lines (`par2` over tensor-array's `pk_lines`) when a product splits and an operand holds 16384
  cells or more. Below that MNIST's 100 x 784 and 128 x 784 packed faster in one piece (an epoch on 16 threads was 0.1-0.2
  s slower with every operand in blocks; the 16-thread epoch varies by that much between runs, so I gated it by size).
- The output arrays sized by doubling a `U32` (`depth`) instead of `TA.cap_depth`; the same capacities.
- Block step at 135M's sizes 562 → 527 ms per 3 steps, at 360M's 1303 → 1238 ms (both 6%); one thread unchanged.
- `tests/bits.bend`, third line: three products at par 6 on 512 x 576 x 1536 (their packing runs in blocks; the old
  grid's operands are all below 16384 cells) and `par1`..`par4` at depths 0-6, cnt = 0, 1, 7, 100, 1000, against one
  loop: 0 differing words. Three planted faults caught (765,956, 766,974 and 141 words). `make check` 62/62; bend-lint
  has no finding in the package.

Tried and not adopted: leaves computing 2 x 2 tiles of C (two lines of A against two lines of B per pass over k, packed
two lines to a cell; each dot keeps its order, 0 differing words). On one P-core 11% slower than one dot at a time;
alone on an E-core 13% faster; 14 copies of the program at once, one per core, 2x faster on the E-cores; but inside one
16-thread product 4-25% slower at every split depth, and the block step 20% slower. The emitted C of the dot is 8 loads
and 16 scalar F32 operations per cell with no spills that matter: the cells are bound by the chain of additions in a
fixed order, not by reads. Raising the split depth (BendTorch's `par` 4 → 8, 16 → 256 blocks) paid instead: the block
step 763 → 577 ms per 3 steps at 135M, 1840 → 1313 ms at 360M, by balancing the P- and E-cores.
- Published: `bend-ml-tensor-fork@0.1.1.0`, hash `0x7426570b56a9f08f09fe41b970d661b9`; `reference/test_published.py` now
  imports it from BendHub and checks a split product and `par1` against one block.

## v1.5.0 (2026-10-17)

`bend-ml-tensor-fork` 0.1.1.0 (`par1`..`par4`, packing in blocks, output arrays sized without `cap_depth`), released
through pull request #14 (CI green).

## bend-ml-tensor-gpu 0.1.0.0: tensor-array's products on the GPU, the same bits (2026-10-18)

- A new package, outside the proofs like tensor-fork (`@unsafe` `Array.fork`/`Array.join`; my decision, 2026-10-18):
  the six products, each one bang over a fork tree whose leaves compute 4 x 4 tiles of C, every node sharing A, B and C
  (upstream's one-block pattern). Generated by `scripts/gen_tensor_gpu.py`.
- The bits are tensor-array's: four partial sums a cell, product p into sum p mod 4, combined by `TA.t8_comb` with
  rot = k mod 4; the last turn's steps past k add +0.0. `tests/bits.bend`: 2,958 products of a grid (three layouts, both
  modes), the six public products and three big ones, 0 differing words on the GPU, on 1 and 16 CPU threads and on the
  JS lane. `make check` runs it (on the GPU when a CUDA toolkit is there) and pins its 18 unsafe defs.
- Speed, ms a product, GPU (RTX 4050 Laptop, driver 615.78.08) against tensor-fork on 16 threads, medians of 3
  alternated rounds on an idle machine (not the final run): x·Wᵀ 256 x 576 → 1536 6.05 vs 9.6; dy·W 4.05 vs 10.0;
  dW += dyᵀ·x 2.85 vs 8.0; 512 x 4096 x 512 8.2 vs 36.6.
- Tiles: 2x2, 2x4, 4x2, 4x4 tried; 4x4 fastest on all four products (the forward 13.0 → 9.2 ms before the next change),
  at 241 registers a lane (2 blocks of 128 lanes per SM). Keeping four sums a cell is what costs: a kernel with one sum a
  cell did 512 x 4096 x 512 in 3.5 ms, with other bits.
- A plain product makes C inside the bang: made on the host, C reused a heap block whose pages were on the device and
  zeroing it pulled them back over PCIe (the forward 9.2 → 6.0 ms; nsys showed ~790 CPU page faults a product).
- Left: the leaves' lane order is dealt at run time inside each group of 128, so `matmul_nt`'s loads take 16 sectors a
  request; the device loops' error poll (an upstream issue draft). No law about the package: its guarantee is the bit
  test.
- bend-lint: 2 findings, `performance/gpu_fit` on `tree_new!` and `tree!` (arrays read across PCIe; "time with and
  without `--gpu off`"). Timed: the same bangs on the GPU against `--gpu off` (16 CPU threads), 2 runs each, another job
  running: x·Wᵀ 256 x 576 → 1536 8.4-8.5 vs 12.2-12.3 ms; 512 x 4096 x 512 11-13 vs 55-56 ms. The GPU wins, so the
  findings are the expected ones (the lint says so for that case).
- Published on BendHub (Renan's decision, 2026-10-18): `bend-ml-tensor-gpu@0.1.0.0`, hash
  `0xb00297062e21c56b88008f0c5387c0a0`; imported from BendHub in a clean folder, a 3 x 4 x 5 product right on the GPU and
  with `--gpu off`; `reference/test_published.py` checks its product against tensor-array's.

## tensor-array 0.1.13.0: cap_depth without a walk of n (2026-10-18)

- Found while putting a whole training step on the GPU: a bang whose root computed `cap_depth(786432)` took ~152 ms,
  against ~9 ms without it. `cap_dbl` doubles p in log2(n) steps, but each step compared with `leb`, a def of mine that
  walks both `Nat`s one step at a time, so n steps in all on one GPU lane. Base's `Nat.add`, `Nat.sub` and `Nat.cmp`
  (hence `Nat.is_le`) compile to one native operation each (read in the emitted C); my `leb` does not.
- Fix: `cap_dbl` and `cap_depth` compare with `Nat.is_le`, and `le_leb` proves `Nat.is_le(a, b) == leb(a, b)` case for
  case, so the law `cap_ok` keeps its statement word for word. `--verdict` ok, `tests/cap.bend` 0 mismatches, `make
  check` 69/69.
- A bang that only computes `cap_depth(768 · 1024)`, 20 calls, RTX 4050 Laptop (machine not idle): 2.57 s with 0.1.12.0,
  0.09 s with this one, the same result; with `--gpu off`, 0.01 against 0.00 s (on the host it never cost much).
- Published (Renan's decision, 2026-10-18): `bend-ml-tensor-array@0.1.13.0`, hash `0xf73c9a4e5c212ca51adae9ad129e57f7`;
  from a clean folder, `tests/cap.bend` against the published package prints 0 and `--verdict` checks. The demos and
  benchmarks point at it; tensor-fork 0.1.1.0 and tensor-gpu 0.1.0.0 keep 0.1.12.0 (their `Mat` is that version's), so
  `reference/test_published.py` now reads the version each one imports. `make check` 69/69.

## bend-ml-tensor-gpu 0.1.1.0: bangs over any leaf code (2026-10-18)

- Why: putting a whole training step on the GPU (BendTorch) needed bangs for the element-wise layers, RMSNorm, RoPE,
  attention and the optimizer, and those bangs wrote `@unsafe` in BendTorch's own files. Renan's decision (2026-10-18):
  the sharing goes into a bend-ml package and BendTorch keeps only the per-leaf math.
- `run1`..`run4` (outputs in place) and `run1_new`..`run4_new` (outputs made inside the bang): one bang over 2^d leaves,
  leaf t of l gets t, l, a `Data` record of scalars, four input arrays and its outputs. The leaf is a template written in
  plain Bend, taking every array as an ordinary argument, so its author writes no `@unsafe`. Helpers `depth`, `share`
  and `none`. Written by `scripts/gen_tensor_gpu.py`; 31 new unsafe defs, pinned in `check_all.py`.
- `tests/kernels.bend`: each of the eight against its leaf run once over every cell on the host, on 1, 7, 1000, 16389
  and 70000 cells, outputs and inputs: "0 0" on the GPU and on 1 and 16 CPU threads. Breaking a tree (both children on
  the same index) makes it fail at every size above one leaf.
- Kept on tensor-array 0.1.12.0, like tensor-fork: BendTorch takes both, and its `Mat` must be one version. The
  products call `cap_depth` only on the host, where 0.1.12.0's was cheap.
- `make check` 74/74.
- Published (Renan's decision, 2026-10-18): `bend-ml-tensor-gpu@0.1.1.0`, hash `0x92c8fe8f8abfa0e0018d7f1c3ddd061c`;
  `tests/kernels.bend` against the published package in a clean folder: "0 0" five times on the GPU and with `--gpu
  off`. BendTorch's `torch/gpu.bend` imports it.

## tensor-fork 0.1.1.1 and tensor-gpu 0.1.1.1: on tensor-array 0.1.13.0 (2026-10-18)

- The same code and bits on tensor-array 0.1.13.0, so that BendTorch takes the three packages at one version (a `Mat`
  of 0.1.12.0 is not one of 0.1.13.0). Published (Renan's go-ahead, 2026-10-18): `bend-ml-tensor-fork@0.1.1.1`, hash
  `0x2a674c049e9c1285b25b99116b738ac5`; `bend-ml-tensor-gpu@0.1.1.1`, hash `0xfd9365cb299b6e0c5ac82f822afabaee`.
  `reference/test_published.py` passes for both; `make check` 74/74.

## A precise product for long dots: tensor-array 0.1.14.0, tensor-fork 0.1.2.0, tensor-gpu 0.1.2.0 (2026-10-18)

- Why: BendTorch's SmolLM2-135M gradients were 1.8x further from float64 than PyTorch float32's, and the cause was one
  product, the head's dX (k = 49,152 classes as four running sums of 12,288 terms; BendTorch NOTES).
- First try, in the dot loops themselves (every product with k > 1024 in blocks): right (the same cells as dotr's
  blocks), but a SmolLM2 step got 15% slower, still 9% with a native test sending short dots to the old path, 23% with
  the blocks folded into the cells-of-8 loop (more live variables in the hottest loop), 8% with blocks of 2048. Renan's
  decision: opt-in, the default products unchanged. Reverted.
- `Mat.matmul_precise` (tensor-array), `TF.matmul_precise`, `TG.matmul_precise`: each block's columns of A and rows of B
  copied out, the first block's product into C, each next one's added (as matmul_acc), so a cell is ((x0 + x1) + x2) ..
  with each block's dot as usual. Up to 1024 steps it is the plain product. Tests: `tensor-array/tests/blocks.bend`
  (every cell against dotr's blocks built independently, and the plain product up to 1024: "0 22"; the plain product
  in its place gives 196 differing words), tensor-fork's and tensor-gpu's `tests/precise.bend` against tensor-array's
  (GPU and CPU threads: "0 21").
- Speed at the head's shape (256 x 49,152 x 576, 16 threads, busy machine, 3 alternated runs): `TF.matmul_precise`
  0.38 s, `TF.matmul` 0.52 s; the blocks' slices of B (1024 x 576) fit the cache. On the GPU the slices are copied on the
  host: for accuracy, not speed.
- Published (Renan's decision): `bend-ml-tensor-array@0.1.14.0` (`0x0f6479f09ada7ae614e64e31e8f5a730`),
  `bend-ml-tensor-fork@0.1.2.0` (`0x5734508f2a6198d9a87a28d4c58bfbae`), `bend-ml-tensor-gpu@0.1.2.0`
  (`0xb9e60d53a545944cea5862de7643d281`). `make check` 82/82.
- tensor-gpu 0.1.2.1 (2026-10-18, published, `0x454d8eb5320624d5b121fdc9d78ee0a6`): `matmul_precise`'s blocks run as
  bangs that start at their place in A and B (`E` gains offsets `oa`, `ob`, 0 for every other product) instead of
  slices copied on the host, which pulled the device's pages back. BendTorch's SmolLM2-sized block on the GPU, 3 steps,
  3 alternated runs: 963-979 ms with 0.1.2.0, 690-702 with 0.1.2.1 (679-697 before the precise dX), the same losses.
  `tests/precise.bend`, `bits.bend` and `kernels.bend` pass on the GPU and the CPU threads; `make check` 82/82 once
  published.

## bend-ml-tensor and bend-ml-autograd frozen (2026-10-19)

- My decision: bend-ml is the foundation (nat-lemmas, tensor-array, tensor-fork, tensor-gpu, bpe-tokenizer, and
  binary-read until Bend reads files natively), with no models. `bend-ml-tensor` (lists of rows) is superseded by
  tensor-array, and `bend-ml-autograd`'s layers and training move to a separate training library. Neither gets a new
  version; the published ones stay on the hub, and the demos here keep importing them (`bend-ml-tensor@0.1.2.0`,
  `bend-ml-autograd@0.1.1.0`). Their hub descriptions stay as they are until a version would change them.
- llama.bend moved its last five list helpers off `bend-ml-tensor` into its own code, with the same bits (llama.bend
  NOTES, 2026-10-19).

## Bend 2.0.38 (2026-10-23)

- **Pin.** The same checklist as 2.0.37's: `scripts/setup.sh` (version and both SHA256 sums, computed from the release's
  tarballs, which publish no checksums file), `check_all.py`, the CI step, the README badge and setup line, CONTRIBUTING,
  the `Bend:` line of each package README, CLAUDE.md and "Pinned version".
- **Runtime options between `+RTS` and `-RTS`** (bendlang/bend#1530, breaking): `./x --threads 16` now passes
  `--threads 16` to the program and runs on the default thread count with no error, so the 1-and-16-thread checks would
  have passed while testing nothing. `check_all.py`, `test_published.py` and `bench/` pass `+RTS --threads N -RTS`; on
  `tensor-fork/tests/bits.bend` one thread takes 99% of a CPU and 16 take 591%.
- **Two changes in the checker's output**, no change in what it says: the defs outside the proofs are listed on one line
  per kind ("defs that depend on @unsafe: a, b") instead of one `- name` per line (bendlang/bend#1531), and the emitted C
  names functions in lower case (`FID____main_bmv_j41`). The counts and names of binary-read's (1), tensor-fork's (32)
  and tensor-gpu's (54) defs are the same, and `Bands.matvec` keeps its parallel join.
- **`make check-full`: 92/92**; `reference/test_published.py`: the published packages pass on 2.0.38.
- **Packages.** No source changed, so none is republished. tensor-gpu's header comment still says `--gpu off`; it goes
  with the next real change to tensor-gpu, as `bmv`'s comment did for 2.0.37.
- **GPT-2 timings, the same commit (`34f2be8`) built with 2.0.37 and 2.0.38**, 7 alternated rounds in one session on
  mains power (the evidence harness, `gpt2` block; medians and interquartile ranges, ms per token): one thread 136.6
  (135.5-137.1) on 2.0.37 against 136.2 (134.6-137.4) on 2.0.38; 16 threads 105.0 (104.4-106.4) against 106.1
  (104.7-106.8). No difference beyond the spread, the same tokens, the same peak memory; the binary is 4 KB smaller
  (402,656 bytes against 406,656).

## Guards for the runtime options (2026-10-23)

- Since Bend 2.0.38 a runtime option written outside `+RTS ... -RTS` is not an error: the program gets it as an argument
  and runs on the default thread count, so a 1-and-16-thread check passes while testing nothing. After fixing about 60
  such calls by hand across the projects, I added three guards:
  1. `scripts/check_rts.py`, run by the checks (and CI): it fails on any tracked line with `--threads` or `--gpu` left
     once the `+RTS ... -RTS` spans are taken out, except the lines in `rts-allow.txt`, each with its reason (the log,
     other programs' own `--threads`). `--self-test` shows it finds a bare option and passes a bracketed one; a bare
     `--threads` planted in a Makefile fails the checks.
  2. Test programs that take no arguments refuse any, with exit 2 and a message that names `+RTS` (`IO.args()` holds the
     program's name only, on C and on JavaScript; the runtime takes `+RTS ... -RTS` out first). The checks run one with a
     bare `--threads 16` and require the refusal.
  3. `scripts/rts_probe.py`: a parallel program run with `+RTS --threads 1 -RTS` must use at most 1.5 cores, and with
     `--threads 16` several. Local only: CI sets `SKIP_RTS_PROBE=1`, and it skips itself under 8 cores. With a wrapper
     that drops the bracket (a runtime that ignores it), one thread used 10.1 cores and the probe failed, as it should.
  On this repository: the tests of tensor-fork, tensor-gpu and tensor-array refuse arguments (five of them returned a
  String and now print it, so `check_all.py` compares the text without quotes); the probe runs tensor-fork's bits test,
  1.00 and 6.5-6.7 cores.

## Bend 2.0.39 (2026-10-24)

- **Pin.** The same checklist as 2.0.38's: `scripts/setup.sh` (version and both SHA256 sums, computed from the release's
  tarballs), `check_all.py`, the CI step, the README badge and setup line, CONTRIBUTING, the `Bend:` line of each
  package README, CLAUDE.md and "Pinned version". Nothing in the code changed.
- **What could touch us:** `bend --publish` now sends only files inside the entry's directory (a `../` import, a symlink
  out of it or a linked `LICENSE` is refused before mining, #1836). No package folder here has a symlink or a `../`
  import, so publishing works as before. A read-only walk of a list now borrows it when a sum type mixes a word and a box
  (#1805), and a memory fault ends the program by its signal instead of exit 1.
- **`make check-full`: 96/96** (the 92 of 2.0.38 and the runtime-option guards), `Bands.matvec` keeps its parallel join,
  and `reference/test_published.py`: the published packages pass on 2.0.39.
- **Packages.** No source changed, so none is republished.

## binary-read 0.2.0.0: 64-bit offsets, BF16, reads into an array (2026-10-24)

- **Why.** BendTorch's loader for SmolLM2-1.7B needs offsets past 4 GiB (a 3.4 GB BF16 safetensors file, a 6.8 GB F32
  one) and BF16 reads. Its night branch `reader64` (2026-10-21) had them in a vendored copy of this package, imported
  by a `../` path. Since Bend 2.0.39 `bend --publish` refuses files outside the entry's directory (#1836), so they move
  here, where BendTorch can import them from the hub.
- **What.** Five new effects next to `read_f32`, which is unchanged: `size64`, `read_f32_at`, `read_bf16_at`,
  `read_f32_into`, `read_bf16_into` (C in `read_at.c`, JavaScript in `read_at.js`, the code of the vendored copy). Base
  in 2.0.39 still has no 64-bit integer and `File.read_at` takes a U32 offset, so offsets and sizes cross as two U32s
  (hi, lo).
- **Tests** (`binary-read/tests/test_read_at.py` over `read_at.bend`, in `make check` on both lanes): 28 reads around
  2, 4 and 8 GiB of a sparse 8 GiB file give the file's bits, including short reads, a hole, reads past the end, reads
  into a cell offset with the neighbouring cells untouched, and the U32 `read_f32` up to 4 GiB. Reads larger than the
  array stop at its capacity. 10,019 BF16 numbers written by PyTorch, at offsets 0 and 6, equal `bf16.to(torch.float32)`
  bit for bit. The JS lane canonicalizes NaN payloads, as for `read_f32`. `make check`: 89/89.
- **Published** as `bend-ml-binary-read@0.2.0.0`, hash `0x5240900a1da5d0b346237e15fbea87a9` (6 files). The README's
  table, the GPT-2 demo and `reference/test_published.py` (which now also reads BF16 at a byte offset on both lanes) use
  it. I posted the #1843 comment the same day.

## GPT-2 on Bend 2.0.39 against 2.0.38 (2026-10-24)

- The same commit (727165d) built with both, the cross-system harness, idle machine, 7 alternated rounds: 128.2 ms a
  token on one thread with 2.0.39 against 138.1 with 2.0.38 (ranges 127.3-129.9 and 135.9-140.2), 85.9 against 106.1 on
  16 threads (83.2-87.3 and 103.6-109.0). The same output with both; peak memory 831 MB on one thread with both.
- Hardware counters (`perf stat`, 33 tokens, 3 alternated rounds, one thread): 1.4% fewer instructions and 7% fewer
  cycles with 2.0.39, about as many cache misses: more instructions per cycle, not less work.
- The README says it in a line; its charts still show the earlier numbers.

## B6: BendTorch's general lemmas in nat-lemmas (2026-10-24)

- `add4` (`(a + b) + (c + d) = (a + c) + (b + d)`) and `mul_dist_l` (`k * (a + b) = k*a + k*b`) move from BendTorch's
  `PROOF.bend` into `nat-lemmas/main.bend` as laws, with the same proofs over the package's own `add_assoc`,
  `add_swap`, `mul_comm` and `mul_dist`. `bend nat-lemmas/main.bend --verdict`: ALL PROOFS CHECK. `list_laws.py
  --check-readme`: 29 laws, README ok. `make check-full`: 96/96.
- The other lemmas B6 named in the plan of 2026-10-15 (`drop_app`, `len_take`, `len_softmax`'s list part) are no longer
  in BendTorch. Its `sub0` and `app2` are one-liners tied to their proofs and stay where they are.
- **Published** as `bend-ml-nat-lemmas@0.1.2.0`, hash `0x09966385f3a8541fb22fd49450cdf477` (2 files). The README's
  table, `examples/symbolic_reshape.bend` and `reference/test_published.py` (which now type-checks `add4` against its
  statement) use it. tensor, bpe-tokenizer and autograd keep importing 0.1.0.0, as published. BendTorch imports the two
  lemmas from it instead of keeping copies.

## tensor-array 0.1.15.0: eight partial sums a dot, two cells of C a pass (2026-10-25)

- **Why.** In BendTorch's SmolLM2-135M step the products are 76-86% of one thread's time. `perf annotate` of `t8_dot`:
  clang vectorizes it with SSE, about 20 instructions and 3.9 cycles a cell of 8, and the loop waits on its four sums'
  chain (two dependent additions a cell). Six variants were tried on SmolLM2's three linear-layer products (my private notes).
  Eight sums alone gave 7.6% fewer cycles; cells of 16 cut instructions but not cycles on the short dots; two columns of
  C a pass with today's order made clang's vectorizer shuffle the two dots' sums across lanes (2x slower).
- **What.** Each sum is now lane q of every cell (product p into sum p mod 8), combined at the end as `dotr` combines
  its eight rotating sums (`t8_comb` with rot = k mod 8), and `t8_cols`/`t8_lcols` compute two cells of C in one pass
  over k, so each cell of A is read once for both. The scalar loop (`dotr`, one-row products, `Bands.matvec`) keeps
  the same order: `tests/t8.bend` still gives 0 differing words between the cells of 8 and the scalar loop, every k
  from 0 to 19, the three layouts, sequential and parallel.
- **Result** (idle machine, 3 alternated rounds): over the three products, one thread, 315.6 -> 243.4 Mcycles (-23%;
  `nt` -29%, `tn` -7%, `nn` -31%); 16 threads 8-24% faster. Against a float64 dot the error is about 25% lower at k =
  256 to 1536 (a simulation of both orders on 20,000 random dots each). Every product's last bits move.
- **The cost**: one-row products, where the scalar loop now rotates eight sums. GPT-2's generation (all matrix ·
  vector) took 5.0 s instead of 4.65 s for 32 tokens on one thread (busy machine, 2 rounds), the same on 16 threads; two
  products a step was worse (5.9 s). So the GPT-2 demo and the `Bands` benchmarks stay on 0.1.14.0, and the MNIST
  demo (batches of 100) moves to 0.1.15.0.
- **tensor-fork 0.1.3.0** (k mod 8 to the cells) and **tensor-gpu 0.1.3.0** (eight sums a cell, generated in 4 x 2
  tiles: 4 x 4 would carry 128 sums a lane; on 2026-10-25 the four products of the README took 15.5 ms in all against
  0.1.2.1's 16.0, 2 rounds, CPU not idle) on the new tensor-array, both checked with its bits on the CPU and the GPU.
- Published: `bend-ml-tensor-array@0.1.15.0` `0x054428f37dcef26dfcdf73a81af76b07`, `bend-ml-tensor-fork@0.1.3.0`
  `0x75a8d2c438b6e6aeea7459234622dfd6`, `bend-ml-tensor-gpu@0.1.3.0` `0x44d4ef8d5e110dfdde14372a07d96ade`. `make
  check-full` 99/99 (GPU included); `reference/test_published.py` passes on all three.

## tensor-array 0.1.16.0: 0.1.14.0's code again (2026-10-25)

- Moving BendTorch to 0.1.15.0 made its SmolLM2-135M step slower, not faster: `train 1` on one thread 14.2 -> 24.6 s,
  `train 3` on 16 threads 10.8 -> 13.0 s (busy machine, 2 rounds each, the same programs otherwise). `perf annotate`:
  inside the whole program clang vectorized `t8_dot2` (the two-cell pass) with shuffles across lanes, as it did with
  the probe's c0, where in the probe alone it had vectorized it cleanly. The probe's 23% does not carry over.
- With one cell a pass and 0.1.15.0's eight sums (the same bits as 0.1.15.0), the step took 14.1 s on one thread and
  2% less on 16: nothing gained, every product's bits moved, and `test_tiny_rt`'s 3 x 24 run failed its per-tensor
  rule (b0.wu at 5.1x PyTorch float32's distance from float64, 2.4x with the old order; the whole model at 1.13x against
  0.99x). So the eight-sum order is dropped.
- Published 0.1.14.0's code as `bend-ml-tensor-array@0.1.16.0` `0x0159e1f0f11cc1d285ac6a993d19ba8a`, with
  `bend-ml-tensor-fork@0.1.4.0` `0xd13098b0f80022977b3ddb83a57e3c50` and `bend-ml-tensor-gpu@0.1.4.0`
  `0x6a4b8944ce74c49ba240bff44915995a` (0.1.2.0's and 0.1.2.1's code) on it, so that the newest versions on BendHub are
  the good ones; their bits are 0.1.14.0's. The READMEs mark 0.1.15.0 and 0.1.3.0 as not recommended. `make check-full`
  99/99 with the published packages; `reference/test_published.py` passes.
- Lesson: a loop's speed measured in a probe is not its speed inside the program that uses it (clang's choices depend
  on the code around it; `memory/compiler-schedule-noise.md`). Time a change to a shared kernel in its biggest user
  before publishing it.

## tensor-array: Mat.softmax_ce over the array (2026-10-26, published as 0.1.17.0 on 2026-10-27)

- MetalBend measured `Mat.softmax_ce` walking each row as a list five times, and the same operations over the array
  3.4x faster. `cea_rows` now does them in place with tail loops, in the list version's order (the max from the first
  cell, exp(x - max) summed from +0.0, p = e / s, the loss term read before the row is overwritten, (p - onehot) / n),
  and `Mat.softmax_ce` uses it. `ce_rows` stays as the reference.
- Bits: `tensor-array/tests/ce_array.bend` compares both versions word for word on 2x3, 100x10, 7 rows of 49,152, 1x1,
  and 5x10 with 3 and with 7 labels (one row per label, as before), logits with -0, inf, NaN and a subnormal, labels
  past the row: all 0. A mutant that shifts the one-hot by a column is caught. In `make check`.
- Cost, user-mode counts on CPU 3 (the same output): 64 rows of 49,152 take 417 M instructions and 150 M cycles against
  1,260 M and 455 M (3.0x, the fill included in both); the MNIST demo's 50 batches (rows of 10) take 8,598 M
  instructions against 8,613 M, the same `train_loss` and accuracy. So it matters for wide rows, not for MNIST.
- Not done: the rows in parallel. tensor-array shares no array (no `Array.fork`), so each node of a fork tree would
  clone the whole matrix, and on a loop bound by memory the copies cost what the threads give back. BendTorch, the
  user with wide rows, has its own cross-entropy over arrays.
- Timed on an idle machine (2026-10-27, 64 rows of 49,152 on 16 threads, alternated rounds): 0.137 s against
  0.505 s for the published list version, 3.7x.
- The rows in parallel were tried after all (`Mat.softmax_ce_par`, rows on up to 2^par tasks, the same bits on 1 and 16
  threads): 0.139 s on 16 threads against the sequential 0.138, and 1.43x slower on one thread, because each half of the
  fork tree copies its rows. Dropped.
- Published: `bend-ml-tensor-array@0.1.17.0` `0x7a3ad9c30a648ef09dd908b6468f25ea`. The MNIST and GPT-2 demos and the
  benchmarks moved to it; `tensor-fork` and `tensor-gpu` 0.1.4.0 stay on 0.1.16.0 until their next versions. `make
  check-full` 101/101 with it; `reference/test_published.py` passes.

## tensor-gpu: counter-based random fills (2026-10-27, published as 0.1.5.0 on 2026-10-27)

- Asked in bend-ml #23 (adeerkhan): a fill bang for uniform and Gaussian noise, so a generative training step does not
  make its noise on the host. `fill_uniform`, `fill_gauss`, `uniform_mat` and `gauss_mat` make n numbers of a counter s
  in one bang over `run1_new`, a lane a cell (uniform) or a pair of cells (Gaussian). Four defs outside the proofs,
  pinned in `check_all.py` (58 in all).
- The words: the counter hash and the uniform are mlbend-generative 0.1.0.0's (the test checks 2^20 uniforms against its
  formula: 0 differ), Box-Muller over (2p, 2p + 1). ln, sin and cos are mine, in `+ - * /` and the exponent's bits
  (ln from atanh's series on [sqrt(1/2), sqrt(2)], sin and cos by Taylor on [0, π/4] from the angle's 24 bits, so the
  reduction is exact): with `F32.log`/`sin`/`cos` the GPU would give other bits (the known limit of bendlang/bend#1305).
  Against libm: ln at most 2 ulp (2^20 points of the uniform grid), sin and cos 1 ulp (all 2^21 arguments), a Gaussian
  1.3e-6 from Box-Muller with libm's functions (2^18 cells; mostly that formula's 2π written as `6.2831855`).
- `tensor-gpu/tests/fill.bend`, in `make check`: the fills against their cell functions on the host, bit for bit (n =
  1, 2, 7, 1000, 16389, 70001 and a 256 x 3072 Mat), the libm distances and the moments of 2^20 numbers; the same 13
  lines on 1 and 16 threads, on the GPU (RTX 4050) and on the JS lane. With libm's sin and cos put back in the leaf the
  GPU run differs (69,913 words of the Mat) and the CPU threads do not, so the test sees the GPU lane.
- `reference/test_rng.py`: the same operations in NumPy's float32, in the same order, give the same words on 8,192
  cells (4,096 from the bangs, 4,096 where the U32 indexes wrap), so a twin in Python can check the noise bit for bit.
  It catches a changed sine coefficient (287 words) and a changed hash constant (all).
- The issue's premise, checked on the noise alone: mlbend-generative's host path for the issue's size
  (`TA.Mat.from_list(256n, 3072n, G.noise_of(s, 786432n))`, compiled, one thread) took 233 M user instructions on
  2026-10-27, and `gauss_mat` with `+RTS --gpu off --threads 1 -RTS` 93 M (a checksum pass included in both). That is
  tens of milliseconds, not the ~7 s a step the issue attributes to the generator, so the host time of that step is
  somewhere else (my reply on #23 asks for the program). Timed on the idle machine (2026-10-27, 100 fills of
  256 x 3072, whole programs, three runs each): the host list 1.98-1.99 s on one thread, about 20 ms a fill;
  `bench/fill_gauss.bend` 0.75-0.76 s on one thread, 0.60-0.65 s on 16 and 0.68-0.70 s on the RTX 4050 after a first
  run of 2.75 s (the kernel's compile), so 6-7.5 ms a fill on every lane, the same checksum on all of them.
- Offset fills, asked on #23 by adeerkhan so a batch can be sliced: `fill_uniform_at(s, i0, n, c)`,
  `fill_gauss_at(s, i0, n, c)`, `uniform_mat_at(s, i0, r, m)` and `gauss_mat_at(s, i0, r, m)` make cells
  i0 .. i0 + n - 1 of counter s, output cell k the cell function at i0 + k (i0 a `U32`, wrapping mod 2^32). His
  condition was that the Gaussians' pairs stay global, not per slice: a lane makes the global pair i0 / 2 + j and
  writes its halves at 2j - (i0 mod 2) and the next cell when they lie in the slice, so an odd i0 starts with a sine
  half. The plain fills are now the case i0 = 0, with the same words (the 13 lines of `fill.bend` and the twin's 8,192
  words unchanged). Four more defs outside the proofs (62). `fill.bend` adds 12 lines: 8 offset fills against their
  cell functions (odd and even i0 and n, n = 1 at an odd i0, an i0 near 2^32 that wraps), 3 slices against a full
  fill, and 16 rows of a `gauss_mat_at` against the 256 x 3072 `gauss_mat`, the same on 1 and 16 threads, the GPU and
  the JS lane; with the parity dropped from the leaf the 8 Gaussian slices at an odd i0 differ. The twin adds two
  odd-i0 slices (4,095 cells that wrap, 777 cells): 13,064 words, 0 differ.
- 0.1.5.0 imports tensor-array 0.1.17.0 instead of 0.1.16.0: Bend treats two versions' `Mat` as different types, so
  a program on 0.1.17.0 (the version the README now lists) could not pass its matrices to a tensor-gpu on 0.1.16.0.
  0.1.17.0 only adds the cross-entropy over the array; the products are 0.1.16.0's, and the bit tests pass unchanged on
  every lane. `reference/test_published.py` now reads the tensor-array a published package imports from its published
  source, not the local one, so the published 0.1.4.0 is still checked against 0.1.16.0.

## tensor-array: the law to_list_len and the empty to_list (bend-ml #22, 2026-10-27, published as 0.1.18.0 on 2026-10-27)

- Contributed by adeerkhan (pull request #22, related to #20), merged into `devel` on 2026-10-27.
- The fix: `Mat.to_list` read `Nat.sub(r*c, 1) + 1` numbers, and `Nat.sub(0, 1)` is 0 on `Nat`, so a matrix with 0
  rows or 0 columns gave a one-element list read from an empty array. `Mat.to_list_count` matches on the count instead,
  and 0 gives `Nil`.
- The law `to_list_len`: `Mat.to_list` reads exactly `r*c` numbers, the empty case included (by `read_ml_len`, the
  count of `read_l` through `to_list2`, and `to_list_count_len`).
- The numbers themselves are tested, not proved: `tensor-array/tests/roundtrip.bend`, in `make check`, runs
  `Mat.of_list` then `Mat.to_list` on 11 shapes (0 x 0, 0 x 5, 5 x 0, a row, a column, rectangles) with -0, infinities,
  NaN and a subnormal, word for word, and prints 0. A content law needs the checker to follow `Array.set`/`Array.get` on
  a neutral array, which Base has no lemma for (the same reason `leaf_len` and `band_len` count lists).
- Every other def is 0.1.17.0's, so the products and the cross-entropy keep their bits.
- Published: `bend-ml-tensor-array@0.1.18.0` `0xf4dfe0b415f12cd7b6b3e20aa7cc5aa0`, then
  `bend-ml-tensor-gpu@0.1.5.0` `0x6538b6a56d11b5a4d65ef7d8b18c1f9f` with the fills and the offset fills, moved from
  tensor-array 0.1.17.0 to 0.1.18.0 (through `scripts/gen_tensor_gpu.py`; the generated file changes only in that
  import) so that every package in v1.8.0 uses one `Mat`. The products' bit tests and `fill.bend` pass unchanged on 1
  and 16 threads, the GPU and the JS lane. `tensor-fork` 0.1.4.0 stays on 0.1.16.0. The demos and the benchmarks moved
  to 0.1.18.0. `reference/test_published.py` now applies `to_list_len`, checks that a published 0 x 5 `Mat.to_list` is
  empty (0.1.17.0 gives one number) and that a published `fill_gauss_at` at an odd offset sums like its cells. `make
  check-full` 110/110; `scripts/check_rts.py` passes.

## bend-lint 0.1.1 (2026-10-28)

- `package.json` asks for bend-lint ^0.1.1 and `bend-lint.json` for `bend-lint-rules@0.1.1.0`, which adds
  `performance/template_value_field` (a value field of a record of functions that reads a template, rebuilt at every
  use; found in BendTorch). It is on at upstream's severity, `information`. `make lint`: the same 44 findings as with
  0.1.0 (file, line and rule), none from the new rule, so nothing new to measure.

## tensor-array: three laws about Base's Array (bend-ml #26, 2026-10-29, on devel, not published)

- `size_set`, `get_after_set` and `get_other_set` move from `docs/upstream/array_set_laws.bend` into
  `tensor-array/main.bend`, with their helpers renamed `ASet.*` (three names, `G`, `K` and `second`, were already taken
  there). The proofs are unchanged: one pass over the tree proves every fact the step needs at once, because a proof may
  use an array only once. adeerkhan asked for them in #26; the round trip `Mat.to_list(Mat.of_list(xs)) == xs` on top
  of them is his next PR. Upstream, bendlang/bend#1934 asks whether Base should state them itself.
- `get_other_set`'s condition is `ASet.Apart` (the two descents split before a leaf), not "the masked indices differ",
  which is false on an unbalanced tree. `tensor-array/tests/array_laws.bend` uses the laws on concrete trees and prints
  `(1.5, 2.5, 9.0)`, the 9.0 being a write at 2 that a read at 3 sees. It runs on the JavaScript lane only: the C runtime
  stops with `runtime fail-stop` on the hand-built unbalanced tree (the original file does the same).
- `bend` and `bend --verdict` pass on `tensor-array/main.bend`; changing `size_set`'s right side to 0 makes `bend`
  refuse it. Every other def is 0.1.18.0's, so no bits change.

## bend-lint 0.2.2 (2026-10-30)

- With 0.1.x in `node_modules` the rules no longer built (a type mismatch on the rule API), so `make lint` stopped
  before any finding; `package.json` asks for ^0.2.2 and `bend-lint.json` for `bend-lint-rules@0.2.2.0`.
- 0.2.2 reports 49 findings (0.1.1: 44). New among them: `gpu_fit` on the eight `root1!`..`root4_new!` bangs of
  tensor-gpu, and `missed_fork` on `ASet.side`, the laws added to tensor-array on 2026-10-29. None is taken: each was measured
  or explained in the 2026-10-16/17 passes, or sits in a proof, a benchmark (the repetition is what it measures), an
  upstream repro or a one-shot test. Each now carries a `disable` directive with its reason; tensor-gpu's comes from
  `scripts/gen_tensor_gpu.py`, which writes the file.
- `make lint` passes the tracked files without `tensor/` and `autograd/`, frozen since 2026-10-19, so their sources stay
  as published (their 11 findings are proofs and small scalar trees). Result: 0 findings, 39 suppressed. Comments only:
  every edited file checks as before.

## tensor-fork 0.1.5.0 on tensor-array 0.1.18.0 (2026-10-30)

- tensor-fork 0.1.4.0 imported tensor-array 0.1.16.0, so a program that used it with tensor-gpu 0.1.5.0 or tensor-array
  0.1.18.0 held two `Mat` types: BendTorch's bump to 0.1.18.0 failed in the three files that import tensor-fork
  (`expected ...main.Mat`, `observed TA.Mat`, in `lin_fwd`; reported on #23). Pull request #29 by adeerkhan moved the
  three imports to 0.1.18.0; merged into `devel` after `make check` 101/101.
- Published `bend-ml-tensor-fork@0.1.5.0` `0x236efa65086abc5955a9e74563e24668`: the same code and bits as 0.1.4.0.
  `make check` 101/101 with it; `reference/test_published.py` takes it from the README table.

## tensor-array 0.1.19.0, ready to publish (2026-11-01, not published)

- The three Array laws of 2026-10-29 (`size_set`, `get_after_set`, `get_other_set`) go out as 0.1.19.0 without the
  round trip `Mat.to_list(Mat.of_list(xs)) == xs`, my decision: that law needs a lemma about `Array.new`'s trees (two
  different indices reach different leaves) and four `U32` facts Base does not state; `tests/apart.bend` (#28, by
  adeerkhan) checks the lemma on every pair of indices through depth 7, and #26 stays open for the law.
- The header and the README say 0.1.19.0; `git diff` against 0.1.18.0's commit adds lines and changes only the version
  in the header, so every def 0.1.18.0 had keeps its code and bits. `list_laws.py --check-readme`: 33 laws in 5
  packages, ok. `bend tensor-array/main.bend --verdict`: ALL PROOFS CHECK.
- The package table, the badge (33 laws), the diagram, the demos, the benchmarks and `reference/test_published.py` stay
  on 0.1.18.0 until it is on BendHub: `test_published.py` reads the table, so a version there that the hub does not
  have fails the checks. tensor-fork and tensor-gpu 0.1.5.0 keep importing 0.1.18.0.

## tensor-array: the Array laws on the C lane (2026-11-01)

- `tests/array_laws.bend` runs on the JavaScript lane only: the compiled runtime keeps an `Array` as one flat block and
  stops with `runtime fail-stop` on its hand-built unbalanced tree (filed upstream by adeerkhan as bendlang/bend#1980).
  `tests/array_laws_c.bend` uses the same three laws on perfect trees only (an 8-cell literal and a hand-built tree of 4
  leaves), so both lanes print `(1.5, 2.5, 3.0, 9.0)`: get after set, a write at 13 (wrapped to 5) leaving cell 2
  alone, and on the 4-leaf tree a write at 2 leaving cell 3 alone and seen by a read at 2. `make check` runs it on both
  lanes and with `--verdict` (4 checks; 108 in all on this machine with CUDA).

## Peak virtual memory: 10.6 GB against 41 GB, explained (2026-11-01, Bend 2.0.39)

The open question of 2026-10-06 and 2026-10-09 (GPT-2's peak virtual size 41 GB in some runs, 10.6 GB in others).
It is address space the runtime reserves, and its size follows the thread count, not the model:

- Measured with `scripts/peak_rss.sh`'s method plus a copy of `/proc/<pid>/maps` at the peak, GPT-2 `fast.bend`
  compiled with 2.0.39, "Hi" + 1 token (busy machine; sizes only, no timings):

  | `+RTS --threads` | peak virtual | peak resident | mappings of 256 MiB or more |
  |---|---|---|---|
  | 1 | 10,634 MB | 825 MB | one of 8 GiB, one of 2 GiB |
  | 2 | 10,634 MB | 825 MB | (same as 1) |
  | 4 | 16,421 MB | 829-837 MB | one of 8 GiB, four of 2 GiB |
  | 16 | 41,094 MB | 833-840 MB | one of 8 GiB, sixteen of 2 GiB |

- Where they come from, in the C the compiler emits (`bend X.bend -o x.c`): the heap ("corpus") is one
  `mmap(MAP_PRIVATE | MAP_ANON | MAP_NORESERVE)` of 8 GiB (`1ull << 33`) at a high fixed address, and it doubles in
  place when it fills (`corpus_grow`, up to 2^43 bytes). Every thread that runs Bend code gets its own 2 GiB stack
  (`pool_stack`, `1ull << 31` plus a guard page), the main thread too. `pool_open` starts the `threads - 1` workers at
  the first parallel split, not at start-up.
- So peak virtual = 8 GiB x 2^k (k heap doublings; 0 for GPT-2) + 2 GiB x (1 + workers started) + ~0.4 GB of program,
  libraries and the IO thread. 16 threads: 8 + 32 GiB = 41 GB; 1 thread: 8 + 2 GiB = 10.6 GB. With 2 threads the demo
  keeps its weights as one block (bands only above 2 threads), never splits, starts no worker and stays at 10.6 GB.
  That is probably why 2026-10-09's shorter prompt showed 10.6 GB (not re-measured; those runs were on Bend 2.0.3x): a
  run that ends before its first parallel split never starts the workers. On 22 threads the same arithmetic gives
  ~52 GB (computed, not measured).
- None of it is memory in use: the pages are `MAP_NORESERVE` and only touched pages become resident (840 MB at 16
  threads against 825 at 1, the workers' stacks and heap pages). It matters under a virtual memory limit: with
  `ulimit -v 20000000` (about 19 GiB) the 16-thread run stops with `bend: reservation failed` (exit 1) after printing
  the prompt ids, while the 4-thread run finishes. Under `vm.overcommit_memory = 2`, which ignores `MAP_NORESERVE`, the
  same is likely (not tested; this machine runs mode 0).
- Nothing to change in bend-ml: the sizes are the runtime's. The GPT-2 README's "reserves ~41 GB of address space,
  which is not memory in use" stays true for 16 threads.

## The README numbers measured again on an idle machine (2026-11-01, Bend 2.0.39)

Pending since v3: the README charts still showed v1.3.2 (2026-10-16, Bend 2.0.37) and the matrix · vector and
compile-time results were from 2026-10-11 (Bend 2.0.36).

- Machine: Intel Core Ultra 7 155H, 32 GB, AC power, `performance` profile, nothing else running (idle Claude Code and
  Codex sessions at ~0.1% CPU). Load1 before each block: 0.32 (`make bench`, 05:43), 1.35 decaying from it
  (compile times, 05:57), 0.69 (the evidence blocks, 05:58); during the 16-thread runs it rises from the runs themselves.
- Method: the protocol of 2026-10-11 (black-box marginal cost, t(33 tokens) - t(1) over 32 for GPT-2 and t(600 batches)
  - t(50) over 550 for MNIST; cases in a seeded random order per round; 1 thread pinned to CPU 3; GPT-2 7 rounds, MNIST
  and the thread curve 5; peak memory from one extra run). Built with Bend 2.0.39 from tag v1.8.0 (`fast.bend` on
  tensor-array 0.1.18.0, as published; HEAD differs only in comments), next to v1.3.2 (Bend 2.0.37) as the anchor,
  PyTorch 2.14.1 and NumPy 2.5.3. Every case gave the same tokens or the same loss.
- `make bench` stopped at the GPT-2 row of `scripts/compile_times.py`: `bend --check-only` exits 1 on binary-read's
  foreign-code report although the check passes. Fixed in the script; the compile times were rerun alone.

Medians, ms (IQR in brackets):

| | 1 thread | 16 threads | peak MB (16 t) |
|---|---|---|---|
| GPT-2 v1.8.0, per token | 128.9 [126.4-129.9] | 84.7 [83.0-85.9] | 869 |
| GPT-2 v1.3.2, per token | 138.2 [137.5-139.1] | 105.9 [105.4-107.3] | 880 |
| GPT-2 PyTorch | 18.8 | 11.0 [10.8-11.2] | 1199 |
| GPT-2 NumPy | 18.6 | 14.8 [9.7-16.3] | 1007 |
| MNIST v1.8.0, per batch | 9.49 | 5.69 | 85 |
| MNIST v1.3.2, per batch | 20.03 | 7.75 | 107 |
| MNIST PyTorch | 0.49 | 0.42 | 592 |
| MNIST NumPy | 0.42 | 1.46 | 388 |

GPT-2 v1.8.0 by thread count: 128.9 (1), 129.7 (2), 84.5 (4), 79.4 (8), 83.8 (12), 84.7 (16), 78.8 (22); PyTorch 18.8,
13.0, 9.7, 10.3, 10.4, 11.0, 12.6. GPT-2 v1.8.0 starts in 0.80 s (v1.3.2 1.02 s), peak 831 MB on one thread.

What moved:

- The anchors held: v1.3.2 within 1% of 2026-10-16 (138.8 / 107.1 ms, 19.97 / 7.67 ms), PyTorch and NumPy within 2% on
  one thread. On 16 threads PyTorch (11.0 against 9.4) and NumPy (14.8 against 11.2) came out slower with a wide
  spread; the charts keep every reference system's numbers of 2026-10-11 and add v1.8.0.
- GPT-2: 138 → 129 ms on one thread, 106 → 85 on 16, as Bend 2.0.39 alone gave on 2026-10-24 (128 / 86).
  MNIST: 20.0 → 9.5 ms on one thread, 7.8 → 5.7 on 16, peak 107 → 85 MB.
- A loss in the chart's story: the thread slide said Bend keeps gaining up to 22 threads. v1.8.0 flattens after 4
  (84.5 ms; 78.8 at best), and so did v1.3.2 (107.8 at 4, 96.7 on 22); the slide now says it levels off.
- Matrix · vector (`bench/results/mv_bands-2026-11-01.txt` against 2026-10-11): unchanged within noise. The sequential
  products are 2-8% slower (768 x 768: 0.239 → 0.258 ms), under the 15% between sessions that I do not call a result;
  the 50257-row rows with 20 products swing both ways at 16 threads (one at 0.99 ms against 3.96) and are not results.
- Compile times (`bench/results/compile-times-2026-11-01.md` against 2026-10-11): checks 0.12-0.23 s, builds 0.71-3.56 s
  (GPT-2 4.11 → 3.56 s, its file 588 → 559 lines; the rest within 0.2 s).
- `numbers.json` holds the run as `rerun_2026_11_01`; `checks_quick`/`checks_full` are 108/119 (99/110 without CUDA).
  `make_media.sh --capture` refreshed the outputs: `make check-full` 119/119; `law_count.txt` reads 33 laws because the
  tree has tensor-array 0.1.19.0's source, not published, so the badge stays at 30.

## tensor-fork: softmax_ce with the rows in blocks (2026-11-01, on devel, not published)

- The rows in parallel, the second time. tensor-array's attempt of 2026-10-27 (`Mat.softmax_ce_par`) gave no gain
  because tensor-array shares no array: each half of its fork tree copied its rows. tensor-fork has `par3`, so
  `TF.softmax_ce(n, c, par, z, labels)` runs the rows on up to 2^par blocks that share three arrays through
  `Array.fork`: the logits (each block overwrites its own rows with their gradient), the labels (read; taken from the
  list into an `Array<U32>` once, a label past the row kept as c) and one loss term per row (each block writes its own
  cells). The rows are tensor-array's own loops (`cea_max`, `cea_exp`, `cea_p`, `cea_grad`); only the running loss
  moves out of the row: the term `log(max(p, 1e-12))` goes into its cell, and after the blocks `ce_sum` subtracts the
  terms from +0.0 in row order, as `cea_rows` does, so the bits are the same at every depth and thread count.
- Two cases stay sequential. More labels than rows: those rows reach past the matrix and may wrap around onto its first
  rows, so they run after the blocks through `TA.cea_rows`, in order (the same order as tensor-array's). A matrix with
  no columns (every row starts at cell 0) and `par = 0` run `TA.Mat.softmax_ce` itself.
- Bits: `tensor-fork/tests/ce.bend` compares the loss and every gradient cell with `TA.Mat.softmax_ce` at par 0..6 on
  eleven cases (2 x 3, 100 x 10, 7 x 49,152, 1 x 1, 5 x 10 with 3 and with 7 labels, 33 x 17, 64 x 4,096, 5 x 0, 0 x 10
  with no labels and with 3), tensor-array's `ce_array` values and labels: 0 differing words, on 1 and 16 threads. Three
  mutants are caught: a block that starts a row late (295,110 words), a label past the row read as 0 (174), the terms
  added instead of subtracted (24). It refuses arguments, as `bits.bend`. Not run on the JS lane: the interpreter grew
  past 26 GB on the wide cases and was stopped.
- Three more defs outside the proofs, pinned in `check_all.py` (35): `ce_par3` (calls `par3`), `softmax_ce2` and
  `softmax_ce` (reach it). No package with laws imports tensor-fork.
- Cost, counted, not timed (the machine was busy): user-mode instructions on CPU 3, one thread, 256 rows of 49,152, the
  fill included: 1,402.3 M at par 4 against 1,402.2 M at par 0 (tensor-array's loop), so the blocks add no copy. Whether
  16 threads give anything on a loop this bound by memory is the idle-machine question (Track B); until then the README
  makes no speed claim.
- `make check` 111/111 (108 before, with CUDA); `make lint` 0 findings.
- Not published: it would be `bend-ml-tensor-fork@0.1.6.0` (a new capability; the products' code and bits unchanged).

## tensor-fork: softmax_ce timed on an idle machine (2026-11-01)

- The question left open above: does `TF.softmax_ce` on 16 threads beat tensor-array's one-thread loop, with the same
  bits. `bench/ce_fork.bend` and `bench/ce_fork.py` (new): the logits filled, then `TF.softmax_ce` at par 0 (that is
  `TA.Mat.softmax_ce` itself), 4 or 6, or the fill alone; one thread pinned to CPU 3, 16 threads through
  `+RTS --threads 16 -RTS`; 11 rounds, every pair once a round in a shuffled order, medians and [min, max]. Idle
  before every round (load1 under 1.0, no process over 10% CPU, performance profile, mains). Results in
  `bench/results/ce_fork-2026-11-01.txt`.
- Result in a line: on wide rows, 2.9x at par 6 and 2.6x at par 4 for the whole program, fill included; on MNIST's
  100 x 10 it is slower, so par 0 there.

  | rows x cols | tensor-array, 1 thread | par 4, 16 threads | par 6, 16 threads | the fill alone |
  |---|---|---|---|---|
  | 1,024 x 49,152 | 367.3 ms [366.0, 370.7] | 143.7 ms [136.0, 145.9] (2.56x) | 125.6 ms [121.0, 134.9] (2.92x) | 83.1 ms |
  | 256 x 49,152 | 93.3 ms [91.2, 94.1] | 39.3 ms [36.3, 42.2] (2.37x) | 32.6 ms [31.4, 37.5] (2.86x) | 22.2 ms |
  | 4,096 x 1,000 | 30.7 ms [28.9, 31.5] | 15.6 ms [12.8, 19.7] (1.97x) | 12.2 ms [10.4, 14.5] (2.51x) | 7.3 ms |
  | 64 x 1,000 | 1.5 ms [1.4, 1.6] | 2.0 ms [1.8, 2.2] (0.74x) | 2.2 ms [1.7, 2.3] (0.67x) | 1.1 ms |
  | 100 x 10 | 1.1 ms [1.0, 2.3] | 1.9 ms [1.3, 2.1] (0.55x) | 1.9 ms [1.4, 2.2] (0.56x) | 1.0 ms |

  The fill is sequential and every variant pays it; without it (median minus median, an estimate) the cross-entropy
  itself goes from 284 to 43 ms at 1,024 rows, about 6.7x at par 6 (a second, separate run of 11 rounds gave 6.1x).
- Bits: the loss word and the sum of all gradient words are the same for par 0, 4 and 6 on 1 and 16 threads at every
  shape (1,024 x 49,152: loss `1094078500`, gradient sum `2971427842`); `tests/ce.bend` stays the word-for-word check.
- One thread costs nothing: par 4 and 6 within 1% of par 0 at every shape. tensor-array on 16 threads is its one-thread
  time (366.7 against 367.3 ms), as expected of a loop with no fork.
- Instructions (`perf stat -e cpu_core/instructions/u`, one thread on CPU 3, medians of 3): 1,024 x 49,152 6,123.3 M at
  par 0, 6,123.3 M at par 4, 6,130.5 M at par 6; 256 x 49,152 1,539.7, 1,540.4, 1,540.7 M (the fill differs from the
  1,402 M entry above, so the totals do too). On 16 threads `cpu_core` + `cpu_atom` grow to 8.0-9.4 G at 1,024 rows
  with runs 3 G apart: the waiting workers' spinning is counted, so it is not a measure of work.
- Schedule check, though the gap is far over 20%: the 1,024-row par 0 and par 4 programs compiled a second time ran at
  362.5 and 142.6 ms against 361.1 and 143.3 ms on 16 threads (the first harness run, same protocol).
- Losses: small matrices lose on 16 threads, 0.8 ms on 100 x 10 and 0.5-0.7 ms on 64 x 1,000, a cost of handing out the
  blocks; whether it is paid per call or once per run is not separated here, so MNIST-sized callers should keep par 0.
  Spread on 16 threads is up to 19% of the median (256 rows, par 4) against 2-4% on one thread. Par 6 beats par 4 on
  every wide shape (64 blocks balance 16 threads better than 16 blocks). MetalBend's preflight reported "busy" for the
  agent processes alone (claude, codex: present, under 10% CPU); the other checks passed.

## matvec_l's one-band cost, and the dot product unrolled by four (2026-11-01, on devel, not published)

The plan after v1.2 kept "`matvec_l`'s ~25% one-band cost on the 50257-row matrix" open (2026-10-06, measured on a busy
machine against `Mat.matmul_nt`). I measured what one band costs against the bare kernel it runs, then tried to make the
kernel cheaper in pure Bend. Results in `bench/results/mv_band_cost-2026-11-01.txt` (`bench/mv_band_cost.py`, two blocks
of 9 shuffled rounds on an idle machine, one thread pinned with `taskset -c 3`, 16 threads in `+RTS ... -RTS`).

- **The 25% is gone.** On 50,257 x 768, one thread, `Bands.matvec_l` with one band takes 26.7 ms and the bare `gemm` with
  x and y kept as arrays and reused 26.9-27.1 ms: the list in, the fresh output array and the list out add 4% of the
  instructions (483 M against 464 M per product) and no time. Exp. 14 (the gemm into an array, read back) had already
  removed what the 2026-10-06 number measured. So the cost of one band is the cost of the dot product: ~12 instructions
  per multiply-add.
- **Change kept:** `dotg` runs `dotr` unrolled by four: a round of four `dstep` (one step each: the pending product
  into `a0`, the sums rotated, the next pair read), then the last `k mod 4` steps through `dotr` itself. Every product
  goes to the same partial sum in the same order (four rotations bring the names back), so the bits are `dotr`'s.
  `dstep` compiles to an inlined helper; the loop runs 16% fewer instructions. Pure Bend, no `@unsafe`, no new law;
  `dotr` stays as it was (the remainder, `matmul_precise`'s blocks and `tests/blocks.bend` use it).
- **Bits:** `tensor-array/tests/dot4.bend` (in `make check`) compares `dotg` with `dotr` for every k from 0 to 40 with
  NaN, infinities and subnormals mixed in, with unit and wider strides, and three long dots: 0 differences; a mutant
  that drops the rotation gives 22 21 23 3. `bench/mv_band_cost.py bits` hashes every output of `Bands.matvec_l` (1 and
  2^4 bands) and `Mat.matmul_nt` on 9 shapes, 1 x 1 to 50,257 x 768: the same sha256 before and after. `tests/t8.bend`
  (cells of 8 against the scalar loop) and `tests/onerow.bend` still pass, and `make check` passes.
- **Result** (medians over 9 rounds, block A / block B):

| W | setting | before | after | change |
|---|---|---|---|---|
| 50,257 x 768 | one band, 1 thread | 26.73 / 26.69 ms | 20.07 / 20.01 ms | -25% / -25% |
| 50,257 x 768 | bare kernel, 1 thread | 26.95 / 27.09 ms | 18.74 / 18.84 ms | -30% / -30% |
| 768 x 768 to 3072 x 768 | bare kernel, 1 thread | | | -6% to -8% |
| 768 x 768 to 3072 x 768 | one band, 1 thread | | | -1% to +1% |
| all five shapes | 2^4 bands, 16 threads | | | -4% to +9%, inside the spread |

- **Schedule checks.** The rebuilt binaries were byte-identical, so the second block repeats the first with a fresh run
  order; the 25% held to the tenth of a millisecond. A control with the same `D4`/`dstep` structure but one step a round
  times like the old loop (26.8 ms, +0.5%), so the gain comes from the four steps a round, not from the rewrite.
- **Losses and leftovers.** The gain is the big matrix on one thread (154 MB of weights, read from memory); on matrices
  that fit in the cache the bare kernel gains 6-8% but the one-band call does not move, which I cannot explain yet. On
  16 threads nothing changes: block A read +2% to +9% on every shape, block B -4% to +4.5%, both inside the run-to-run
  spread (e.g. 3.15-4.33 ms against 3.43-4.62 at 50,257 rows); I do not count it as a loss or a gain. Eight steps a
  round were no faster (393 M instructions against 388 M, and a little slower in a quick check). After the change the
  list conversions show: one band is 20.0 ms against 18.8 for the bare kernel (+6.5%), the next thing to cut on one
  thread. Not measured: the GPT-2 demo end to end (it imports the published package); llama.bend, tensor-fork and
  tensor-gpu get the kernel only when they move to a version that has it.
- **Release:** the change sits in the tree's 0.1.19.0 source, which the README describes as 0.1.18.0's defs plus three
  laws; whether it ships as 0.1.19.0 or 0.1.20.0 is still open, and the README's version line needs a sentence either
  way.

## The GPT-2 weights decoded in parallel at the `ANode` halves (negative), and the band tree walked by depth (2026-11-01, on devel)

The v3.1 notes left "loading in parallel: split a band's `Array` by its `ANode` halves and decode each half in a parallel
let" open (2026-10-06, before binary-read). I tried it on today's loader. Results in
`bench/results/gpt2_load-2026-11-01.txt` (`bench/gpt2_load.py`, two blocks of 9 shuffled rounds on an idle machine, one
thread pinned with `taskset -c 3`, 16 threads in `+RTS ... -RTS`, "Hi" + 1 token, the demo's own "weights loaded in"
line in milliseconds).

- **Nothing is left to decode.** Since binary-read (2026-10-16) every matrix is one `pread` straight into its `Array`,
  already as F32; only the 0.1 M numbers of the biases and LayerNorms still go through byte lists. A profile of the
  load on one thread: the `Array.new` fill before each read, a `TA.Bands.zeros` tree filled with zeros, the kernel's
  copy of the file, and the drop of the zero tree. So the hypothesis became: does handing a band's halves to 16
  threads pay for itself at all?
- **It does not: an `ANode` split is a copy.** As the pitfall says, matching an `Array` copies each half into its own
  block, and building one from two halves copies them back. A 256 MiB probe: `Array.new` 24 ms; built from halves 4
  levels deep in parallel lets 168 ms on 1 thread and 128 ms on 16; split 4 levels and joined again 233 / 267 ms, with
  3-7x the memory. In the loader (medians, block A / B):

| variant | 1 thread | 16 threads |
|---|---|---|
| base (5a041a7) | 306 / 306 ms | 337 / 331 ms |
| each band split at its halves and joined, after the read | 770 / 771 ms (+152%) | 695 / 686 ms (+106%) |
| each band built from its halves instead of `Array.new` | 583 / 581 ms (+90%) | 459 / 458 ms (+38%) |
| band tree walked by depth (kept) | 218 / 217 ms (-29%) | 238 / 241 ms (-29% / -27%) |

  The parallel variants lose on both thread counts and give the same bits; discarded. A parallel fill or decode of one
  flat block needs `Array.fork` (`@unsafe`, tensor-fork's terms), and there is no decode left to give it.
- **Change kept:** `load_tree` in `demos/gpt2/fast.bend` walks the band depth `d` instead of building
  `TA.Bands.zeros(d, r, c)` and matching it. The zero tree held a zero-filled copy of every banded matrix (about 490 MB
  before the padding) that the loader dropped unread. The same rows split the same way (`TA.half`), so the bands are the same. Instructions for the
  whole run 5,404 M → 3,760 M on one thread. Demo only: no package changes.
- **Bits:** `reference/test_gpt2_load.py` (in `make check` when the split weights are present) builds the demo with its
  generation replaced by an FNV-1a hash of every loaded weight (every cell of every `Array` with its size, every list
  number) and compares it with a pinned value for 1 and 16 threads (their band layouts differ). The same hash for base,
  both `ANode` variants and the kept change; a mutant that reads each node's second half from the first half's
  offset gives a different 16-thread hash. `reference/test_gpt2.py`: 11 prompts against PyTorch, 0 failures. `make
  check`: 114/114.
- **Schedule check:** block B rebuilt every binary (byte-identical to A's) and ran a fresh order; every median moved by
  under 2%. The kept gap (29%) is above the 15-20% bar anyway.
- **Leftovers.** 16 threads still load slower than one (238 against 218 ms): 16 bands per matrix are 16 smaller reads,
  each into its own fresh array. What remains is `Array.new`'s fill (about 45 ms for these 490 MB, scaled from the probe) and the
  copy from the page cache; neither can be split without `@unsafe` or new C. llama.bend's loaders
  (`llama/load.bend`, `llama/main.bend`) build the same `TA.Bands.zeros` tree before reading into it; not measured
  there. MetalBend's preflight reported "busy" for idle agent processes only (claude, codex, under 3% CPU).

## Array's per-element cost against C, and read_l without the reverse (2026-11-01, on devel, not published)

The notes kept "the per-element cost of `Array`" open since 2026-10-11. I measured each operation against a C loop doing
the same work, then looked at the emitted C and the disassembly for where the instructions go. Results in
`bench/results/array_cost-2026-11-01.txt` (`bench/array_cost.py`, `.bend` and its C twin `.c`, three blocks of 9, 9 and 7
shuffled rounds on an idle machine, one thread pinned with `taskset -c 3`, arrays of 2^12 to 2^24 numbers, every Bend
output equal to C's).

| per element, 2^16 numbers (in cache) / 2^24 (memory) | Bend instr | C instr | Bend ns | C ns |
|---|---|---|---|---|
| `get` (a U32 sum) | 4.0 | 0.9 | 0.21 / 0.23 | 0.04 / 0.20 |
| fold (one F32 sum, tensor-array's loops) | 4.0 | 1.4 | 0.42 / 0.53 | 0.42 / 0.50 |
| `set` | 5.8 | 1.3 | 0.19 / 0.31 | 0.05 / 0.27 |
| `Array.new`, literal depth | 0.35 | 0.63 | 0.05 / 0.28 | 0.05 / 0.28 |
| `Array.new`, depth computed at run time (`cap_depth`, as `Mat.zeros`) | 8.0 | 0.63 | 0.43 / 0.45 | 0.05 / 0.27 |
| `Mat.to_list` + sum of the list | 43 → 34 | 13.5 | 4.36 → 2.80 / 6.6-7.2 → 4.04 | 1.38 / 5.2-5.7 |
| `Mat.to_list` + `Mat.fill_at` back | 45 → 36 | 17.5 | 4.2 → 2.7 / 6.5-7.0 → 3.84-3.89 | 1.39 / 2.9-3.1 |
| Base's `Array.to_list` (+ `Array.new`, sum) | 195-208 | 14 | 11.7 / 15.2 | 1.45 / 5.5-6.2 |

- **Where the instructions go.** `get` and `set` are what the pitfall says: an index mask and a load or store. clang
  unrolls the loop by four and hoists the mask, so a read is a `lea`, an `and` and a load-add, but the mask keeps the loop
  from being vectorized; C's loop is vectorized. In memory both wait on the same bytes (1.13-1.17x); in cache the gap is
  3-6x. The fold is bound by its one F32 addition chain on both sides (1.00-1.07x). That gap is bendlang/bend#1781 and
  #1936, and `Array.get_unchecked` (#1880, on main) already removes it for reads; nothing to change in Bend here.
- **`Array.new` with a computed depth is not vectorized on 2.0.39**: `blk_new`'s loop tests `(i >> c) == 0`, which clang
  cannot count, so it fills one cell at a time (8 instructions a cell, 0.43 ns). With a literal depth it is a vector fill
  as fast as C. bendlang/bend#1928 (merged for #1890, not in a release) fixes this loop; every `Mat.zeros` and the GPT-2
  loader's fill get it with the next Bend.
- **Change kept: `read_l` reads from the last index down.** It used to read up and reverse the list at the end (a second
  pass over every cell). Consing each number onto the list while stepping down gives the list in order with no reverse.
  Callers now pass the last index and its read; the seven call sites (`Mat.to_list`, `Mat.read_row`, `Mat.add_row`,
  `Bands`' leaves, the cross-entropy and count rows) changed accordingly. The two length laws that go through it
  (`leaf_len`, `read_ml_len` for `to_list_len`) got simpler: their base case holds by the definitions, so `rev_len` is gone.
  Pure Bend, no `@unsafe`. **Result:** -21% instructions and -35% to -45% time per element on both blocks (2.60 against
  4.00 ns at 2^12, 4.03 against 6.6-7.2 ns at 2^24). The list path is still 2.5x C's instructions: one cell allocated and
  freed per number.
- **Bits:** `tensor-array/tests/tolist.bend` (in `make check`) checks `Mat.to_list` and every `Mat.read_row` against a list
  built by a forward recursion on 8 shapes (1 x 1 to 5 x 1025, sizes just past a power of two included): 0 differences on
  both the old and the new code; a mutant that passes the first index instead of the last gives "0 5 12 63 1024 1025 1023
  5125" (an index mutant in `Mat.to_list` itself is refused by `to_list_len`'s proof). `bench/mv_band_cost.py bits` gives
  the same hashes for `Bands.matvec_l` (1 and 2^4 bands) and `Mat.matmul_nt` on its 9 shapes before and after. `make
  check`: 116/116.
- **Base's `Array.to_list` costs 13-15x a C loop** (195-208 instructions a cell): it walks by `match`, so every `ANode`
  copies its halves into fresh blocks, plus a block per leaf. tensor-array does not use it (read_l is a `get` loop). JS
  got a flat walk for the same reason (bendlang/bend#1661); C kept the walk. An issue draft is in my private notes.
- **Losses and leftovers.** The gain is in the conversion itself; I did not measure a whole program. The users are list
  APIs: one band of `Bands.matvec_l` reads 50,257 numbers back, about 0.07 ms of its 20 ms by the per-element numbers. The
  release question of the last two entries (0.1.19.0 or 0.1.20.0, and the README's version line) now covers this change
  too. Block B's preflight read load1 1.49 just after my own builds; block C waited for load1 under 1.0, rebuilt
  byte-identical binaries, swapped the order, and moved every median by under 5%. MetalBend's preflight reported "busy"
  for idle agent processes only.

## Release v1.9.0: tensor-fork 0.1.6.0 and tensor-gpu 0.1.5.1 on tensor-array 0.1.19.0 (2026-11-01)

- Published, in this order: `bend-ml-tensor-array@0.1.19.0` `0x54fd18094240d26f3074e1ee00279d63` (the three Array
  laws, the unrolled `dotg`, `read_l` without the reverse), `bend-ml-tensor-gpu@0.1.5.1`
  `0xa7c27951cd583387fb9278576d1236e0` (0.1.5.0's code on 0.1.19.0, regenerated by `scripts/gen_tensor_gpu.py`; the
  generated file changes only in its two version lines) and `bend-ml-tensor-fork@0.1.6.0`
  `0x00977eb08bd5a81deaf111443555211b` (`softmax_ce` with the rows in blocks, on 0.1.19.0; the products unchanged). The
  published sources are byte for byte the tree's. Versions by `docs/VERSIONING.md`'s rules applied to each package:
  tensor-gpu gains no API, so a fourth-number bump as 0.1.1.1 was; tensor-fork gains `softmax_ce`, so a new third number.
- Checked from a scratch folder: one program imports all three, passes the same `Mat` to `TF.matmul`, `TG.matmul` and
  `TF.softmax_ce`, and gets tensor-array's numbers (144 for a 2 x 3 x 4 product of 2s and 3s, ln 5 for a uniform 4 x 5
  cross-entropy on 4 threads).
- The demos and the benchmarks moved to 0.1.19.0; the README table lists the three versions and the badge 33 laws
  (`list_laws.py --check-readme` ok). `reference/test_published.py` now also applies `size_set` and `get_after_set` from
  the published tensor-array and compares the published `TF.softmax_ce` at par 2 with `TA.Mat.softmax_ce` on 64 x 1,000
  logits (loss and gradient sum, the same words). `make check-full` 127/127 (GPU included), so the README counts do not
  move; `test_published.py` passes on every package.
- Release number: v1.9.0, not the v1.8.1 I had planned. `docs/VERSIONING.md` gives the minor to a new capability and the
  patch to fixes and speed-ups without new API; tensor-fork's `softmax_ce` and tensor-array's three laws are new API, as
  `par1`..`par4` were for v1.5.0. The speed-ups (`dotg`, `read_l`, the GPT-2 loader) alone would have been a patch.
- Not re-measured for this release: GPT-2 and MNIST per token and per epoch on 0.1.19.0. The changes measured are the
  pieces (one `matvec_l` band -25% on one thread, `read_l` -35% to -45% per number, the GPT-2 demo's load -29%).
  The law `matvec_l_len` (in progress) stays out: its proof was written against the old `read_l` and does not check on the
  new one.

## tensor-array: matvec_l_len, the whole-tree length law (2026-11-01, on devel, not published)

- The open law of v3.1 ("`Bands.matvec_l` gives exactly r numbers"), proved: `law matvec_l_len`,
  `{bl_len(r, c, Bands.matvec_l(r, c, b, x)) == r}` for every `b : Bands<r, c>` and `x`, whatever the depth. It ships
  in the next tensor-array after 0.1.19.0; it adds no API.
- Why the direct induction failed: in a node it calls `join_len` on the two recursive results and on the induction
  hypotheses about the same calls, so each band's `Array` (and each copy of x) is used twice at run-time positions
  (`x2 (consumed more than once)`). `join_len` has to take the results at run time because it matches them to unfold
  `bv_join`.
- What works: each lemma returns a witness instead of a bare count. In plain words, instead of proving "this call gives
  n numbers" and then needing the call again to say anything else about it, each step hands back a receipt: the list it
  produced, a note saying "the result is exactly this list in its box", and the list's length. The list is plain data
  and can be reused; the arrays appear only in the note's type, which never runs. `WBL<r, c, s, n>` holds the list `y`
  (a `List<&2, F32>`), an equation `BL{bl_b(s), y} == s` (the result in its constructor, its bands written as a
  projection of `s`) and `length(y) == n`; `WAL` is the same for `read_l`'s `AL`. Each array is then used once, by the
  call that builds the receipt: `read_w` follows `read_l`'s recursion, `g_w` opens the gemm's `G`, `node_w` rewrites
  both halves into constructors with the two equations, after which `bv_join` unfolds and `app_len` plus `half_cover`
  count `y1 ++ y2`. `w_len` turns the receipt into the count.
- First written against the old `read_l` (build the list, then reverse it), it no longer checked once `read_l` read from
  the last index down (earlier today): `read_w` expected `List.reverse.go(...)` where the new code gives `v <> acc`.
  Redone on the new `read_l`, the proof got shorter, the same way `leaf_len` and `read_ml_len` did: with no reverse, a
  read of one number gives `v <> acc`, whose length is `1 + length(acc)` by the definitions alone, so `read_w`'s last
  step is `{==}` and needs neither `rev_len` (gone) nor `zero_out`; the recursion walks `idx - 1` instead of `idx + 1`,
  and `g_w` starts the read at index `p` (the band's last row) as `bv_g` does.
- 18 new defs, all added lines (`git diff` removes only `join_len`'s comment that called the law open); every existing
  def keeps its code. The 16 tensor-array test programs that compile give byte-identical C before and after.
  `bend tensor-array/main.bend` and `--verdict`: ALL PROOFS CHECK, no `@unsafe`, `?TODO` or axiom. Three mutants are
  refused: the claim `== 1n+r`, a node that appends the halves the other way round, and a one-number read that drops the
  number from its receipt. `list_laws.py --check-readme`: 34 laws in 5 packages, ok (the main README's badge stays at 33,
  the published count). `make check` 116/116; `make lint` 0 findings (bmv_w's two recursive calls carry a `disable`
  directive: a proof, never run).
- The same move should open other laws blocked the same way (a statement about a function applied to results that
  hold arrays): return the data part as a witness with an equation, instead of proving facts about the call twice.

## binary-read's JS lane on Bend 2.0.40 (2026-11-06, on devel, not published)

- On Bend 2.0.40 (2026-11-06) the JS lane of binary-read failed with `TypeError: sys.pread is not a function`, the
  published 0.2.0.0 included: its six reads called the runtime's internal `io_sys().pread`, and bendlang/bend#2063
  ("drop a dead pread binding") removed it, since Base itself had stopped using it when #1881 moved `File.read_at` and
  its twins to `fs`. The C lane was not touched. I found it running `make check` with 2.0.40 in place of the pin:
  113/116, all three failures binary-read's JS lane.
- The fix reads the same way Base does: `fs.readvSync(file, [chunk], position)` in place of `sys.pread`, with EINTR
  retried (libuv does not retry it for read) and the errno taken from the exception. Both files, the same loop
  otherwise; no change to the defs or the C lane.
- Checked on 2.0.39 and 2.0.40: `binary-read/tests/read_f32.bend` prints its expected lines on the JS lane, and
  `test_read_at.py --js` passes (the sparse 8 GiB file, capacity, `_into` and the 10,019 PyTorch BF16 numbers). A read of
  a file opened for writing fails with "Bad file descriptor" on both lanes and both versions, as the old code did on
  2.0.39. `make check`: 116/116 on 2.0.39; 115/116 on 2.0.40, the one left being the published 0.2.0.0, which keeps the
  old code until a new version is published. The pin stays at 2.0.39 until then.
- **Published** as `bend-ml-binary-read@0.2.0.1`, hash `0x9b2f1e30b64f7bfec4ec8990700827d7` (6 files, 18,455 bytes),
  with Bend 2.0.39. The package table, the GPT-2 demo and `reference/test_published.py` (through the table) use it:
  `make check` 116/116 on 2.0.39 and on 2.0.40.

## Bend 2.0.40 (2026-11-06, on devel)

- The pin moves from 2.0.39 to 2.0.40 (released 2026-11-06 02:06 UTC): `scripts/setup.sh` (the version and both
  Linux SHA256, the same as the release's asset digests), the CI step, `check_all.py`'s default `BEND_PIN`, the
  READMEs and CLAUDE.md. Lean stays 4.34.0. Dated numbers in the README stay as measured, on 2.0.39, until the next
  run on an idle machine.
- One break, fixed before the bump: binary-read's JS lane (two entries above, 0.2.0.1 published).
- On 2.0.40: `make check` 116/116 and `make check-full` 127/127, so the same bits for GPT-2, MNIST and tensor-fork
  and tensor-gpu on the JS lane. The release notes fix none of CLAUDE.md's pitfalls.
- What it changes for these packages, from MetalBend's corpus on 2.0.40 (a diagnosis run with other work on the
  machine, so instruction counts only): fewer instructions on most workloads, rmsnorm 29% and the BF16 read 40%
  fewer; Base's `Array.get_unchecked` (bendlang/bend#1880) for tensor-fork's next version. One regression: GPT-2's
  tokenizer (bpe-tokenizer 0.1.3.0, the same output) runs 194.2 G instructions on 2.0.40 against 177.7 G on 2.0.39
  (+9.3%), and about 28% more cycles. Two upstream changes, each confirmed by building 2.0.40 with it undone:
  bendlang/bend#1978 made every take of a shared node a call on the host (the instructions), and #2036 raised the L1
  misses from 0.23 G to 1.24 G (most of the cycles). `docs/upstream/bpe_encode.sh` reproduces both counts; I am
  reporting them upstream. The tokenizer is a small part of a GPT-2 run, so I took the bump.

## tensor-fork: the products' cells read with Array.get_unchecked (2026-11-06, on devel, not published)

- bendlang/bend#1781 asked for a read without the mask Base puts on every array index; #1880 added
  `Array.get_unchecked` (`@unsafe`: the caller promises the index is below the capacity), released in Bend 2.0.40.
  tensor-array keeps its checked reads (it has laws, so no `@unsafe`); tensor-fork now has its own copies of
  tensor-array's cells, `u8_dot`, `u8_cell`, `u8_cols` and `u8_rows` (`t8_dot`, `t8_cell`, `t8_cols`, `t8_rows` with
  the same additions in the same order), whose inner loop reads with `get_unchecked`. The leaves (`rblock`, `cbrows`)
  run them, and a product that does not split (depth 0) now runs them too, in one block (`u8_seq`, packed by `pk_par` at
  depth 0), instead of `TA.gemm_t8_ac`. One-row products still run tensor-array's scalar loop.
- Why every unchecked index is below the capacity: line i of a packed operand is cells `i * tk .. i * tk + tk - 1`, and
  only the operand's lines are read. As in tensor-array, the loop's last step reads the cell just past each line, which
  for the last line is `lines * tk`; tensor-array's `pk_pack` gives 2^d >= `lines * tk` cells, so that index is the
  capacity itself whenever `lines * tk` is a power of two. `pk_par` now gives `lines * tk + 1` (one block twice the size
  in that case, a packed copy dropped after the product).
- Two shapes that ran more instructions, not less (the three products of 226.5 M multiply-adds below, depth 0):
  - a loop that stops one read early (the shape the MetalBend #1781 probe gave `dotr`), so that no read leaves a line
    and no extra cell is needed: 16,633 M with unchecked first reads and 17,094 M with checked ones, against 3,777 M. Its
    last step uses the cell it read, and clang then keeps the 16 loads of each step scalar instead of two vector loads
    of a cell each.
  - tensor-array's shape with every read unchecked, the two first reads of each cell included: 9,196 M. In the emitted
    C an unchecked index is `(u32)i << 3`, which clang turns into a 32-bit counter stepping by 8, and it cannot show
    that adding 0..7 to it never wraps, so the loads stay scalar again; the first read's masked index
    (`((u32)i & mask) << 3`) is what gives it that bound. Those two reads stay checked (once per cell).
- Instructions (user mode, one thread pinned to CPU 3, 3 rounds each, every round within 300 of the others), the
  three products of MetalBend's gemm-fork workload (nt 256 x 576 x 1536, tn 1536 x 256 x 576, nn 256 x 1536 x 576, each
  accumulated twice into C) on tensor-array 0.1.19.0, the same three hashes before and after, Bend 2.0.40:

  | depth | tensor-fork 0.1.6.0 | with the unchecked cells | |
  |---|---:|---:|---:|
  | 0 (par 0) | 3,776.57 M | 3,448.59 M | -8.7% |
  | 3 (par 3, 8 blocks) | 3,554.61 M | 3,449.47 M | -3.0% |

  Depth 0 gains more because it now also skips `TA.gemm_t8_ac`'s own path. The machine was busy (load 3-5), so no
  time is claimed here. The MetalBend probe measured a larger cut on tensor-array 0.1.16.0's gemm-tile8 with an
  earlier main (13,769 M to 10,520 M); I have not looked at why the checked loop costs less on 2.0.40.
- Checks: `tests/bits.bend` prints `0 0 14832` and every other count 0 on 1 and 16 threads and on the JS lane (its
  (64, 64, 64) product has `lines * tk` = 512, a power of two); `tests/precise.bend` `0 21`; `tests/ce.bend` eleven 0s
  and 77. `make check` 116/116 (with `BEND_PIN=2.0.40`: the package now needs 2.0.40, the first release with
  `get_unchecked`). `bend tensor-fork/main.bend` names 42 defs outside the proofs instead of 35: the five copies and
  `u8_seq`'s path (`u8_dot`, `u8_cell`, `u8_cols`, `u8_rows`, `u8_seq`) and the two leaves that now call them (`rblock`,
  `cbrows`); `make check` pins the new list.
- tensor-gpu is unchanged: its tile kernel reads A and B directly, and its edge tiles (rows past n, columns past m) and
  its last turn (the steps past k, read one turn ahead) read outside the matrices by design, their products dropped by
  `pk` and `wr`. The matrices are the caller's arrays, with no spare cell, and on the device a read past a block can
  fault. An unchecked version needs the generator to split interior tiles from edge ones and keep the turn past k
  checked; not done.
- Proposed version: `bend-ml-tensor-fork` 0.1.7.0 (faster products, the same API and bits, Bend 2.0.40 required). Not
  published.
- **Published** as `bend-ml-tensor-fork@0.1.7.0`, hash `0x2e68de891a5072b4394ecc43af36e8dd` (3 files: Bend 2.0.40's
  `--publish` also sends the README beside the entry), with Bend 2.0.40, which it needs. The package table and
  `reference/test_published.py` (through the table) use it: a split product, `par1` and `softmax_ce` from BendHub give
  the one-block bits; `make check` 116/116.

## Release v1.10.0: tensor-array 0.1.20.0, tensor-gpu 0.1.5.2 and tensor-fork 0.1.7.1 (2026-11-06)

- Published with Bend 2.0.40, in this order: `bend-ml-tensor-array@0.1.20.0` `0x5c5507d77be847e1e454ec33ab54e087` (the
  law `matvec_l_len`, entry of 2026-11-01; only lines added, every def keeps its code and bits; `--verdict` ALL PROOFS
  CHECK), `bend-ml-tensor-gpu@0.1.5.2` `0x14e5af4fd3ad6b86b8b16959a9f5960b` (0.1.5.1's code on 0.1.20.0, regenerated by
  `scripts/gen_tensor_gpu.py`: the generated file changes only in its two version lines) and
  `bend-ml-tensor-fork@0.1.7.1` `0xe36d1d7a7dd49aafdadea9face2bf48c` (0.1.7.0's code on 0.1.20.0). The three take the
  same `Mat` again. Bend 2.0.40's `--publish` sends each package's README with it (3 files each).
- Versions by `docs/VERSIONING.md`: a new law is new API, so tensor-array's third number and the release's minor;
  tensor-gpu and tensor-fork change only their import, so a fourth-number bump.
- The demos, the tests and the README move to 0.1.20.0; the badge says 34 laws (`list_laws.py --check-readme` ok).

## tensor-gpu: interior tiles read unchecked (2026-11-06/07, measured, not merged)

- The products' tile loop reads 16 values of A and 16 of B a turn with `Array.get`. A tile whose rows and columns are
  all inside C (`i0 + 4 <= n`, `j0 + 4 <= m`) now reads its full turns with `Array.get_unchecked` (bendlang/bend#1880):
  rows below n, columns below m and steps below k are cells of the operands, below their capacity. The last turn (the
  steps past the last full one, which also reads past k) and every edge tile stay checked, as before. The generator
  copies the checked getter chain as `gu_*`, with `turn_u`, `mmu`, `loop_in` and `loop_of` choosing between them; the
  additions are the same and in the same order.
- Bits: `tests/bits.bend` (2,958 products, n and m 1..9 with k 0, 1, 3, 8, 9, 17, the big shapes, the six public
  products) gives `0 0 2958` and zeros on the GPU, on 1 and 16 CPU threads and on the JS lane; `tests/precise.bend` 0 of
  21 on the GPU and the CPU threads; `make check` 116/116. The defs outside the proofs go from 62 to 98.
- It doesn't pay on the CPU: a 512 x 576 x 1536 `matmul_nt` with `+RTS --gpu off --threads 1 -RTS` on CPU 3 runs
  3,888-3,900 M instructions against 3,837-3,847 M before (+1.4%), cycles within the noise (923-1,124 M against 941-944
  M), the same output hash. The mask is one `and` a read, and each turn is a chain of 32 nested calls that copy 34
  values back; the extra functions cost more than the masks saved. On the GPU, the same product under nsys on an idle
  machine, 5 alternated rounds (2026-11-07), gave the same output hash (3347185853) and `bend_dev` medians of 9.55 ms
  as published against 9.34 ms unchecked, ranges 9.20-10.24 and 8.69-11.54: within noise.
- Dropped: no gain on the GPU, 1.4% more instructions on the CPU, and 36 more defs outside the proofs. The branch is
  deleted; this entry is its record.

## GPT-2 and MNIST on Bend 2.0.40, measured on an idle machine (2026-11-07)

- v1.10.0's demos (commit 33ba7b2, `fast.bend` of each) built with Bend 2.0.39 and 2.0.40 at that one commit, the
  protocol of 2026-11-01 (marginal cost; GPT-2 7 rounds, MNIST 5; one thread pinned to CPU 3; idle machine, mains
  power, `performance`). Same tokens and loss on both versions. Medians, ms (range in brackets):

  | | 2.0.39, 1 thread | 2.0.40, 1 thread | 2.0.39, 16 | 2.0.40, 16 |
  |---|---|---|---|---|
  | GPT-2, per token | 119.4 [118.0-121.5] | 106.8 [103.6-108.9] | 86.0 [84.9-88.3] | 83.0 [80.6-83.4] |
  | MNIST, per batch | 9.47 [9.32-9.60] | 9.32 [9.28-9.77] | 5.65 [5.37-5.77] | 5.37 [5.04-5.49] |

- GPT-2 gains 10.5% on one thread and 3.5% on 16, ranges apart; load and first token 0.67 → 0.56 s; peak memory the
  same (830 / 869 MB). MNIST's -1.6% and -5.0% are inside overlapping ranges: within noise. Counters on one thread,
  whole program, medians of 3: GPT-2 7.1% fewer instructions and 11.9% fewer cycles (IPC 3.36 → 3.54), MNIST 2.1% and
  1.5%. The tokenizer's regression on 2.0.40 (+9.3% instructions, entry of 2026-11-06) does not show in a whole GPT-2
  run, which got faster.
- Against v1.8.0 on 2026-11-01 (Bend 2.0.39, another session): GPT-2 129 → 119 ms on one thread at 2.0.39, most likely
  v1.9.0's dot product unrolled by four (measured then only on one `matvec_l` band, -25%); 85 → 86 on 16, unchanged.
  MNIST within 0.5% (9.49 / 5.69). The README and both demo benchmarks now give these numbers; the charts still show
  v1.8.0 on 2026-11-01.

## Release v1.10.1: the timings on Bend 2.0.40 (2026-11-07)

- A documentation patch: the two entries above (the README, the demos' BENCHMARK, the unchecked tiles dropped). No
  package or code change, nothing published. PR #33, CI green, merged as d6d9bf7, tag `v1.10.1`, GitHub release.

## The README's figures on v1.10.0 with Bend 2.0.40 (2026-11-08)

- `docs/media/numbers.json` takes the 2026-11-07 round (`rerun_2026_11_07`: both builds, ranges, peak memory, the load
  and first token), and `deck/readme.mjs` draws v1.10.0 built with 2.0.40 where v1.8.0 was: the release history (ten
  releases), GPT-2 against the reference systems (PyTorch 5.8x ahead on one thread, 8.8x on 16) and MNIST (5.37 ms a
  batch on 16 threads, 78 MB). The thread curve stays v1.8.0's of 2026-11-01, labelled so: the round measured 1 and 16
  threads only. MNIST's 78 MB against 85 with 2.0.39 is one run each, so it is not claimed. No number was measured for
  this change; the frames were redrawn with `node deck.mjs deck/readme.mjs deck/frames`.
- The package diagram said 30 laws and 5 in tensor-array; it is 34 and 9 since v1.10.0 (`list_laws.py`). The README's
  laws table lacked `matvec_l_len`, and its first paragraph named v1.8.0 as the current release; it now links the newest
  release instead of naming it.

## Release v1.10.2: the README's figures on Bend 2.0.40 (2026-11-08)

- A documentation patch: the entry above (the figures redrawn with v1.10.0's numbers on 2.0.40, the release line, the
  diagram at 34 laws). No package or code change, nothing published. PR #34, CI green, merged as 8af6052, tag
  `v1.10.2`, GitHub release.

## tensor-array: Mat.reshape and the law reshape_len (bend-ml #36, 2026-11-11, not published yet)

- Contributed by adeerkhan (pull request #36, asked in #35), merged into `devel` on 2026-11-11.
- `Mat.reshape` gives the same array under a new shape; the equal size `r1*c1 == r2*c2` is an erased proof, so a
  wrong shape does not type-check and nothing is copied. The law `reshape_len`: the reshaped matrix reads `r1*c1`
  numbers, from `to_list_len` and the proof. The order is tested, not proved: `tests/roundtrip.bend` reads a 2 x 3
  reshaped to 3 x 2 back in row order and prints 0.
- 35 laws (`make laws`). The root README's table, the badge and the package diagram keep 0.1.20.0's 34 until
  tensor-array is published with it.
- Gates here: `make check-full` 122/127; the five left are the two MNIST pairs, whose data is not downloaded on this
  machine, and the autograd fuzz, which refused the worktree's path under `.night/` (a dot starts a segment) and gave
  94/94 from a path without one. CI on the pull request ran the whole gate and passed.

## tensor-array: the U32 facts and the tree lemmas bend-ml #26 waits on (2026-11-11, not published yet)

- Four facts about `U32` and powers of two, at `e < 32`, proved bit by bit (Base stores a `U32` as 32 Bools, lowest
  first, so no arithmetic on numbers is needed): `pow_shr` (half of 2^(e+1) is 2^e), `pow_mask` (an index below 2^e is
  its own masked index), `pow_lt` (below 2^(e+1), "x < 2^e" is "bit e of x is 0", the branch a walk takes) and
  `pow_sub` (taking 2^e from an x with bit e set clears that bit). Helpers `Bits.*`; `Bits.size_p` says
  `Array.size(Array.new(T, e, v))` is 2^e.
- `new_apart`: on `Array.new`'s tree of depth e < 32, two different indices below 2^e part before a leaf, which is
  `get_other_set`'s hypothesis. `apart_set`: a write keeps where two walks part, on any tree (helpers `Shape.*`). With
  `size_set`, these are the two tree facts #26 named.
- 41 laws (`list_laws.py --check-readme` ok); `--check-only` and `--verdict` ALL PROOFS CHECK; `make check` 116/116.
- Not proved: the round trip `Mat.to_list(Mat.of_list(xs)) == xs` itself. It still needs the counters' bits
  (`fill_list`'s `i + 1` and `read_l`'s `idx - 1` stay below 2^d and differ step by step), that `Array.get` hands back
  the same array, and the list induction on both sides. Nothing in Base is in the way; it is a large proof. #26 stays
  open for it, and BendTorch #29's adjoint needs the same counter lemmas over `im2col`'s window addresses.

## Release v1.11.0: tensor-array 0.1.21.0, tensor-gpu 0.1.5.3 and tensor-fork 0.1.7.2 (2026-11-11)

- Published with Bend 2.0.40, in this order: `bend-ml-tensor-array@0.1.21.0` `0x3c0fc6320fc1872747ae0856911080c7`
  (`Mat.reshape` and `reshape_len`, #36 by adeerkhan; the six `U32` and tree laws of the entry above; only lines added,
  every other def keeps its code and bits; `--verdict` ALL PROOFS CHECK), `bend-ml-tensor-gpu@0.1.5.3`
  `0x92aab2cf53fc9965f89af65820e77b28` (0.1.5.2's code on 0.1.21.0, regenerated by `scripts/gen_tensor_gpu.py`: only its
  two version lines change) and `bend-ml-tensor-fork@0.1.7.2` `0xdfb90ca84b7ce7e315474b48852d7ec7` (0.1.7.1's code on
  0.1.21.0). The three take the same `Mat` again.
- Versions by `docs/VERSIONING.md`: a new def and new laws are new API, so tensor-array's third number and the
  release's minor; tensor-gpu and tensor-fork change only their import, so a fourth-number bump.
- The demos, the tests, the README and the package diagram move to 0.1.21.0 and 41 laws (`list_laws.py --check-readme`
  ok). `make check-full` 127/127 (GPU included); `reference/test_published.py` passes on every package.
- PR #37, CI green, merged as 88fcc82, tag `v1.11.0`, GitHub release.

## tensor-array: a read hands back its array (bend-ml #38 and #39 by adeerkhan, 2026-11-23; published in v1.12.0)

- `get_go_returns_array` (#38): the walk a read uses, `Array.get.go`, hands back the array it walked. It carries the
  pair equation through `swap.lo`/`swap.hi` so the parent's `Pair.fst` reduces, and uses `copy_node`'s rewrite, which
  keeps the array in the types only (the pointers I gave on #26).
- `get_returns_array` (#39): `Pair.fst(Array.get(T, a, i)) == a`, the walk above with the mask and index Base's
  `Array.get.at` computes, lifted through `ASet.Copy`; the erased copy is consumed once, so no second copy of `a`.
- 43 laws (`list_laws.py --check-readme` ok); `--check-only` and `--verdict` ALL PROOFS CHECK; CI green on both PRs,
  merged as 2131365 and fa885ae.
- This settles one of the three pieces the round trip `Mat.to_list(Mat.of_list(xs)) == xs` waits on. Left on #26: the
  counters' bits and the list induction on both sides. #40 (`roundtrip_one`) is held, to come as the base case of the
  general round trip. Not released: new laws are new API and go out with tensor-array 0.1.22.0.

## Release v1.12.0: tensor-array 0.1.22.0, tensor-gpu 0.1.5.4 and tensor-fork 0.1.7.3 (2026-11-25)

- Published with Bend 2.0.40, in this order: `bend-ml-tensor-array@0.1.22.0` `0x16d5cc503cc2ac0bbdd98ca927ac8989`
  (the laws `get_go_returns_array` and `get_returns_array` of the entry above; only lines added, every other def keeps
  its code and bits; `--check-only` and `--verdict` ALL PROOFS CHECK), `bend-ml-tensor-gpu@0.1.5.4`
  `0x2506d6dacfa0d20ab0ddb0fcce4d9d25` (0.1.5.3's code on 0.1.22.0, regenerated by `scripts/gen_tensor_gpu.py`: only
  its two version lines change) and `bend-ml-tensor-fork@0.1.7.3` `0xc44756803df60c834d5bba7605cd1c37` (0.1.7.2's code
  on 0.1.22.0). The three take the same `Mat` again.
- Versions by `docs/VERSIONING.md`: new laws are new API, so tensor-array's third number and the release's minor;
  tensor-gpu and tensor-fork change only their import, so a fourth-number bump.
- The demos, the README and the package diagram move to 0.1.22.0 and 43 laws (`list_laws.py --check-readme` ok).
  `make check-full` 127/127; `reference/test_published.py` passes on every package.
- PR #42, CI green, merged as 29a8665 (2026-12-02), tag `v1.12.0`, GitHub release.

## bend-ml-json, a JSON reader (2026-12-19; release v1.13.0)

- **Why.** llama.bend's preparation (its L7) reads `config.json`, `tokenizer.json` and the safetensors header, and a
  reader belongs in bend-ml, which llama.bend consumes: language limits are worked around by our own package. BendHub
  has JSON readers by others; Renan chose ours (2026-12-19).
- **What.** `json/main.bend`: `parse` from a String into a `Json` tree (numbers kept as text, the document's order and
  repeated keys kept, `JErr{msg}` for a malformed document), `show` (canonical, escaped as Python's
  `json.dumps(ensure_ascii=False)`), `get`, `at`, `nat`, `str`, and `f32`. One loop over a stack of open containers,
  each step taking its next character already classified and a fuel count first: Bend 2 has no mutual recursion and a
  `match` looks only at a parameter.
- **f32.** Exact where one IEEE operation is (Clinger's fast path: m < 2^24, |e| <= 10 after trailing zeros cancel);
  elsewhere `ok False`, because Bend's `Nat` stops at 2^48 - 1 at run time (`a Nat past the largest immediate`), so the
  long exact way is not open. The configs' `rms_norm_eps` and `rope_theta` are on the path; `0.041666666666666664`
  (initializer_range) is not.
- **Checks.** Byte for byte with Python's `json` on the six SmolLM2 models' `config.json` and `tokenizer.json` (1.4 MB
  canonical) and on the 135M's safetensors header; nine malformed documents give their error; `f32` against an exact
  rational rounding on 2,038 numbers, `-0` the negative zero. `make check` 121/121 with the new five checks.
- **Published** with Bend 2.0.40: `bend-ml-json@0.1.0.0` `0x389d6a9e5b70b55901d6e2c2a9a0f262` (3 files);
  `reference/test_published.py` reads a document through it on the JS and C lanes. Left: the package diagram still
  draws eight packages.
- PR #43, CI green, merged as 6ffe209 (2026-12-19), tag `v1.13.0`, GitHub release.

## Release v1.13.1: tensor-array 0.1.22.1, tensor-gpu 0.1.5.5 and tensor-fork 0.1.7.4 (2027-01-02)

- Published with Bend 2.0.40, in this order: `bend-ml-tensor-array@0.1.22.1` `0x6ca0045bcca2a22873c613aa84e6eb23`
  (`Mat.of_list` answers `None` when `cap_depth(r*c)` is 32 or more, where `U32` sizes wrap to 0 and every index
  reaches the same cell; `zeros`, `fill` and `from_list` return a plain `Mat` and say the bound in their comments; #44
  and #45 by adeerkhan), `bend-ml-tensor-gpu@0.1.5.5` `0x8c50b08cebc65f0fa509618ce8c5d887` and
  `bend-ml-tensor-fork@0.1.7.4` `0xbc4a2fe62ebf6652172aad86d96efe6c` (their code on 0.1.22.1: only the version lines
  change). The three take the same `Mat` again.
- A fix without new API, so a fourth-number bump each and a patch of the project.
- `make check-full` before the last two were on the hub: 131 of 132, the one left being `test_published.py`, which
  imports them; run again after publishing, it passes on every package.
