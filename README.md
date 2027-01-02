<p align="center">
  <img src="docs/media/banner.svg" alt="bend-ml: machine learning in Bend 2. Shape errors are type errors; laws checked by the kernel." width="100%">
</p>

<p align="center">
  <a href="https://github.com/nuxyel/bend-ml/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/nuxyel/bend-ml/ci.yml?branch=main&style=flat-square&label=ci&labelColor=4d4a44&color=7e9a5e" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-8b83b5?style=flat-square&labelColor=4d4a44" alt="MIT license"></a>
  <a href="https://bend-lang.com"><img src="https://img.shields.io/badge/Bend-2.0.40-8b83b5?style=flat-square&labelColor=4d4a44" alt="Bend 2.0.40"></a>
  <img src="https://img.shields.io/badge/laws%20proved-43-7e9a5e?style=flat-square&labelColor=4d4a44" alt="43 laws proved">
</p>

**bend-ml** is machine learning for [Bend 2](https://bend-lang.com). The shape of every tensor lives in its type, so a
product of mismatched matrices does not compile, and the structural guarantees (a tokenizer that never loses a byte, a
reverse mode that agrees with the forward mode, a parallel product that covers every row) are laws that Bend's kernel
checks. Nine packages are on BendHub, and two demos run on them: an MNIST classifier that trains, and GPT-2 small, which
generates the same tokens as PyTorch. The newest release and its notes are [on GitHub](https://github.com/nuxyel/bend-ml/releases/latest).

## 01 · A shape error is a type error

<p align="center"><img src="docs/media/shots/shape-error.png" alt="bend rejects a (2x3) by (4x5) product: expected Mat&lt;3n, 5n&gt;, observed Mat&lt;4n, 5n&gt;" width="80%"></p>

```python
# (2x3) · (4x5): does not compile
def bad() -> TA.MMul<2n, 3n, 5n>:
  TA.Mat.matmul(2n, 3n, 5n, 0n, TA.Mat.zeros(2n, 3n), TA.Mat.zeros(4n, 5n))
```

The sizes do not have to be constants. A batch size read from a file is checked once where the data enters, and every
layer after it is checked for any batch size ([`examples/runtime_batch.bend`](examples/runtime_batch.bend)). A `reshape`
only compiles with a proof that the number of elements does not change, even when the sizes are only known at run time
([`examples/symbolic_reshape.bend`](examples/symbolic_reshape.bend)).

## 02 · Laws, not trust

| Package | Version | What it is | Proved laws |
|---|---|---|---|
| [`bend-ml-nat-lemmas`](nat-lemmas) | 0.1.2.0 | `Nat` and `List` lemmas that Base does not have | `add_comm`, `add_assoc`, `mul_comm`, `mul_assoc`, `mul_dist`, `append_assoc`, `length_append`, `product_append`, `add4`, `mul_dist_l`... (17) |
| [`bend-ml-bpe-tokenizer`](bpe) | 0.1.3.0 | Byte-level BPE tokenizer (GPT-2 style) | **roundtrip** `decode(encode(s)) = s`, `vocab_bound`, `dec_append`, `train_wf`, `roundtrip_trained` |
| [`bend-ml-tensor`](tensor) | 0.1.2.0 | `Vec<n>` and `Mat<r,c>` with the shape in the type, over lists. **Frozen** (2026-10-19): no new versions; superseded by tensor-array | `reshape_swap`, `reshape_flat` |
| [`bend-ml-tensor-array`](tensor-array) | 0.1.22.1 | the same guarantees over a flat `Array<F32>`; `Bands<r,c>` for a parallel matrix · vector | `cap_ok`, `to_list_len`, `half_cover`, `leaf_len`, `band_len`, `matvec_l_len`, `size_set`, `get_after_set`, `get_other_set`, `reshape_len`, `pow_shr`, `pow_mask`, `pow_lt`, `pow_sub`, `new_apart`, `apart_set`, `get_go_returns_array`, `get_returns_array`; typed `matmul`, `matmul_nt`, `matmul_tn` (and their accumulating forms), `Bands.matvec` |
| [`bend-ml-autograd`](autograd) | 0.1.1.0 | Automatic differentiation and layers with typed backward. **Frozen** (2026-10-19): no new versions; training moves to [BendTorch](https://github.com/nuxyel/bendtorch) | **`reverse_eq_forward`** |
| [`bend-ml-binary-read`](binary-read) | 0.2.0.1 | F32 and BF16 weights read from a file straight into an `Array<F32>`, at offsets past 4 GiB; foreign code (C and JavaScript), kept out of the packages with laws | none: an effect, tested on both lanes |
| [`bend-ml-tensor-fork`](tensor-fork) | 0.1.7.4 | tensor-array's six products with the parallel blocks sharing A, B and C (`Array.fork`, `@unsafe` in Base) instead of copying them: an MNIST epoch 12.0 → 6.2 s on one thread, 4.4 → 3.0 s on 16; `par1`..`par4`, any kernel over blocks of shared arrays; `softmax_ce` with the rows in blocks, 2.9x the one-thread tensor-array on 16 threads for wide rows, slower on small matrices; since 0.1.7.0 (Bend 2.0.40) its products' cells read with `Array.get_unchecked`, 8.7% fewer instructions | none: the same bits as tensor-array, tested on 14,835 products and 11 cross-entropy cases; kept out of the packages with laws |
| [`bend-ml-tensor-gpu`](tensor-gpu) | 0.1.5.5 | tensor-array's six products as one `!` call each, so they run on the GPU (`Array.fork`, `@unsafe` in Base); at SmolLM2-135M's sizes 1.6-2.8x faster than tensor-fork on 16 threads, 512 x 4096 x 512 4.5x; `run1`..`run4`, bangs over any leaf code written in plain Bend; uniform and Gaussian fills of a counter (`fill_gauss`, `gauss_mat`, and `_at` forms for a slice), made on the device | none: the same bits as tensor-array on the GPU and the CPU, tested on 2,967 products; the fills' words the same on every lane and in a NumPy twin; kept out of the packages with laws |
| [`bend-ml-json`](json) | 0.1.0.0 | a JSON reader (RFC 8259) for the files a model comes with: `config.json`, `tokenizer.json`, a safetensors header; numbers kept as text, `f32` correctly rounded on the exact path | none: byte for byte with Python's `json` on the six SmolLM2 models' files, and `f32` against an exact rational rounding on 2,038 numbers |

```python
import bend-ml-tensor-array@0.1.22.1/main.bend as TA
import bend-ml-bpe-tokenizer@0.1.3.0/main.bend as BPE
```

`bend-ml-tensor-gpu` 0.1.5.5 and `bend-ml-tensor-fork` 0.1.7.4 import tensor-array 0.1.22.1, so their products take
these `Mat` values (Bend treats each version's `Mat` as its own type).

<p align="center"><img src="docs/media/shots/law-roundtrip.png" alt="The roundtrip law as Bend states it, and ALL PROOFS CHECK" width="80%"></p>

<p align="center"><img src="docs/media/diagram.svg" alt="The nine packages: nat-lemmas is imported by bpe-tokenizer, tensor and autograd; tensor-array is imported by tensor-fork and tensor-gpu, which rely on @unsafe Array.fork and give its bits; binary-read is foreign code; json is tested against Python's json and imports nothing; the GPT-2 demo uses bpe-tokenizer, tensor, tensor-array and binary-read; the MNIST demo uses tensor and tensor-array" width="90%"></p>

Every package with laws passes `bend X/main.bend --verdict`, the re-check by Bend's Lean-proved kernel, with no `@unsafe`
and no `?TODO`. `bend-ml-binary-read` is the exception by design: its reads are written in C and JavaScript, six
definitions, and no package with laws imports it (`make check` checks both).

Numbers are a different matter: `F32` is not a real number, so the numerics are tested against PyTorch, NumPy and
`tiktoken` instead of proved. [`docs/AUDIT.md`](docs/AUDIT.md) lists the trust base.

## 03 · It runs, and it computes the same thing

<p align="center"><img src="docs/media/shots/gpt2.png" alt="GPT-2 small in Bend generates 'The capital of France is the capital of the French Republic, and'" width="80%"></p>

| Demo | What it does | Checked against |
|---|---|---|
| [GPT-2 small](demos/gpt2), 124 M | greedy generation with a key/value cache, the weights in parallel row bands, loaded and the first token out in 0.6 s | PyTorch on 11 prompts: the same tokens, logits within 3.2e-4; the tokenizer matches `tiktoken` on 79 texts |
| [MNIST](demos/mnist), 784-128-10 MLP | SGD training with every shape typed | PyTorch with the same initial weights and batches: the same loss and hits |

Built on bend-ml: [llama.bend](https://github.com/nuxyel/llama.bend) runs SmolLM2-135M, 360M and 1.7B in Bend with the
same tokens as `transformers`; its typed layers are on BendHub as `bend-ml-llama`. Since its v1.1.0 the 1.7B starts in
9 s instead of 72, with bend-ml's `binary-read` and `bpe-tokenizer` 0.1.3.0.

<p align="center"><img src="docs/media/deck/frames/02-same-work.webp" alt="Same tokens and the same loss across bend-ml, PyTorch, NumPy, llama.cpp, llm.c, dfdx and candle" width="90%"></p>

## 04 · How it compares

Every release up to v1.2.2 was measured on 2026-10-11 next to six reference systems, in one session with one protocol
(medians of alternated rounds on an Intel Core Ultra 7 155H, 32 GB, AC power, performance profile). v1.3.2 was measured
on 2026-10-16 the same way, and v1.8.0 on 2026-11-01 with Bend 2.0.39 on an idle machine (load1 0.7 at the start),
next to v1.3.2, PyTorch and NumPy again. v1.3.2 came out within 1% of its numbers of 2026-10-16 (GPT-2 138 and 106 ms
a token, MNIST 20.0 and 7.8 ms a batch), and PyTorch and NumPy within 2% on one thread; on 16 threads they came out
slower than on 2026-10-11 (PyTorch 11.0 ms against 9.4, NumPy 14.8 against 11.2, both with a wide spread), so the
charts keep every reference system's numbers of 2026-10-11.

From v1.3.2 to v1.8.0, a GPT-2 token went from 138 to 129 ms on one thread and from 106 to 85 on 16, most of it from
Bend 2.0.39 (2026-10-24: 128 and 86 ms for the same commit, against 138 and 106 with 2.0.38); an MNIST batch from 20.0
to 9.5 ms on one thread and from 7.8 to 5.7 on 16, at 85 MB instead of 107. GPT-2 starts in 0.8 s instead of 1.0. What
did not move: PyTorch is still 7x ahead on one thread and 9x on 16 for GPT-2; for MNIST NumPy and PyTorch are 20x
ahead on one thread and 6-14x on 16; and the thread curve still flattens after 4 threads (85 ms at 4, 79 at best, on 8
and 22), as v1.3.2's did (108 at 4, 97 on 22).

On 2026-11-07 I measured v1.10.0's two demos (commit 33ba7b2) again on an idle machine, the same way, built with Bend
2.0.39 and with 2.0.40 at that one commit, so the difference is the compiler's. A GPT-2 token went from 119 to 107 ms on
one thread and from 86 to 83 on 16, the load and the first token from 0.67 to 0.56 s, with the same tokens and peak
memory (830 MB on one thread, 869 on 16). An MNIST batch went from 9.5 to 9.3 ms on one thread and from 5.7 to 5.4 on
16, with the same loss; those two moves are within noise (the rounds' ranges overlap), so 2.0.40 gives MNIST nothing I
can claim. With 2.0.39, the one-thread GPT-2 token (119 ms) is faster than v1.8.0's 129 of 2026-11-01, most likely from
v1.9.0's dot product unrolled by four, but that compares two sessions; on 16 threads it did not move (86 against 85),
and MNIST came out within 0.5% of v1.8.0's. The charts below show v1.10.0 built with 2.0.40 next to the reference
systems' numbers of 2026-10-11: for GPT-2, PyTorch is 5.8x ahead on one thread and 8.8x on 16; for MNIST, NumPy and
PyTorch are 19-22x ahead on one thread and 5-13x on 16. MNIST's peak memory on 16 threads was 78 MB with 2.0.40
against 85 with 2.0.39, one run each, so I do not claim that one either. That round measured 1 and 16 threads only,
so the thread curve is still v1.8.0's of 2026-11-01.

<p align="center"><img src="docs/media/deck/frames/04-vs-references.webp" alt="GPT-2 small, ms per token: PyTorch 18.5 and 9.4, NumPy 18.5 and 11.2, llama.cpp 22.2 and 9.8, bend-ml v1.10.0 with Bend 2.0.40 107 and 83, llm.c without a key/value cache 529 and 142, on 1 and 16 threads" width="90%"></p>

<p align="center"><img src="docs/media/deck/frames/05-threads.webp" alt="ms per token by thread count: bend-ml v1.8.0, measured on 2026-11-01, 129 ms on one thread, 85 on 4, 79 at best" width="90%"></p>

<p align="center"><img src="docs/media/deck/frames/06-mnist.webp" alt="MNIST, ms per batch at 16 threads and peak memory: bend-ml v1.10.0 with Bend 2.0.40 5.37 ms, slower than the others, with the smallest footprint (78 MB)" width="90%"></p>

## 05 · Every release

<p align="center"><img src="docs/media/deck/frames/03-history.webp" alt="GPT-2 ms per token by release, from v0.2 to v1.10.0, on 1 and 16 threads" width="90%"></p>

Since v1.2.2, each change keeps the output bits it had (checked word by word, or against PyTorch where the order of
sums changed on purpose):

| Release | What changed | Measured |
|---|---|---|
| v1.2.4 | Bend 2.0.37, with my fix for parallel code with an erased last parameter ([#1377](https://github.com/bendlang/bend/pull/1377)) | GPT-2 per token unchanged; the compiled program half the size |
| v1.2.5 / v1.2.6 | `tensor-array` 0.1.8.0 and 0.1.9.0: products in cells of 8 numbers, parallel without per-block copies | a matrix product ~3x faster on one core |
| v1.3.0 | `tensor-array` 0.1.10.0: accumulating products (`C + A·B` in place) and array capacities computed by doubling; the new `bend-ml-binary-read` | a weight gradient 0.44–0.88 of the time; GPT-2's weights load in 0.8 s instead of 4.7 |
| v1.3.1 | `bpe-tokenizer` 0.1.3.0 and `tensor-array` 0.1.11.0: an accumulator only the proofs read is erased; products split into parallel blocks only when the work pays | tokenizing 2x faster (19 KB: 25.2 → 12.3 s); a weight gradient over 8 tokens 3.3x faster on 16 threads |
| v1.3.2 | the MNIST demo moves from `tensor-array` 0.1.3.0 to 0.1.11.0; the README and its figures measured again | an MNIST epoch 17.9 → 11.9 s on one thread, 7.3 → 4.4 s on 16, the same test hits |
| v1.4.0 | the new `bend-ml-tensor-fork`: tensor-array's products with the parallel blocks sharing their operands (`@unsafe`, outside the proofs); `tensor-array` 0.1.12.0: a product with one row runs sequentially | an MNIST epoch with tensor-fork 12.0 → 6.2 s on one thread, 4.4 → 3.0 s on 16, the same bits; one row against GPT-2's 50,257 x 768 weights at par 4: 9.5 GB → 565 MB |
| v1.5.0 | `bend-ml-tensor-fork` 0.1.1.0: `par1`..`par4` (any kernel over blocks of shared arrays), A and B packed in blocks when big, output arrays sized without `cap_depth` | a training step of one SmolLM2-135M-sized block on 16 threads 6% faster; the products' bits unchanged |
| v1.6.0 | the new `bend-ml-tensor-gpu`: tensor-array's six products as one GPU call each; `tensor-array` 0.1.14.0: `matmul_precise`, long dot products summed in blocks of 1024 | the same bits as tensor-array on the GPU and on the CPU threads |
| v1.6.1 | Bend 2.0.38: a compiled program's runtime options now go between `+RTS` and `-RTS` | GPT-2 per token unchanged (136.2 against 136.6 ms on one thread, 106.1 against 105.0 on 16); the binary 4 KB smaller |
| v1.6.2 | the checks guard the runtime options: one outside `+RTS ... -RTS` fails them, test programs refuse arguments, and a probe checks that 1 and 16 threads use 1 and several cores | the packages and their bits unchanged |
| v1.7.0 | Bend 2.0.39; `binary-read` 0.2.0.0: reads at 64-bit offsets, BF16 files and reads into a cell offset; `nat-lemmas` 0.1.2.0: `add4`, `mul_dist_l`; `tensor-array` 0.1.16.0 with `tensor-fork` and `tensor-gpu` 0.1.4.0 (0.1.14.0's code again, after 0.1.15.0's faster loop proved slower inside a whole program) | GPT-2 128 ms a token on one thread, 86 on 16 (138 and 106 with Bend 2.0.38); the products' bits those of 0.1.14.0 |
| v1.7.1 | `tensor-array` 0.1.17.0: `Mat.softmax_ce` walks its rows over the array, with the same bits | the cross-entropy of 64 rows of 49,152 3.7x faster on 16 threads; MNIST unchanged |
| v1.8.0 | `tensor-gpu` 0.1.5.0: uniform and Gaussian fills of a counter made on the device, with offset forms for slices (asked in #23); `tensor-array` 0.1.18.0: the law `to_list_len` and an empty `Mat.to_list` that gives `Nil` (#22, by @adeerkhan) | the fills' words the same on the GPU, the CPU threads, the JS lane and a NumPy twin; 6.0-7.6 ms a 256 x 3072 Gaussian fill on every lane; the products' bits unchanged |
| v1.9.0 | `tensor-fork` 0.1.6.0: `softmax_ce` with the rows in blocks; `tensor-array` 0.1.19.0: three laws about Base's `Array` (#26), the dot product unrolled by four, `Mat.to_list` without a reverse; `tensor-gpu` 0.1.5.1 on it; the GPT-2 demo loads without a zero tree | the cross-entropy of 1,024 rows of 49,152 2.9x faster on 16 threads than tensor-array's one-thread loop (slower on small matrices); one band of `matvec_l` 25% faster on one thread; the GPT-2 weights load 29% faster; the bits unchanged |
| v1.9.1 | Bend 2.0.40; `binary-read` 0.2.0.1: its JavaScript lane reads through `fs` (2.0.40 removed the runtime binding 0.2.0.0 called); `tensor-fork` 0.1.7.0: the products' cells read with `Array.get_unchecked` | a gemm 8.7% fewer instructions at par 0 and 3.0% at par 3, the same bits; GPT-2's tokenizer runs 9% more instructions on 2.0.40, the same tokens (upstream: bendlang/bend#1978, #2036) |
| v1.10.0 | `tensor-array` 0.1.20.0: the law `matvec_l_len` (`Bands.matvec_l` gives exactly r numbers over the whole tree); `tensor-gpu` 0.1.5.2 and `tensor-fork` 0.1.7.1 on it | the products' code and bits unchanged; 34 laws |
| v1.10.1 | the README and the demos' BENCHMARK on Bend 2.0.40: GPT-2 and MNIST measured against 2.0.39 at v1.10.0's commit (2026-11-07); NOTES records tensor-gpu's unchecked tiles, tried and dropped | no package or code change; GPT-2 per token 119.4 -> 106.8 ms on one thread, 86.0 -> 83.0 on 16; MNIST within noise |
| v1.10.2 | the README's figures on Bend 2.0.40: the release history, GPT-2 against the reference systems and MNIST redrawn with v1.10.0's numbers of 2026-11-07 (the thread curve stays v1.8.0's); the package diagram at 34 laws | no package or code change; for GPT-2, PyTorch 5.8x ahead on one thread and 8.8x on 16 |
| v1.11.0 | `tensor-array` 0.1.21.0: `Mat.reshape` with the law `reshape_len` (by @adeerkhan, #36), and six laws about `U32` and Base's `Array` tree (`pow_shr`, `pow_mask`, `pow_lt`, `pow_sub`, `new_apart`, `apart_set`, #26); `tensor-gpu` 0.1.5.3 and `tensor-fork` 0.1.7.2 on it | the products' code and bits unchanged; 41 laws |
| v1.12.0 | `tensor-array` 0.1.22.0: the laws `get_go_returns_array` and `get_returns_array`, a read hands back the array it read (by @adeerkhan, #38 and #39); `tensor-gpu` 0.1.5.4 and `tensor-fork` 0.1.7.3 on it | the products' code and bits unchanged; 43 laws |
| v1.13.0 | the new `bend-ml-json` 0.1.0.0: a JSON reader for a model's config, tokenizer and safetensors header, and `f32`, a number's F32 correctly rounded on the exact path | byte for byte with Python's `json` on the six SmolLM2 models' files; llama.bend prepares a model with it and no Python |
| v1.13.1 | `tensor-array` 0.1.22.1: `Mat.of_list` answers `None` for a shape of more than 2^31 cells, where `U32` indexes wrap (by @adeerkhan, #44 and #45); `tensor-gpu` 0.1.5.5 and `tensor-fork` 0.1.7.4 on it | the products' code and bits unchanged; 43 laws |

Versions are numbered as in [`docs/VERSIONING.md`](docs/VERSIONING.md); each release has its notes on GitHub.

## 06 · Reproduce

Linux x86_64 (or WSL), clang ≥ 14, Python ≥ 3.12, `curl`, ~3 GB of disk, 8 GB of RAM for the GPT-2 check.

```bash
git clone https://github.com/nuxyel/bend-ml.git && cd bend-ml
make setup          # Bend 2.0.40 (SHA256-checked), Lean 4.34.0, Python venv, data; no sudo
make check          # 116 checks (107 without a CUDA toolkit)
make check-full     # 127: the same plus GPT-2, MNIST, and tensor-fork and tensor-gpu on the JS lane
make media          # regenerate the figures on this page (needs node, ffmpeg, Brave)
```

`make setup-lite` skips the 550 MB GPT-2 download. CI runs `make check-full` on every push. `main` holds the released
versions; work in progress lives on `devel`.
Contributions are welcome: see [`CONTRIBUTING.md`](CONTRIBUTING.md) (pull requests go to `devel`).

## Upstream

What this project found in Bend and reported:

- [#1374](https://github.com/bendlang/bend/issues/1374): an erased last parameter made a parallel let sequential. Fixed by my PR [#1377](https://github.com/bendlang/bend/pull/1377), released in Bend 2.0.37.
- [#1375](https://github.com/bendlang/bend/issues/1375): `IO.fork` does not spread pure work over cores. The guide now says so ([#1415](https://github.com/bendlang/bend/pull/1415)).
- [#1376](https://github.com/bendlang/bend/issues/1376): a read-only borrow of an `Array` for a parallel let, without `@unsafe`. Open.
- [#1573](https://github.com/bendlang/bend/issues/1573): a file read into an array instead of a list with one cell per byte. Open; `bend-ml-binary-read` is the library workaround until then.
- [#1934](https://github.com/bendlang/bend/issues/1934): whether Base should state three laws about `Array.set` (it keeps `Array.size`, a read after a write sees it, a write leaves the other cells alone). Open; `tensor-array/main.bend` proves them meanwhile.

<p align="center"><sub>MIT · the visual identity uses Bend's own colours, from bend-lang.com · the launch video (v1.0): <a href="https://github.com/nuxyel/bend-ml/releases/download/v1.0.0/bend-ml.mp4">bend-ml.mp4</a></sub></p>
