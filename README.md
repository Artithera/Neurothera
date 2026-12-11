# Neurothera

A Rust research engine for adaptive execution of pretrained dense language models. Inspired by [Synthera](https://github.com/multicody10/Synthera), but designed to preserve existing models rather than train a new architecture from scratch.

**Primary objective:** reduce peak RAM, VRAM, memory traffic and energy per correct task while increasing useful throughput and preserving model capabilities. Disk size is secondary. The original GGUF is never modified.

## Initial implementation

- Dependency free Rust CLI with a bounded GGUF v2/v3 little endian tensor directory reader.
- Tensor inventory and exact encoded payload accounting for supported GGML types.
- Real weight, isolated dense SwiGLU feed forward experiment using group selection after gate evaluation. Sparse execution skips selected up projection rows and down projection column ranges, rather than masking the result of a dense multiplication.
- Scalar reference decoders for F32, F16, BF16, Q4_0, Q8_0, IQ4_NL, IQ4_XS, Q4_K, Q5_K and Q6_K. Other recognized storage types can be inspected but not executed.
- External llama-bench adapter for recording an optimized full model baseline. It is not a Neurothera inference backend.

## Build

Install stable Rust.

```sh
cargo build --release --locked
cargo test --locked
```

## Inspect a model

```sh
cargo run --release -- inspect path/to/model.gguf
```

## Experiment with real weights

```sh
cargo run --release -- probe path/to/model.gguf 0 0.50 42
cargo run --release -- probe path/to/model.gguf 0 1.00 42
```

Arguments: GGUF, layer index, retained fraction of 256 neuron groups, optional deterministic synthetic input seed. The 100% control should reproduce the dense output. Start with Qwen3.5 9B Defiant Fable IQ4_XS MTP. This is a candidate, not verified compatibility with that exact checkpoint. The probe requires conventional dense GGUF gate, up and down weight names and compatible shapes; it does not implement attention, DeltaNet, normalization, tokenizer, MTP, or full generation. Some model tensors may use unsupported encodings. No model is downloaded or redistributed.

The gate is fully evaluated, then groups are ranked by squared SiLU gate magnitude. The up projection evaluates only selected rows; the down projection reads only corresponding column groups. The reference and candidate both stream weights from the original file. Logical bytes requested are counted separately from elapsed time; neither is a measure of physical SSD traffic, process memory or energy. OS file cache and random seeks may dominate timing. Synthetic input error is not evidence of language quality.

## Full model baseline

Supply a separately installed compatible llama.cpp benchmark binary. The Rust adapter passes arguments directly without a shell.

```sh
cargo run --release -- baseline path/to/llama-bench.exe path/to/model.gguf -p 512 -n 128 -ngl 99 -r 5 -o json
```

Use identical model, runtime build, context, prompt, decoding settings and GPU power settings for comparisons. Record full system wall energy when available, GPU telemetry separately, and peak process RAM and GPU allocation. Do not claim improvements until measured.

## Roadmap

1. Validate reference decoders against GGML on known blocks and exact model fixtures.
2. Capture real hidden activations from the full model; compare gate selection with activation magnitude and predictive routing. Calibrate on one dataset and validate on disjoint prompts.
3. Develop contiguous group layouts and a budgeted residency cache, with prefetch and dense fallback. Optimize for bytes actually transferred and reused, not merely zero counts.
4. Implement CUDA kernels for Pascal SM 6.1 and AVX2 CPU paths. No requirement for Tensor Cores. Benchmark against a tuned llama.cpp baseline.
5. Integrate Qwen hybrid attention and recurrent state, then MTP, and evaluate reasoning, code, instruction fidelity, perplexity and long context behavior.
6. Search the Pareto frontier of quality, latency, peak RAM/VRAM and joules per successful task.

See [research protocol](docs/RESEARCH.md). This is an early reference implementation, not a working full language model runtime, nor a demonstrated speed or power improvement.

Format references: [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [GGML quantization implementation](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c), [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench).

## Neurothera Studio and comparative routing (0.2)

Run `cargo run --release --locked -- gui` on Windows, or double click the release executable. Enter a GGUF path and select Inspect or Compare routing. The native Win32 interface runs the same Rust CLI in a background child process and shows its output.

```sh
cargo run --release --locked -- compare model.gguf 0 256 0.50 0.05 - - 64
```

Compare five diagnostic rankings and an optional sixth predictive baseline. Arguments are layer, group size, retention, relative error tolerance, evaluation f32 path (or dash), calibration f32 path (or dash), and research workspace MiB. Use [real activation format](docs/ACTIVATIONS.md) for independent captured hidden activations. A temporary packed layer layout reduces fragmented reads, with preparation cost reported separately and matched original GGUF dense control. Online gate and activation timing includes ranking. Peak process working set is reported on Windows and Linux. This is not a GPU residency engine. The original [retention experiment](docs/RETENTION_BASELINE.md) is preserved. No CUDA, GPU telemetry, energy measurement or end to end inference is implemented yet.

### Studio interface

The native Windows GUI uses a dark, resizable two panel workspace with model browsing, live experiment status, a selectable monospace results console, copy and clear actions, and nonblocking experiment execution. Dark title bars and native control scrollbars depend on Windows theme support. The research engine and CLI are unchanged.

## Offline ternary export

```sh
cargo run --release --locked -- ternary model/input.gguf model/output-ternary.gguf ffn
```

Neurothera now writes ordinary GGUF with upstream Q2_0 tensor type 42 (64 weights / 18 bytes). It emits only the three codes for negative scale, zero and positive scale. It uses blockwise least squares scale fitting with two starts and four refinement iterations, not activation calibration or BitNet training. It directly reads IQ4_XS, Q5_K, BF16, F16 and F32 without a full precision checkpoint in memory. Processing batches are bounded and scale fitting is parallel. Original model weights, metadata and tensor dimensions are preserved except selected tensor payloads/types, offsets and the global file type hint. No custom runtime is needed if the installed stock llama.cpp supports Q2_0 on the required backend. Actual load, quality, speed and power remain to be measured.

Scopes: `ffn` (recommended first experiment, only FFN matrices), `wide` (FFN and eligible quantized block matrices, excluding names containing ssm, norm or nextn), `all` (aggressive, all eligible 2D matrices including embeddings and recurrent projections). Never overwrites an existing file. On reported failure removes incomplete destination; abrupt termination may leave a partial file. Single file qwen35 only. No activation calibration yet. See [upstream block layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) and [type IDs](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h).

## Calibrated progressive ternary optimization (0.3)

The first full FFN weight-only conversion loaded in LM Studio but produced repetitive incoherent output at 29.04 tokens/sec. Do not deploy it. The new optimizer uses stock llama-imatrix to collect real activation energies from the original model. Rust fits ternary codes/scales with a clamped diagonal activation-energy weighted objective, ranks candidate layers by sampled weighted reconstruction error, and exports stages of 1, 4, 8, 16 and all eligible FFN layers. Each stage starts from the original. CPU and configured GPU perplexity must pass a relative threshold before a candidate is retained. Failed candidates are removed and progression stops; prior passing models survive. Only the last provisional passing candidate is renamed best.gguf. Sample output logs need human review.

```sh
cargo run --release --locked -- optimize model/original.gguf path/to/llama-bin data/calibration.txt data/validation.txt results-ternary 1.10 99 4
```

Use an existing llama.cpp binary directory containing llama-imatrix, llama-perplexity and llama-completion (or a compatible llama-cli), with Q2_0 support. Windows binaries need their accompanying DLLs. Use different representative plain text calibration and validation corpora (4 KiB to 64 MiB each, enough tokens for 16 and 4 chunks of 512). Output directory must not exist. Use GPU layers 0 for CPU only; CPU evaluation always runs. Default gate permits at most a 10% relative perplexity increase on either backend; this is not a claim of 90% capability retention. The same validation set is used for stage selection, so reserve a third independent final test corpus. For higher confidence increase chunks. The optimizer saves command logs, sample outputs and report.txt. It runs tools sequentially to avoid overlapping model memory. No model download or server modification. Original is immutable.

Studio: click Optimizer, enter paths and settings, then Optimize model. Switch back to Research to retain previous experiments. CLI diagnostic for the failed export:

```sh
cargo run --release --locked -- validate model/original.gguf model/failed.gguf path/to/llama-bin data/validation.txt results-diagnostic 1.10 99 4
```

This compares CPU and GPU perplexity, and saves matched deterministic raw completion samples for both models on both backends. These samples are not chat template evaluation. A direct calibrated conversion using a previously generated legacy DAT matrix is also available:

```sh
cargo run --release --locked -- calibrated model/original.gguf model/candidate.gguf results-ternary/importance.dat 0,1,2
```

The importance matrix captures diagonal activation energy, not complete cross-channel covariance. This is not full CAT-Q, GPTQ, teacher reasoning distillation or layer reconstruction. Ternary codes still use standard Q2_0; sensitive layers remain at original precision. No guarantee of language quality, speed, energy or successful compression. See [llama-imatrix documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix) and [llama-perplexity](https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity).

### Optional correlated reconstruction

`calibrated-cov INPUT.gguf OUTPUT.gguf ACTIVATION_DIR 0` uses an externally captured file named after each selected tensor, e.g. `blk.0.ffn_gate.weight.f32`. Each file contains 8–512 little endian F32 input vectors of the tensor's exact column width. Capture the inputs to the corresponding matrix multiplication, not its outputs; down projection inputs are the combined SwiGLU activations. Use a separate offline backend callback and independent validation text. Automatic raw activation capture is not implemented. Stock llama-imatrix supplies only diagonal energy; it cannot provide these files.

Rust constructs damped 64 by 64 uncentered Gram blocks and performs two discrete coordinate descent sweeps with scale refitting, accepting only an objective improvement over the diagonal initialization. The correction is folded into Q2_0 codes and scales with no extra model tensors. This accounts for within-block correlations but not cross-block correlations or multilayer compensation. It is computationally expensive on a CPU; begin with one layer. Use validate afterwards. See docs/ACTIVATIONS.md for capture provenance. This is experimental, not an implementation of the complete GPTQ or CAT-Q algorithm.
