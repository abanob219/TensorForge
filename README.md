# TensorForge — Decoder Transformer from First Principles

**A C++17 neural-network training laboratory, not a pretrained chatbot.** TensorForge implements a small decoder-only transformer from scratch, including its reverse-mode differentiation tape, causal multi-head self-attention, trainable token/position embeddings, pre-layer normalization, residual connections, GELU feed-forward layers, stable softmax cross entropy, Adam optimizer, checkpointing, and seeded token sampling.

The project is an AI-assisted educational engineering prototype. Its synthetic task is intentionally bounded: learn to retrieve one value token from a sequence of three key/value pairs. Neither DeepSeek nor another foundation model is trained, copied, bundled, or called. The objective is to make the mathematics and actual training mechanics understandable and testable.

## Interactive browser inference

Open the [offline transformer lab](docs/index.html) (download the HTML if viewing source on GitHub). It runs a JavaScript implementation of the forward pass with the actual exported weights from the default native C++ training run. Change slot values, inspect each attention head, and compare predictions with exact lookup. See the [demo and interview guide](docs/INTERVIEW_GUIDE.md) for native/JavaScript parity results and reproduction instructions.

## Quick start (macOS / Linux)

Prerequisites: a C++17 compiler and Make. On macOS the Xcode Command Line Tools provide Clang; on Linux use GCC or Clang. Python 3 is only needed for the optional CLI integration tests and HTML report renderer.

```bash
make -j2
make test
make test-cli              # optional Python stdlib integration tests
make demo                  # actually trains a 5,677-parameter model from scratch
make report                # opens no server; regenerates artifacts/training_report.html
```

Open `artifacts/training_report.html` in a browser for the self-contained measured-results dashboard. The checkpoint is generated under `build/` (not part of the source repo).

### Use the trained model

```bash
./build/tensorforge infer --checkpoint build/demo.ckpt --prefix "BOS S0 V6 S1 V1 S2 V3 ASK S0"
./build/tensorforge infer --checkpoint build/demo.ckpt --prefix "BOS S0 V6 S1 V1 S2 V3 ASK S1"
./build/tensorforge eval --checkpoint build/demo.ckpt
./build/tensorforge inspect --checkpoint build/demo.ckpt
./build/tensorforge gradcheck
```

The two inference queries ask for slot 0 and slot 1 respectively. Expected answers are `V6` and `V1`. CLI output is structured JSON (training progress is human-readable and a detailed JSON report is saved separately).

For stochastic inference, pass `--temperature 0.8 --top-k 3 --seed 9`. Greedy mode is `--temperature 0`.

## Model architecture

```
BOS S0 V6 S1 V1 S2 V3 ASK S1
           │ token IDs + positions
           ▼
 learned token/position embeddings (T × D)
           │
      ┌────┴──────────────────────────────┐
      │ Pre-LayerNorm → Q,K,V projections │
      │ Causal multi-head attention       │
      │ Output projection                 │
      └────┬──────────────────────────────┘
           + residual
      ┌────┴──────────────────────────────┐
      │ Pre-LayerNorm → linear → GELU     │
      │ → linear                         │
      └────┬──────────────────────────────┘
           + residual
           │ repeat N blocks
           ▼
 final LayerNorm → language-model head → logits
           │
 supervised cross entropy at final query position
           │
 reverse-mode gradients → clipped Adam update
```

Default config: 13-token vocabulary, 9-token context, embedding size 24, 3 attention heads, hidden width 48, 1 block; **5,677 trainable scalar parameters**. The CLI supports up to 4 blocks with bounded dimensions. The loss uses only the answer position. Inference predicts a single next token; this is not full text generation.

See [docs/MATHEMATICS.md](docs/MATHEMATICS.md) for equations, explicit differentiation rules, and computational complexity.

## Data and evaluation design

The vocabulary is `BOS S0 S1 S2 ASK V0 V1 V2 V3 V4 V5 V6 V7`.

Each of the 512 ordered value triples has three query variants. Example:

| Input sequence | Target |
|---|---|
| BOS S0 V6 S1 V1 S2 V3 ASK S0 | V6 |
| BOS S0 V6 S1 V1 S2 V3 ASK S1 | V1 |
| BOS S0 V6 S1 V1 S2 V3 ASK S2 | V3 |

A seeded shuffle splits **whole triples**, not individual query variants. 410 triples (1,230 examples) are training, 102 triples (306 examples) holdout. No triple or alternate query from the same triple crosses the split. The vocabulary and layout appear in both splits intentionally.

Default training: 12 epochs, batch 16, clipped global norm 1.0, Adam learning rate 0.003, model/data seed 42. An independent holdout is measured at each epoch. Hyperparameters are illustrative, not optimized for this benchmark.

### Measured results (actual local execution)

| Metric | Measured |
|---|---:|
| C++ test assertions | 704 passed |
| CLI integration tests | 6 passed |
| Default gradient check | 54 coordinates; max abs error 1.50e-9 |
| Untrained holdout accuracy | 14.05% |
| Train-majority holdout accuracy | 10.78% |
| Recency rule ("last value") accuracy | 40.52% |
| Expected uniform 8-value guess | 12.50% |
| Trained grouped holdout accuracy | 100.00% |
| Held-out cross entropy | 2.817641 → 0.000302470 |
| Default training run duration | ~1.88 seconds, local environment only |

Results are stored in [artifacts/training.json](artifacts/training.json), [artifacts/gradient_check.json](artifacts/gradient_check.json), and [artifacts/example_inference.json](artifacts/example_inference.json). The validation suite checks numerical gradients, two-layer derivatives, causal invariance (future tokens cannot alter earlier outputs), checkpoint fidelity including optimizer moments, input validation, synthetic split isolation, seeded sampling, and actual CLI training and inference.

Two additional measured runs use different seeds and architectures: 1 head (seed 17) and 2 layers (seed 99), 4 epochs each, both reached 100% on their own 306-example holdout. These runs demonstrate repeatability across configurations, not a controlled architecture ablation; the changed seeds confound comparison.

## Reproduce and experiment

```bash
./build/tensorforge train --epochs 12 --batch 16 --lr 0.003 --seed 42 --data-seed 42 --checkpoint build/demo.ckpt --report artifacts/training.json
./build/tensorforge train --epochs 4 --seed 17 --data-seed 17 --heads 1 --checkpoint build/seed17.ckpt --report artifacts/single_head_seed17.json
./build/tensorforge train --epochs 4 --seed 99 --data-seed 99 --layers 2 --checkpoint build/seed99.ckpt --report artifacts/two_layer_seed99.json
./build/tensorforge eval --checkpoint build/seed99.ckpt --data-seed 99
./build/tensorforge gradcheck > artifacts/gradient_check.json
./build/tensorforge infer --checkpoint build/demo.ckpt --prefix "BOS S0 V6 S1 V1 S2 V3 ASK S1" > artifacts/example_inference.json
python3 tools/render_report.py
```

Use the same `--data-seed` for evaluation as used at training time (read the report); changing it can overlap training triples. Checkpoints contain configuration, weights, Adam moments and step count, not dataset provenance. Checkpoint is a strictly validated text format; only load files you trust. Random generator and floating-point results are reproducible within a compatible compiler/standard-library implementation; exact numbers and timing may differ across platforms.

## Repository map

- `include/tensorforge.hpp`, `src/tensorforge.cpp` — matrix operators, differentiation tape, transformer, optimizer, synthetic data, numerical checks, checkpoint I/O.
- `src/main.cpp` — bounded CLI, training and evaluation loop, baselines, JSON reports, inference.
- `tests/test_tensorforge.cpp` — C++ numerical, causal, split, checkpoint and validation tests.
- `tests/test_cli.py` — end-to-end tests of the native executable using only Python standard library.
- `artifacts/` — real measured reports and standalone HTML visualization.
- `tools/render_report.py` — reproducible HTML generator.
- `docs/MATHEMATICS.md` — derivations, numerical safety, limitations.

## What this does **not** demonstrate

- Training a large model like DeepSeek is far beyond this project. Its vocabulary, fixed slot layout, and target are synthetic; an exact symbolic lookup solves the task perfectly without ML.
- 100% on this holdout means the small model learned this structured task. It is not evidence of language understanding, real-world accuracy, or robust generalization to new lengths, formats, or vocabulary.
- No mixed precision, GPU kernels, KV cache, tokenizer for natural language, parallel training, distributed inference, corpus ingestion, or hosted service. Core computation is deliberately scalar C++ for inspectability.
- No pretrained foundation-model weights are included. The offline inference demo contains only the small trained synthetic-task inference weights, and the native project learns from a few hundred structured combinations. This is independent work built for educational exploration with AI assistance.
