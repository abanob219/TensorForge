# TensorForge: live demo & interview guide

## Try the model in a browser

Download [index.html](index.html) and open it directly in a modern browser (or visit the repository's GitHub Pages demo if published). Nothing needs to be installed and no network request is required for inference.

Change one of the three values (`V0`–`V7`), choose the requested slot (`S0`–`S2`), and examine the result. The page runs the full forward pass in JavaScript using **5,677 exported native model weights**. Inspect any attention head and query row to see the actual trained model's causal attention probabilities. This is inference only; training, optimizer state and reverse-mode gradients remain in native C++.

## Run the native training yourself

Prerequisites: Make, C++17 compiler; Python 3 for optional CLI tests and report generation.

```bash
git clone https://github.com/abanob219/TensorForge.git
cd TensorForge
make -j2
make test test-cli
make demo
./build/tensorforge infer --checkpoint build/demo.ckpt --prefix "BOS S0 V6 S1 V1 S2 V3 ASK S1"
./build/tensorforge eval --checkpoint build/demo.ckpt
./build/tensorforge gradcheck
```

The inference above returns `V1`. The trained model predicts one token from a 13-token vocabulary; it does not accept free-form natural language.

## Verified evidence

| Re-executed check | Result |
|---|---:|
| C++ unit assertions | 704 passed |
| Native CLI integration tests | 6 passed |
| Native grouped holdout | 306 / 306 correct |
| Native reread checkpoint evaluation loss | 0.000302470241 |
| Native finite-difference gradient check | 54 coordinates; max abs error 1.50e-9 |
| Browser inference script examined via Node | 1,536 / 1,536 possible synthetic fixed-layout queries correct |
| Native/JS probability parity (24 varied queries × all 13 tokens) | 312 matched in rank; max absolute difference 4.94e-9 |
| All attention rows and output distributions | Max normalization error 5.56e-16 |
| Future attention weights | Exactly zero in exhaustive grid |
| Earlier logits with future tokens changed | Max difference 0 in tested prefix pair |

The exhaustive browser grid includes both training and held-out examples, so it is **not** an independent test set and should not be called a new generalization benchmark. Probabilities were compared with the native CLI's eight-significant-digit JSON output; these are measured parity errors, not an exact bit-level guarantee.

The shipped checkpoint's SHA-256 is embedded in the HTML. JavaScript event handlers were exercised using a minimal Node DOM shim; real-browser visual/layout testing was not available in this environment because the Chromium executable was absent and its download was denied. An optional Playwright test is included for actual desktop and phone-viewport checks.

### Regenerate and validate the HTML with your own checkpoint

Requires Python 3.10+ (exporter) and Node.js (parity test). Always export from a trusted locally trained default-architecture checkpoint.

```bash
make demo
python3 tools/render_browser_demo.py
node tests/test_browser_inference.js
```

Regeneration matters when native random-number implementations differ between compilers. The test deliberately checks that your checkpoint hash matches the HTML's exported payload. The exporter omits optimizer states. If an optional Playwright/Chromium installation is available:

```bash
npm install --no-save --no-package-lock playwright
npx playwright install chromium
node tests/test_browser_demo.js
```

Or use your compatible local Chromium via `CHROMIUM_PATH=/path/to/chromium node tests/test_browser_demo.js`.

## Explain it clearly

- **Problem:** Learn to retrieve a value from a fixed three-slot sequence instead of relying on a hard-coded lookup. The synthetic task is intentionally simple, so the challenge is the training engine, not solving an inherently hard retrieval problem.
- **Architecture:** Token and position embeddings, one pre-normalized decoder block, three attention heads of width eight, GELU feed-forward residual branch, final LayerNorm, 13-way LM head.
- **Attention math:** For each head, compute `softmax(QKᵀ/sqrt(d_head))V`; mask future keys before softmax. Stable max subtraction prevents overflow. Causal masking means position `i` never depends on a later token.
- **Training:** Reverse-mode matrix gradients are propagated back through attention, normalization, residual paths and loss. Gradient clipping and bias-corrected Adam update learned parameters. Finite differences check selected analytic gradients.
- **Evaluation:** Split 512 triples as 410 training and 102 holdout, keeping each triple's three query variants together. The native holdout score was 100%; always predicting the last value scored 40.52%. A symbolic exact lookup trivially also reaches 100%.
- **Tradeoffs:** Scalar C++ is easy to inspect but not optimized for GPUs or large models. Attention is quadratic in sequence length. Better next experiments use unseen layouts, lengths, vocabularies and a validation split. Attention weight is not by itself a reliable explanation of the final prediction.

Present this as an AI-assisted educational project. Before interviewing, reproduce the tests, inspect the relevant C++ functions, and explain your own verified modifications and understanding; do not claim independent authorship, deployment or professional model-training experience that you have not performed.
