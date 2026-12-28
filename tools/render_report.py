#!/usr/bin/env python3
"""Generate a self-contained training report from actual C++ CLI JSON artifacts."""
import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
run = json.loads((ART / "training.json").read_text())
checks = json.loads((ART / "gradient_check.json").read_text())
example = json.loads((ART / "example_inference.json").read_text())
history = run["history"]
runs = [run] + [json.loads((ART / p).read_text()) for p in ("single_head_seed17.json", "two_layer_seed99.json")]
first, last = run["initial_holdout"], history[-1]["holdout"]

# Log-scale loss chart preserves detail during late training.
values = [run["initial_holdout"]["loss"]] + [r["holdout"]["loss"] for r in history]
minlog, maxlog = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))
W,H=920,310
l,r,t,b=75,28,25,45
def x(i): return l+i*(W-l-r)/(len(values)-1)
def y(value): return t+(maxlog-math.log10(max(value,1e-12)))/(maxlog-minlog)*(H-t-b)
grid=[]
for k in range(minlog,maxlog+1):
    Y=y(10**k)
    grid.append(f'<line x1="{l}" y1="{Y:.1f}" x2="{W-r}" y2="{Y:.1f}" stroke="#29374d" /><text x="{l-12}" y="{Y+4:.1f}" text-anchor="end" fill="#a8b8cf" font-size="13">10^{k}</text>')
for i in [0,3,6,9,12]:
    if i < len(values): grid.append(f'<text x="{x(i):.1f}" y="{H-17}" text-anchor="middle" fill="#a8b8cf" font-size="13">{i}</text>')
points=" ".join(f"{x(i):.1f},{y(v):.1f}" for i,v in enumerate(values))
markers="".join(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="5" fill="#61e9c2"><title>Epoch {i}; held-out loss {v:.6g}</title></circle>' for i,v in enumerate(values))
chart=f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Held-out loss drops from {first["loss"]:.4f} to {last["loss"]:.6f} over {len(history)} epochs">{"".join(grid)}<polyline points="{points}" fill="none" stroke="#61e9c2" stroke-width="3"/>{markers}<text x="{W/2}" y="{H-2}" text-anchor="middle" fill="#a8b8cf" font-size="12">Epoch (0 = untrained)</text></svg>'
bars=[]
for label,v in [("Train majority",run["majority_with_laplace_prior"]["accuracy"]),("Recency rule",run["last_value_baseline_accuracy"]),("Untrained transformer",first["accuracy"]),("Trained transformer",last["accuracy"])]:
    bars.append(f'<div class="barrow"><span>{label}</span><div class="track"><div style="width:{v*100:.2f}%"></div></div><strong>{v*100:.2f}%</strong></div>')
rows=[]
for v in runs:
    m,s,h=v["model"],v["settings"],v["history"][-1]["holdout"]
    rows.append(f'<tr><td>{s["model_seed"]} / {s["data_seed"]}</td><td>{m["heads"]}</td><td>{m["layers"]}</td><td>{m["parameters"]:,}</td><td>{s["epochs"]}</td><td>{h["accuracy"]*100:.2f}%</td><td>{h["loss"]:.6f}</td></tr>')
prob=""
for ent in example["top_scores"]:
    prob+=f'<div class="barrow"><span>{html.escape(ent["token"])}</span><div class="track"><div style="width:{ent["probability"]*100:.5f}%"></div></div><strong>{ent["probability"]*100:.3f}%</strong></div>'
out=f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TensorForge | Training laboratory</title>
<style>
:root{{color-scheme:dark;font-family:system-ui,sans-serif;color:#e7efff;background:#0b1321}}
*{{box-sizing:border-box}}body{{margin:0}}main{{width:min(1100px,95%);margin:0 auto;padding:3rem 0}}header{{border-bottom:1px solid #2d3a50;padding-bottom:1.4rem}}h1{{font-size:clamp(2rem,5vw,3.9rem);margin:.2rem 0;letter-spacing:-.06em}}h2{{margin:.2rem 0 1rem}}p{{color:#adbed5;line-height:1.6}}.badge{{color:#61e9c2;letter-spacing:.15em;text-transform:uppercase;font-size:.78rem}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem;margin:1.5rem 0}}.card,section{{background:#121e30;border:1px solid #263750;border-radius:14px;padding:1.25rem}}.metric{{font-size:2rem;color:#61e9c2;font-weight:750}}.tiny{{font-size:.85rem;color:#adbed5}}section{{margin:1rem 0}}.barrow{{display:grid;grid-template-columns:minmax(100px,180px) 1fr 72px;gap:12px;align-items:center;margin:16px 0;font-size:.9rem}}.track{{height:12px;background:#243248;border-radius:999px;overflow:hidden}}.track>div{{height:100%;background:linear-gradient(90deg,#1f83cc,#61e9c2);border-radius:999px}}strong{{color:#e7efff;text-align:right}}svg{{width:100%;height:auto}}.flow{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:1rem 0}}.pill{{background:#243650;border:1px solid #3e577a;padding:.6rem;border-radius:7px;font-size:.9rem}}.selected{{border-color:#61e9c2;color:#61e9c2}}table{{width:100%;border-collapse:collapse;font-size:.9rem}}th,td{{padding:.7rem;text-align:left;border-bottom:1px solid #263750}}th{{color:#adbed5}}.scroll{{overflow:auto}}pre{{white-space:pre-wrap;overflow:auto;background:#0a1423;padding:1rem;border-radius:8px;line-height:1.5}}a{{color:#61e9c2}}.warning{{border-left:4px solid #ffbd69;padding-left:1rem}}footer{{color:#adbed5;font-size:.85rem;margin-top:1.5rem}}
</style></head><body><main>
<header><div class="badge">C++17 · reverse-mode differentiable programming</div><h1>TensorForge</h1><p>Measured results from a decoder-only transformer trained from scratch on synthetic key-value recall. No external weights, framework, or GPU.</p></header>
<div class="cards"><div class="card"><div class="metric">{run["model"]["parameters"]:,}</div><div class="tiny">trainable parameters</div></div><div class="card"><div class="metric">{last["accuracy"]*100:.0f}%</div><div class="tiny">306-example grouped holdout</div></div><div class="card"><div class="metric">{checks["max_absolute_error"]:.2e}</div><div class="tiny">{checks["checks"]} numerical gradient checks, max abs error</div></div><div class="card"><div class="metric">{run["total_seconds"]:.2f}s</div><div class="tiny">actual local run duration, not universal</div></div></div>
<section><h2>Learned retrieval — training curve</h2><p>Untrained loss {first["loss"]:.4f}; after {len(history)} epochs, held-out loss {last["loss"]:.6f}. Lower is better. Loss uses natural logarithms.</p>{chart}</section>
<section><h2>Baselines vs trained model</h2>{''.join(bars)}<p>Entire ordered value triples are assigned to either train or holdout. All three query variants of a given triple stay in the same split.</p></section>
<section><h2>How it works</h2><div class="flow"><span class="pill">Token + position embeddings</span> → <span class="pill">Pre-LayerNorm</span> → <span class="pill selected">Causal multi-head attention</span> → <span class="pill">Residual</span> → <span class="pill">Pre-LN + GELU MLP</span> → <span class="pill">Residual</span> → <span class="pill selected">Final logits</span></div>
<p>Masked softmax prevents attention to future tokens. The last position is supervised to retrieve the requested value. Gradients propagate through every layer, and Adam updates the parameters.</p><pre>BOS  S0 V6  S1 V1  S2 V3  ASK S1  →  {html.escape(example["answer"])}</pre>{prob}<p>Recorded CLI inference from the trained checkpoint. Bars show probabilities before optional temperature or top-k sampling.</p></section>
<section><h2>Additional runs</h2><div class="scroll"><table><thead><tr><th>Model / data seed</th><th>Heads</th><th>Layers</th><th>Parameters</th><th>Epochs</th><th>Accuracy</th><th>Loss</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div><p>Different configurations and grouped splits; illustrative repeatability checks, not controlled causal ablations.</p></section>
<section class="warning"><h2>Important limitations</h2><p>This is a constrained 13-token vocabulary and a synthetic 3-slot task, not a natural-language model. The 100% measured holdout score does not imply 100% factual accuracy, broad reasoning, or DeepSeek-scale capability. No real user data, weights, or copyrighted corpus. The task has a trivial exact lookup solution; the purpose is to verify the training machinery.</p></section>
<footer>Generated from artifacts/training.json, artifacts/gradient_check.json, example_inference.json, and two additional measured runs. Core implementation is C++17; this report uses only Python's standard library.</footer>
</main></body></html>"""
(ART / "training_report.html").write_text(out, encoding="utf-8")
print("Wrote artifacts/training_report.html")
