# Mathematics and implementation notes

## Reverse-mode differentiation tape

Every matrix node stores values, matching gradients, and a closure implementing the local vector-Jacobian product. A topologically ordered tape stores operations in forward order. Seed the scalar objective gradient with 1 and traverse in reverse, **adding** gradients because a value can be consumed by several downstream operations. Learned parameters are instantiated as tape leaves; each sample's leaf gradients accumulate into persistent parameters before the batch optimizer step.

For C = AB, dA = dC Bᵀ and dB = Aᵀ dC. For Y = A+B, add dY to both input gradients. Bias broadcast additionally sums gradients across rows. Token and position embedding lookups scatter-add their output gradient into the selected rows; repeated tokens accumulate rather than overwrite.

## Causal attention

For each head with width dₕ = D/H:

Sᵢⱼ = Qᵢ Kⱼᵀ / √dₕ, j ≤ i
Aᵢⱼ = exp(Sᵢⱼ − maxₖ≤ᵢ Sᵢₖ) / Σₖ≤ᵢ exp(Sᵢₖ − maxₖ≤ᵢ Sᵢₖ)
Yᵢ = Σⱼ≤ᵢ Aᵢⱼ Vⱼ

No future score is ever formed. For a downstream gradient Gᵢ = dL/dYᵢ:

- dVⱼ += Aᵢⱼ Gᵢ
- dAᵢⱼ = Gᵢ · Vⱼ
- dSᵢⱼ = Aᵢⱼ [dAᵢⱼ − Σₖ≤ᵢ Aᵢₖ dAᵢₖ]
- dQᵢ += dSᵢⱼ Kⱼ / √dₕ
- dKⱼ += dSᵢⱼ Qᵢ / √dₕ

The output of all heads is joined across feature columns and passed through a learned output projection. Both attention and feed-forward operations are pre-normalized and have a residual path.

## Normalization and activation

For one token's feature row x, μ = mean(x), σ² = mean((x−μ)²), r = 1/√(σ²+ε), x̂ = (x−μ)r. LayerNorm output is γ ⊙ x̂ + β.

Given upstream gradient dY, let g = dY ⊙ γ. Then
dx = r [g − mean(g) − x̂ mean(g ⊙ x̂)].
The scale gradient is the row sum of dY ⊙ x̂; the shift gradient is the row sum of dY.

The feed-forward hidden layer uses the tanh GELU approximation
GELU(x) = 0.5x [1+tanh(√(2/π)(x+0.044715x³))].
Its exact derivative for this approximation is evaluated in the reverse closure.

## Loss and optimizer

Only the final input position is supervised with one synthetic answer token y. For last-position logits z:

L = max(z) + log Σⱼ exp(zⱼ − max(z)) − zᵧ

Subtracting max prevents overflow in exponentiation. The derivative is softmax(z) − onehot(y); other positions receive zero direct cross-entropy gradient.

Gradients average across the batch. Their global ℓ₂ norm is clipped to 1.0 and Adam uses β₁=0.9, β₂=0.999, ε=1e−8, with bias-corrected moments at each optimizer step. Both moments and step number are saved with model values.

## Validation

Finite differences compare each parameter's largest-magnitude gradient and seeded additional coordinates against [L(θ+ε)−L(θ−ε)]/(2ε), ε=1e−5. This is not proof for every input; tests cover a default architecture and small 1- and 2-block configurations, and include separate causal invariance checks. A repeated-example training test verifies the optimizer can lower objective loss.

## Complexity

For sequence length T, model width D, feed-forward width F, vocabulary V and L blocks, a straightforward dense forward pass uses approximately O(L(TD² + T²D + TDF) + TDV) operations; the analytic backward pass has the same asymptotic order, with larger constants. The materialized attention weights require O(LHT²) scalar storage. Parameters require O(L(D² + DF) + VD + TD). Training constructs a per-example tape and accumulates parameter gradients across the batch, trading batching throughput for straightforward memory behavior.

## Limits and next steps

The model learns a fixed-layout synthetic retrieval task over a 13-token vocabulary, not natural language. It has no tokenizer for arbitrary text, no positional interpolation, no causal streaming cache, and no GPU acceleration. A meaningful extension would test unseen layouts, lengths and symbol vocabularies, add an independent development split and early stopping, then compare an exact rule-based lookup and learned architectures on a genuinely challenging task. This would require new evaluations, not extrapolation from the existing score.
