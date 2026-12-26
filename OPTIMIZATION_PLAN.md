# MiniMind Decode Speed Optimization Plan

## Quick Impact Optimizations (1-5x speedup)

### 1. Incremental KV Cache Expansion (HIGHEST PRIORITY)

**Current Problem**: Concatenating KV cache on every token is O(N) memory copy

```python
# SLOW: O(N) memory copy each token
xk = torch.cat([past_key_value[0], xk], dim=1)
```

**Optimized**: Pre-allocate and expand in-place (O(1))

```python
# FAST: Expand pre-allocated buffer
kv_cache[0, :pos] = old_k  # Shift existing
kv_cache[0, pos:] = new_k  # Append new (O(1))
```

**Impact**: 2-3x speedup for long sequences

---

### 2. Skip Redundant Attention Computation

**Current Problem**: Recomputes attention for ALL previous tokens

```python
# Current: Full attention re-computation
scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
```

**Optimized**: Only attend to cached KV, skip current token

```python
# Optimized: Only need attention to past tokens
output = xq @ past_kv["v"] / math.sqrt(self.head_dim)  # No self-attention
```

**Impact**: 1.5-2x speedup for token-by-token generation

---

### 3. Use `torch.compile()` for JIT

```python
@torch.compile
def generate(self, input_ids, max_new_tokens=256):
    # Auto-compiled generation loop
```

**Impact**: 1.2-1.5x speedup, plus code simplification

---

### 4. Optimize Flash Attention Usage

```python
# Current: Checks conditions for every token
if self.flash and seq_len > 1 and use_full_attention:
    output = F.scaled_dot_product_attention(...)

# Optimized: Always use Flash Attention (simpler, faster)
output = F.scaled_dot_product_attention(
    xq, xk, xv, is_causal=False, dropout_p=0.0
)
```

**Impact**: 1.1-1.3x speedup

---

### 5. Reduce Memory Allocations

**Current**:
```python
attention_mask = torch.cat([...], -1)  # Creates new tensor each token
```

**Optimized**:
```python
# Extend existing mask in-place
attention_mask[:, -1] = 1  # Set new position
```

**Impact**: 1.1-1.2x speedup

---

### 6. Quantization for Inference

```python
# INT8 quantization reduces memory and increases speed
from quantization import quantize_model
model = quantize_model(model, quantization_scheme="int8")
```

**Impact**: 2-3x speedup, 4x memory reduction

---

## Implementation Priority

| Priority | Optimization | Estimated Speedup | Effort |
|----------|-------------|-------------------|--------|
| 1 | Incremental KV Cache | 2-3x | Medium |
| 2 | Skip Redundant Attention | 1.5-2x | Low |
| 3 | torch.compile | 1.2-1.5x | Low |
| 4 | Flash Attention Optimization | 1.1-1.3x | Low |
| 5 | Memory Optimization | 1.1-1.2x | Low |
| 6 | Quantization | 2-3x | Medium |

---

## Code Changes Summary

### File: `model/minimind.py`

#### 1. Modify `MiniMindBlock.forward()`
```python
def forward(self, hidden_states, position_embeddings, past_key_value=None, ...):
    # Pre-allocate KV cache buffer
    self.kv_cache = torch.zeros(
        (self.n_local_kv_heads, config.max_position_embeddings, self.head_dim),
        device=hidden_states.device
    )
    
    # Incremental update instead of concat
    if past_key_value is not None:
        # Expand buffer in-place
        self.kv_cache[:, :, :old_len] = past_key_value[0]
        # Update with new tokens
        self.kv_cache[:, :, old_len:] = new_k
```

#### 2. Modify `MiniMindForCausalLM.generate()`
```python
def generate(self, input_ids, max_new_tokens=256):
    # Pre-allocate KV cache buffers
    kv_buffers = [
        torch.zeros((num_heads, max_pos, head_dim), device=device)
        for _ in range(num_layers)
    ]
    
    # Single forward pass per token
    for step in range(max_new_tokens):
        # Extract logits from last token
        logits = self.lm_head(hidden_states[:, -1, :])
        
        # Sample next token
        next_token = sample_token(logits)
        
        # Incremental KV cache update
        for i in range(num_layers):
            kv_buffers[i] = shift_and_append(kv_buffers[i], new_k_v)
        
        # Forward with new token
        hidden_states, presents = self.model(
            input_ids,
            past_key_values=kv_buffers,
            use_cache=True
        )
```

---

## Expected Results

- **Baseline**: ~10-20 tokens/sec (CPU), ~200-500 tokens/sec (GPU)
- **After Optimizations**: ~30-50 tokens/sec (CPU), ~500-1000 tokens/sec (GPU)
- **Total Speedup**: 2-4x for typical generation tasks

---

## Testing Strategy

```python
# Benchmark original
import time
start = time.time()
output = model.generate(input_ids, max_new_tokens=100)
print(f"Original: {(time.time() - start)*1000:.2f}ms per token")

# Benchmark optimized
start = time.time()
output = optimized_model.generate(input_ids, max_new_tokens=100)
print(f"Optimized: {(time.time() - start)*1000:.2f}ms per token")
```

---

## Next Steps

1. **Implement Incremental KV Cache** (highest impact)
2. **Add `torch.compile()` wrapper** (simplifies code)
3. **Test on GPU** (measure actual speedup)
4. **Profile bottlenecks** (use `torch.profiler`)
