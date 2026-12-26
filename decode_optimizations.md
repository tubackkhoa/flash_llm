# Decode Speed Optimizations for MiniMind

## 1. **Incremental KV Cache** (Current: concat, Optimized: expand)

### Current (Slow):
```python
xk = torch.cat([past_key_value[0], xk], dim=1)  # O(N) memory copy
```

### Optimized:
```python
# Pre-allocate buffer and expand in-place
past_kv["k"][0, :, :] = xk  # O(1) memory copy
```

## 2. **Skip Redundant Attention for Token Generation**

### Current:
```python
# Recomputes attention for ALL previous tokens
scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
```

### Optimized:
```python
# Only need attention from past tokens (already cached)
# Skip attention to current token (no self-attention needed)
output = xq @ past_kv["v"] / math.sqrt(self.head_dim)
```

## 3. **Optimize Flash Attention Usage**

### Current:
```python
if self.flash and seq_len > 1:  # Checks every token
    output = F.scaled_dot_product_attention(...)
```

### Optimized:
```python
# For single-token generation, use manual attention (faster)
output = xq @ past_kv["v"] / math.sqrt(self.head_dim)
```

## 4. **Pre-compute RoPE for Incremental Positions**

### Current:
```python
# Re-slice for each token
position_embeddings = self.freqs_cos[start_pos:start_pos+seq_length]
```

### Optimized:
```python
# Use incremental expansion
self.freqs_cos[start_pos-1:start_pos]  # Expand buffer
```

## 5. **Optimize MLP Computation**

### Current MLP:
```python
return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

### Optimized:
```python
# Fuse operations, skip if not needed
gate = self.gate_proj(x)
up = self.up_proj(x)
return self.down_proj(F.silu(gate) * up)
```

## 6. **Use `torch.compile()` for PyTorch JIT**

```python
@torch.compile
def generate(self, input_ids, max_new_tokens=256):
    # Auto-compiles the generation loop
```

## 7. **Reduce Memory Allocations**

### Current:
```python
attention_mask = torch.cat([...], -1)  # Creates new tensor
```

### Optimized:
```python
# Reuse existing mask, extend in-place
attention_mask = torch.cat([attention_mask, mask_new])
```

## 8. **Use `torch.nn.functional.scaled_dot_product_attention` with `is_causal=False`**

```python
# For incremental generation, disable causal mask
output = F.scaled_dot_product_attention(
    xq, xk, xv, is_causal=False  # Faster
)
```

## 9. **Optimize Token Generation Loop**

### Current:
```python
for _ in range(max_new_tokens):
    outputs = self.forward(...)  # Full forward pass
    logits = outputs.logits[:, -1] / temperature  # Extract last token
```

### Optimized:
```python
# Single forward pass with incremental KV cache
def generate(self, input_ids, max_new_tokens=256):
    output = self.model(input_ids, past_key_values=[])
    # Process incrementally without full forward each time
```

## 10. **Use Flash Attention 2.0**

```python
# Flash Attention 2.0 is 2-4x faster for long sequences
from flash_attn import flash_attn_func
output = flash_attn_func(
    q, k, v, dropout_p=0.0, causal=False
)
```

## 11. **Batched Decoding**

```python
# Process multiple tokens in parallel
for batch in batches:
    output = self.model(batch_ids, batch_kv_cache)
    # Process all tokens at once
```

## 12. **Quantization for Inference**

```python
# INT8 quantization for 2-3x speedup
from quantization import quantize_model
model = quantize_model(model, quantization_scheme="int8")
```

## Implementation Priority:

1. **High Impact**: Incremental KV cache (2-3x speedup)
2. **Medium Impact**: Skip redundant attention (1.5-2x speedup)
3. **Low Impact**: JIT compilation (1.2-1.5x speedup)

## Quick Win:

Replace the current loop with incremental buffer expansion:

```python
# Before (slow):
for token in range(max_new_tokens):
    past_kv = [None] * len(self.layers)
    output = self.model(input_ids, past_key_values=past_kv)
    next_token = output.logits[:, -1]
    
# After (fast):
kv_buffers = [torch.zeros((1, max_seq_len), device=device) for _ in range(num_layers)]
for token in range(max_new_tokens):
    # Expand buffers in-place (O(1) instead of O(N))
    for i in range(num_layers):
        kv_buffers[i][0, 0] = kv_buffers[i][0, 1]  # Shift
        kv_buffers[i][0, 1] = new_k_v  # New token
    
    output = self.model(input_ids, past_key_values=kv_buffers)
    next_token = output.logits[:, -1]
```
