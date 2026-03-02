```python
# --- MUON CONFIGURATION ---
logger.info("🚀 Initializing Muon Optimizer (Hybrid Muon + AdamW)")

muon_params = []
adam_params = []
muon_param_names = []
adam_param_names = []

# Helper to check if a module name indicates it is a "head" or "embedding"
# These are usually kept on AdamW for stability.
def is_exclude_layer(name):
    exclude_keywords = [
        "embed",        # Time/Patch embeddings
        "proj_out",     # Final output projection
        "final_layer",  # Alternative name for output
        "head",         # Classification heads
        "scale_shift",  # Exclude AdaLN modulation tables
        "norm"          # Exclude normalization weights
    ]
    return any(keyword in name for keyword in exclude_keywords)

# We iterate over the already collected trainable_params
# Note: We flatten the groups if you had custom LRs, forcing the Muon strategy
# (Muon relies on specific LRs, so custom LRs are tricky to mix without manual tuning)
for name, p in self._transformer.named_parameters():
    if not p.requires_grad:
        continue
    
    # Muon Condition: 
    # 1. Dimension >= 2 (Linear weights, Conv2d kernels)
    # 2. Not an embedding or final output layer
    if p.ndim >= 2 and not is_exclude_layer(name):
        muon_params.append(p)
        muon_param_names.append(name)
    else:
        adam_params.append(p)
        adam_param_names.append(name)
# Helper to extract pattern (remove block indices)
import re
def get_pattern(name):
    # Replace numbers with * to get the pattern
    # e.g., "transformer_blocks.0.attn1.to_q.weight" -> "transformer_blocks.*.attn1.to_q.weight"
    return re.sub(r'\.\d+\.', '.*.', name)

# Get distinct patterns
muon_patterns = sorted(set(get_pattern(name) for name in muon_param_names))
adam_patterns = sorted(set(get_pattern(name) for name in adam_param_names))

logger.info(f"Muon Params: {len(muon_params)} tensors (Matrix weights)")
logger.info(f"AdamW Params: {len(adam_params)} tensors (Biases, Norms, Embeds)")

# Log distinct patterns
logger.info("=" * 60)
logger.info(f"MUON Distinct Patterns ({len(muon_patterns)}):")
logger.info("=" * 60)
for pattern in muon_patterns:
    # Count how many params match this pattern
    count = sum(1 for n in muon_param_names if get_pattern(n) == pattern)
    # Get shape from first matching param
    example_name = next(n for n in muon_param_names if get_pattern(n) == pattern)
    p = dict(self._transformer.named_parameters())[example_name]
    logger.info(f"  [MUON] {pattern} | shape={tuple(p.shape)} | count={count}")

logger.info("=" * 60)
logger.info(f"AdamW Distinct Patterns ({len(adam_patterns)}):")
logger.info("=" * 60)
for pattern in adam_patterns:
    count = sum(1 for n in adam_param_names if get_pattern(n) == pattern)
    example_name = next(n for n in adam_param_names if get_pattern(n) == pattern)
    p = dict(self._transformer.named_parameters())[example_name]
    logger.info(f"  [AdamW] {pattern} | shape={tuple(p.shape)} | count={count}")

logger.info("=" * 60)

# Define the groups with specific Muon Hyperparameters
lr_scale = opt_cfg.optimizer_params.lr_scale
weight_decay = opt_cfg.optimizer_params.weight_decay
momentum = opt_cfg.optimizer_params.momentum
betas = opt_cfg.optimizer_params.betas
param_groups = [
    # Group A: Muon (Matrices)
    {
        'params': muon_params,
        'use_muon': True,
        'lr': lr * lr_scale,  # Standard Muon LR (approx 100x Adam)
        'weight_decay': weight_decay, # Mandatory for Muon stability
        'momentum': momentum, # Default momentum for Muon
        'name': 'muon_params',
    },
    # Group B: AdamW (Vectors/Embeds)
    {
        'params': adam_params,
        'use_muon': False,
        'lr': lr,             # Uses config learning rate (e.g., 2e-4)
        'weight_decay': weight_decay, # Mandatory
        'betas': betas, # Default betas for AdamW
        'name': 'default',
    }
]

# MuonWithAuxAdam handles stepping both optimizers internally
optimizer = MuonWithAuxAdam(param_groups)
```