"""
Generate a tiny MiniCPM-o-2_6 model for Optimum-Intel testing.
Creates model weights + required Python files for standalone loading.
"""

import json
import torch
from pathlib import Path

# Modeling code that will be saved to modeling_minicpmo.py
MODELING_CODE = '''"""
Minimal MiniCPM-o-2_6 model implementation for testing.
"""

import torch
import torch.nn as nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from .configuration_minicpm import MiniCPMOConfig


class MiniCPMOForCausalLM(PreTrainedModel):
    """Minimal MiniCPM-o-2_6 causal LM for testing."""
    
    config_class = MiniCPMOConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        
        # Vision Processing Module (vpm) - minimal placeholder for Intel test compatibility
        self.vpm = nn.Identity()  # Dummy vision module
        
        # Embeddings
        self.model = type('Model', (), {})()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        
        # Transformer layers
        self.model.layers = nn.ModuleList([
            MiniCPMODecoderLayer(config) for _ in range(config.num_hidden_layers)
        ])
        
        # Final norm
        self.model.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        # LM head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Initialize weights
        self.post_init()
    
    def forward(self, input_ids, attention_mask=None, **kwargs):
        """Forward pass."""
        # Embed tokens
        hidden_states = self.model.embed_tokens(input_ids)
        
        # Pass through layers
        for layer in self.model.layers:
            hidden_states = layer(hidden_states, attention_mask)
        
        # Final norm
        hidden_states = self.model.norm(hidden_states)
        
        # LM head
        logits = self.lm_head(hidden_states)
        
        return CausalLMOutputWithPast(logits=logits)

    def generate(self, input_ids, max_new_tokens=10, **kwargs):
        """Very simple greedy generation for testing.

        This is only used to satisfy integration tests and is not
        intended for high-quality text generation.
        """
        self.eval()
        generated = input_ids
        for _ in range(max_new_tokens):
            with torch.no_grad():
                outputs = self(generated)
                next_token_logits = outputs.logits[:, -1, :]
                next_tokens = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                generated = torch.cat([generated, next_tokens], dim=-1)
        return generated


class MiniCPMODecoderLayer(nn.Module):
    """Single transformer decoder layer."""
    
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        
        # Self-attention
        self.self_attn = MiniCPMOAttention(config)
        
        # MLP
        self.mlp = MiniCPMOMLP(config)
        
        # Layer norms
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    
    def forward(self, hidden_states, attention_mask=None):
        """Forward pass with residual connections."""
        # Self-attention block
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask)
        hidden_states = residual + hidden_states
        
        # MLP block
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states


class MiniCPMOAttention(nn.Module):
    """Multi-head attention mechanism."""
    
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
    
    def forward(self, hidden_states, attention_mask=None):
        """Simplified attention (no RoPE for testing)."""
        bsz, seq_len, _ = hidden_states.shape
        
        # Project to Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        attn_weights = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        
        # Apply attention
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        
        return attn_output


class MiniCPMOMLP(nn.Module):
    """MLP with SwiGLU activation."""
    
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()
    
    def forward(self, x):
        """Forward with SwiGLU."""
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


# Fake RMSNorm (PyTorch doesn't have it built-in)
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
    
    def forward(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states

# Register RMSNorm
nn.RMSNorm = RMSNorm
'''

# Configuration code that will be saved to configuration_minicpm.py
CONFIG_CODE = '''"""
MiniCPM-o-2_6 configuration.
"""

from transformers import PretrainedConfig


class MiniCPMOConfig(PretrainedConfig):
    """Configuration for MiniCPM-o-2_6 model."""
    
    model_type = "minicpmo"
    
    def __init__(
        self,
        vocab_size=4000,
        hidden_size=96,
        intermediate_size=384,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        hidden_activation="silu",
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        sliding_window=4096,
        bos_token_id=151644,
        eos_token_id=151645,
        **kwargs
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_activation = hidden_activation
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.sliding_window = sliding_window
        
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs
        )
'''
def write_python_files(output_dir: Path) -> None:
    """Write configuration_minicpm.py and modeling_minicpmo.py into output_dir."""
    output_dir.mkdir(exist_ok=True, parents=True)
    (output_dir / "configuration_minicpm.py").write_text(CONFIG_CODE)
    (output_dir / "modeling_minicpmo.py").write_text(MODELING_CODE)


def generate_state_dict(config):
    """Generate a random state dict matching MiniCPMOForCausalLM architecture."""
    state = {}
    vocab_size = config["vocab_size"]
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    layers = config["num_hidden_layers"]

    print(f"[*] Generating weights for {layers} layers...")

    # Embeddings
    state["model.embed_tokens.weight"] = torch.randn(vocab_size, hidden) * 0.01
    print(f"  - model.embed_tokens.weight: {state['model.embed_tokens.weight'].shape}")

    # Layers (following MiniCPMODecoderLayer structure)
    for i in range(layers):
        layer_prefix = f"model.layers.{i}"

        # Self-attention (Q, K, V, O projections)
        state[f"{layer_prefix}.self_attn.q_proj.weight"] = torch.randn(hidden, hidden) * 0.01
        state[f"{layer_prefix}.self_attn.k_proj.weight"] = torch.randn(hidden, hidden) * 0.01
        state[f"{layer_prefix}.self_attn.v_proj.weight"] = torch.randn(hidden, hidden) * 0.01
        state[f"{layer_prefix}.self_attn.o_proj.weight"] = torch.randn(hidden, hidden) * 0.01

        # MLP (Gate, Up, Down projections)
        state[f"{layer_prefix}.mlp.gate_proj.weight"] = torch.randn(intermediate, hidden) * 0.01
        state[f"{layer_prefix}.mlp.up_proj.weight"] = torch.randn(intermediate, hidden) * 0.01
        state[f"{layer_prefix}.mlp.down_proj.weight"] = torch.randn(hidden, intermediate) * 0.01

        # Layer norms
        state[f"{layer_prefix}.input_layernorm.weight"] = torch.ones(hidden)
        state[f"{layer_prefix}.post_attention_layernorm.weight"] = torch.ones(hidden)

        print(f"  - Layer {i} weights initialized")

    # Final layer norm
    state["model.norm.weight"] = torch.ones(hidden)
    print(f"  - model.norm.weight: {state['model.norm.weight'].shape}")

    # Output head
    state["lm_head.weight"] = torch.randn(vocab_size, hidden) * 0.01
    print(f"  - lm_head.weight: {state['lm_head.weight'].shape}")

    return state


def main():
    output_dir = Path("./tiny-minicpm")
    output_dir.mkdir(exist_ok=True, parents=True)

    print("=" * 70)
    print("GENERATING TINY MiniCPM-o-2_6 MODEL (~6.3MB)")
    print("=" * 70)

    # Python files for config + modeling (used with trust_remote_code)
    print("\n[*] Creating configuration_minicpm.py and modeling_minicpmo.py...")
    write_python_files(output_dir)
    print("[+] configuration_minicpm.py and modeling_minicpmo.py written")

    # Configuration must match MiniCPMOConfig exactly
    config = {
        "architectures": ["MiniCPM-o-2_6"],
        "auto_map": {
            "AutoConfig": "configuration_minicpm.MiniCPMOConfig",
            "AutoModelForCausalLM": "modeling_minicpmo.MiniCPMOForCausalLM",
        },
        "bos_token_id": 151644,
        "eos_token_id": 151645,
        "hidden_size": 96,
        "intermediate_size": 384,
        "num_attention_heads": 4,
        "num_hidden_layers": 6,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-05,
        "rope_scaling": None,
        "rope_theta": 10000.0,
        "sliding_window": 4096,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
        "transformers_version": "4.40.0",
        "use_cache": True,
        "vocab_size": 4000,
        "model_type": "minicpmo",
        "hidden_activation": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "initializer_range": 0.02,
    }

    # Save config to disk
    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[+] Config saved: {config_path}")

    # Create weights matching MiniCPMOForCausalLM architecture
    state = generate_state_dict(config)

    # Save state dict
    model_path = output_dir / "pytorch_model.bin"
    torch.save(state, model_path)
    print(f"[+] Model weights saved: {model_path}")

    # Report statistics
    total_params = sum(p.numel() for p in state.values() if isinstance(p, torch.Tensor))
    model_size_mb = sum(p.nbytes for p in state.values() if isinstance(p, torch.Tensor)) / (1024 ** 2)

    print(f"\n[+] Model generation complete:")
    print(f"    - Total parameters: {total_params:,}")
    print(f"    - Approx size: {model_size_mb:.2f} MB")
    print(f"    - State dict keys: {len(state)}")
    print(f"    - Output directory: {output_dir}")
    print("\nNext: run validate_tiny_minicpm.py to sanity-check the model.")


if __name__ == "__main__":
    main()
