import torch
from torch import nn
import torch.nn.functional as F
from typing import Optional

from .rmsnorm import RMSNorm
from .rope import rotate_half

_is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)

class Attention(nn.Module):
    """
    A versatile and highly configurable attention module.

    Supports self-attention, cross-attention, QK Normalization, and RoPE,
    while prioritizing fused attention backends like FlashAttention.
    """
    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias: bool = False,
        cross_attention_dim: Optional[int] = None,
        out_bias: bool = True,
        qk_norm: bool = True,
        use_rmsnorm: bool = True,
    ):
        super().__init__()
        self.inner_dim = dim_head * heads
        self.num_heads = heads
        self.head_dim = dim_head
        self.scale = dim_head ** -0.5

        norm_layer = RMSNorm if use_rmsnorm else nn.LayerNorm
        context_dim = cross_attention_dim or query_dim

        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(context_dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(context_dim, self.inner_dim, bias=bias)
        
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        
        self.to_out = nn.Sequential(
            nn.Linear(self.inner_dim, query_dim, bias=out_bias),
            nn.Dropout(dropout)
        )
        
    def project_kv(self, context: torch.Tensor):
        """Project and normalize cross-attention keys and values once for reuse across denoising steps."""
        groups = context.shape[0]
        k = self.to_k(context).view(groups, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(context).view(groups, -1, self.num_heads, self.head_dim).transpose(1, 2)
        return self.k_norm(k), v

    def forward(
        self, 
        hidden_states: torch.Tensor, 
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_embedder: Optional[nn.Module] = None,
        kv_cache: Optional[tuple] = None,
    ) -> torch.Tensor:
        B, N_q, _ = hidden_states.shape
        is_self_attention = encoder_hidden_states is None and kv_cache is None

        q = self.to_q(hidden_states).view(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        if kv_cache is not None:
            k, v = kv_cache
            groups = k.shape[0]
        else:
            context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
            # Cross-attention context may have fewer rows than the queries: row i serves query rows [i*r, (i+1)*r),
            # r = B // rows, so its keys and values are projected once for all of them.
            groups = context.shape[0]
            k = self.to_k(context).view(groups, -1, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.to_v(context).view(groups, -1, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_norm(k)
        
        if rotary_embedder is not None:
            if _is_compiling():
                # BF16 fusion across RoPE changes main's rounding in iterative DDIM sampling.
                # Keep the exact same Dynamo graph boundary without triggering a GPU-CPU .item() sync.
                try:
                    bf16_autocast = (
                        torch.is_autocast_enabled("cuda")
                        and torch.get_autocast_dtype("cuda") == torch.bfloat16
                    )
                except TypeError:
                    bf16_autocast = (
                        torch.is_autocast_enabled()
                        and torch.get_autocast_gpu_dtype() == torch.bfloat16
                    )
                if (hidden_states.dtype == torch.bfloat16 or bf16_autocast) and hasattr(torch, "_dynamo"):
                    torch._dynamo.graph_break()
            cos, sin = rotary_embedder(hidden_states, position_ids=None, seq_len=N_q)
            q = (q * cos) + (rotate_half(q) * sin)
            
            if is_self_attention:
                k = (k * cos) + (rotate_half(k) * sin)

        if groups != B:  # the query rows sharing a context row attend as one sequence (queries are independent)
            q = q.transpose(1, 2).reshape(groups, -1, self.num_heads, self.head_dim).transpose(1, 2)

        if hasattr(F, 'scaled_dot_product_attention'):
            x = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,
                dropout_p=self.to_out[-1].p if self.training else 0.0,
            )
        else:
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if attention_mask is not None:
                if attention_mask.dtype == torch.bool:
                    attn_scores = attn_scores.masked_fill(~attention_mask, torch.finfo(attn_scores.dtype).min)
                else:
                    attn_scores = attn_scores + attention_mask
            
            attn_probs = attn_scores.softmax(dim=-1)
            if attention_mask is not None and attention_mask.dtype == torch.bool:
                attn_probs = attn_probs.masked_fill(~attention_mask, 0)
            attn_probs = F.dropout(attn_probs, p=self.to_out[-1].p, training=self.training)
            x = torch.matmul(attn_probs, v)

        x = x.transpose(1, 2).reshape(B, N_q, -1)
        return self.to_out(x)
