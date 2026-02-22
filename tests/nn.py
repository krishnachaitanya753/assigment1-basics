from typing import Optional
import torch
import numpy as np
from torch.nn.init import trunc_normal_
import math

class Linear(torch.nn.Module):
    def __init__(self, d_in: int, d_out: int, device=None, dtype=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(d_out, d_in))
        trunc_normal_(self.weight, mean=0.0, std=2.0/np.sqrt(d_in+d_out), a=-3, b=3)  

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(num_embeddings, embedding_dim, device=device, dtype=dtype))
        trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3, b=3)  

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]   

class Silu(torch.nn.Module):
    def __init__(self, device=None, dtype=None):
        super().__init__()

    def forward(self, in_features: torch.Tensor) -> torch.Tensor:
        return in_features * torch.sigmoid(in_features)
    
class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        x = x / rms
        x = x * self.weight 
        return x.to(dtype) 

class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device=None, dtype=None):
        super().__init__()
        if d_ff is None:
            d_ff = int(d_model * 8 / 3)
            d_ff = ((d_ff + 63) // 64) * 64
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.w1(x)
        b = self.w3(x)
        silu = a * torch.sigmoid(a)
        hidden = silu * b
        return self.w2(hidden)

class RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, dtype=None):
        super().__init__()
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.theta = theta  
        
        assert d_k % 2 == 0

        # Build frequencies: theta^(-2k/d)
        k = torch.arange(0, d_k // 2, device=device).float()
        freqs = self.theta ** -(2 * k / d_k)

        # Build pos: [0, 1, ..., max_seq_len-1]
        pos = torch.arange(0, self.max_seq_len, device=device).float()

        # angles shape: (max_seq_len, d_k // 2)
        angles = pos[:, None] * freqs[None, :]
        
        # Register buffers so they move with the module
        self.register_buffer('cos', torch.cos(angles), persistent=False)
        self.register_buffer('sin', torch.sin(angles), persistent=False)  

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x shape: (..., seq_len, d_k)
        # token_positions shape: (..., seq_len)
        
        # cos/sin shape: (..., seq_len, d_k // 2)
        cos = self.cos[token_positions]
        sin = self.sin[token_positions] 

        # Broadcoast cos/sin to match heads if present (e.g. (batch, heads, seq, head_dim))
        # cos/sin from indexing: (batch, seq, d_k//2)
        # x shape: (batch, heads, seq, head_dim)
        # Need to insert heads dimension at position 1
        if x.ndim == 4 and cos.ndim == 3:
            cos = cos.unsqueeze(1)  # (batch, 1, seq, d_k//2)
            sin = sin.unsqueeze(1)

        # Split x into even and odd components
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        # Apply rotation matrix:
        # [cos -sin] [x_even] = [x_even*cos - x_odd*sin]
        # [sin  cos] [x_odd ]   [x_even*sin + x_odd*cos]
        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd = x_even * sin + x_odd * cos

        # Recombine into shape (..., seq_len, d_k)
        x_out = torch.empty_like(x)
        x_out[..., 0::2] = x_rot_even
        x_out[..., 1::2] = x_rot_odd

        return x_out

def softmax(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    tensor = tensor - torch.max(tensor, dim=dim, keepdim=True)[0]
    exp = torch.exp(tensor)
    return exp / torch.sum(exp, dim=dim, keepdim=True)

import torch.nn.functional as F

def scaled_dot_product_attention(query: torch.Tensor, key: torch.Tensor, 
                                 value: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    d_k = query.size(-1)
    # scores: (..., seq_q, seq_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    
    attn_probs = F.softmax(scores, dim=-1)  # Use PyTorch's built-in softmax
    output = torch.matmul(attn_probs, value)
    return output

class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len, use_rope = False, theta: float = 10000.0, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.max_seq_len = max_seq_len
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.o_proj = Linear(d_model, d_model)    
        
        if use_rope:
            self.rope = RotaryPositionalEmbedding(theta, self.head_dim, max_seq_len)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1),
            persistent=False
        )


    def forward(self, x: torch.Tensor, token_positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len = x.shape[:-1]
        
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE to q and k
        if hasattr(self, 'rope'):
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            
            # Expand token_positions to match batch dimension
            if token_positions.ndim == 1:
                token_positions = token_positions.unsqueeze(0).expand(batch_size, -1)
            
            # Apply RoPE (it handles the head dimension internally now)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)
        
        mask = self.causal_mask[:seq_len, :seq_len]
        mask = ~mask  # Invert mask: True where we should attend, False where we should mask out
        mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
        mask = mask.expand(batch_size, self.num_heads, seq_len, seq_len)  # Expand to match batch and head dimensions
        out = scaled_dot_product_attention(q, k, v, mask)
        
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.o_proj(out)

class TransformerBlock(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta):
        super().__init__()
        self.mha = MultiHeadSelfAttention(d_model, num_heads, max_seq_len, use_rope=True, theta=theta)
        self.ffn = SwiGLU(d_model, d_ff)
        self.rms1 = RMSNorm(d_model)
        self.rms2 = RMSNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mha(self.rms1(x))
        x = x + self.ffn(self.rms2(x))
        return x    

class Transformer_LM(torch.nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len, theta):
        super().__init__()
        self.token_embedding = Embedding(vocab_size, d_model)
        self.layers = torch.nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, max_seq_len, theta) for _ in range(num_layers)
        ])
        self.ln_final = RMSNorm(d_model)
        self.output_projection = Linear(d_model, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        logits = self.output_projection(x)
        return logits

def cross_entropy_loss(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    batch_size, vocab_size = logits.shape
    logits = logits - torch.max(logits, dim=-1, keepdim=True)[0]
    log_probs = logits - torch.log(torch.sum(torch.exp(logits), dim=-1, keepdim=True))
    target_log_probs = log_probs[torch.arange(batch_size), target_ids]
    return -target_log_probs.mean()

import torch
import math
from collections.abc import Callable
from typing import Optional


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0 <= betas[0] < 1:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0 <= betas[1] < 1:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                m = state["m"]
                v = state["v"]

                state["step"] += 1
                t = state["step"]

                # Update biased first moment estimate
                m.mul_(beta1).add_(grad, alpha=1 - beta1)

                # Update biased second raw moment estimate
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)

                with torch.no_grad():
                    # Decoupled weight decay
                    if weight_decay != 0:
                        p.add_(p, alpha=-lr * weight_decay)

                    # Parameter update
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)

        return loss

    