import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
  def __init__(self, embedding_dim, num_heads):
    super().__init__()
    self.n_heads = num_heads
    self.d_k = embedding_dim // num_heads

    # Manual weight for Q, K, V and output
    self.w_qkv = nn.Parameter(torch.randn(3, embedding_dim, embedding_dim) * 0.02)
    self.w_out = nn.Parameter(torch.randn(embedding_dim, embedding_dim) * 0.02)

  def forward(self, x, mask=None):
    batch, seq_len, d_model = x.shape

    # Project Q, K, V and stack
    q = torch.matmul(x, self.w_qkv[0])
    k = torch.matmul(x, self.w_qkv[1])
    v = torch.matmul(x, self.w_qkv[2])
    qkv = torch.stack([q, k, v], dim=0)
    q, k, v = qkv[0], qkv[1], qkv[2]

    # Split into heads and transpose for attention calculation
    q = q.view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)
    k = k.view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)
    v = v.view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)

    # Scaled dot-product
    scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)

    # Softmax function
    attn = F.softmax(scores, dim=-1)
    context = torch.matmul(attn, v)

    # Concatenatation
    context = context.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
    return torch.matmul(context, self.w_out)


class TransformerBlock(nn.Module):
  def __init__(self, embedding_dim, num_heads):
    super().__init__()
    self.mha = MultiHeadAttention(embedding_dim, num_heads)
    self.ln1 = nn.LayerNorm(embedding_dim)
    self.ln2 = nn.LayerNorm(embedding_dim)

    # Feed foward weights
    self.w_ff1 = nn.Parameter(torch.randn(embedding_dim, embedding_dim * 4) * 0.02)
    self.w_ff2 = nn.Parameter(torch.randn(embedding_dim * 4, embedding_dim) * 0.02)

  def forward(self, x, mask):
    # Attention + residual
    x = self.ln1(x + self.mha(x, mask))
    # Feed forward + residual
    ff = torch.matmul(F.relu(torch.matmul(x, self.w_ff1)), self.w_ff2)
    return self.ln2(x + ff)


class Classifier(nn.Module):
  def __init__(self, vocab_size, embedding_dim, num_heads, seq_length, num_classes, pos_encode):
    super().__init__()
    self.embedding = nn.Embedding(vocab_size, embedding_dim)
    self.pos_encode = pos_encode
    self.pos_emb = nn.Parameter(torch.randn(1, seq_length, embedding_dim))
    self.block = TransformerBlock(embedding_dim, num_heads)

    # Head weights
    self.head_w = nn.Parameter(torch.randn(num_classes, embedding_dim) * 0.02)
    self.head_b = nn.Parameter(torch.zeros(num_classes))
    self.head_ln = nn.LayerNorm(embedding_dim)

  def forward(self, x, mask):
    # Token and positional embedding
    if self.pos_encode:
        x = self.embedding(x) + self.pos_emb
    else:
        x = self.embedding(x)

    # Transformer block
    x = self.block(x, mask)

    # Average pooling head (for classification)
    mask_exp = mask.unsqueeze(-1).float()
    pooled = (x * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)

    # Normalization
    pooled = self.head_ln(pooled)

    # Classification logits
    return torch.matmul(pooled, self.head_w.t()) + self.head_b