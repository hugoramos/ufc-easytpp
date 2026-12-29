import torch
import torch.nn as nn
import math

from easy_tpp.model.torch_model.torch_baselayer import MultiHeadAttention, EncoderLayer, ScaledSoftplus
from easy_tpp.model.torch_model.torch_basemodel import TorchBaseModel
from easy_tpp.model.torch_model.torch_thp import THP


def alibi_slopes(n_head):
    # sequência geométrica do ALiBi (Press et al., ICLR 2022, Seção 3):
    # m_h = 2^(-8h/H), h = 1..H  →  com H=8: 1/2, 1/4, ..., 1/256
    return torch.tensor([2 ** (-8.0 * h / n_head) for h in range(1, n_head + 1)])


def alibi_attention(q, k, v, bias, mask=None, dropout=None):
    # q, k, v: [B, H, L, d_k]
    # bias: [B, H, L, L]  →  -m_h * (t_i - t_j)
    d_k = q.shape[-1]

    # viés somado ao logit depois do 1/sqrt(d_k) e antes do softmax (Eq. do ALiBi)
    att_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k) + bias

    if mask is not None:
        # finfo.min em vez do -1e4 do baselayer: com tempo bruto, m_h * Δt pode passar de 1e4 e
        # eventos passados distantes ficariam abaixo das posições mascaradas. Na prática a diagonal
        # (viés 0, nunca mascarada) domina o softmax nesse caso, mas finfo.min mantém a ordem correta
        att_scores = att_scores.masked_fill(mask > 0, torch.finfo(att_scores.dtype).min)
    att_weights = torch.softmax(att_scores, dim=-1)
    if dropout is not None:
        att_weights = dropout(att_weights)
    return torch.matmul(att_weights, v), att_weights


class ALiBiMultiHeadAttention(MultiHeadAttention):
    def forward(self, query, key, value, mask, bias=None, output_weight=False):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        query, key, value = [
            lin_layer(x).view(nbatches, -1, self.n_head, self.d_k).transpose(1, 2)
            for lin_layer, x in zip(self.linears, (query, key, value))
        ]

        x, attn_weight = alibi_attention(query, key, value, bias, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous() \
            .view(nbatches, -1, self.n_head * self.d_k)

        if self.output_linear:
            return (self.linears[-1](x), attn_weight) if output_weight else self.linears[-1](x)
        else:
            return (x, attn_weight) if output_weight else x


class ALiBiEncoderLayer(EncoderLayer):
    def forward(self, x, mask, bias=None):
        if self.use_residual:
            x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask, bias=bias))
            if self.feed_forward is not None:
                return self.sublayer[1](x, self.feed_forward)
            else:
                return x
        else:
            x = self.self_attn(x, x, x, mask, bias=bias)
            if self.feed_forward is not None:
                return self.feed_forward(x)
            else:
                return x


class ALiTHP(THP):
    """Torch implementation of Transformer Hawkes Process with Attention with Linear Biases (ALiTHP).

    ALiBi (Press, Smith & Lewis, ICLR 2022, https://arxiv.org/abs/2108.12409) adaptado para tempo contínuo:
    o viés -m_h * (i - j) do artigo vira -m_h * (t_i - t_j) / time_scale.
    """

    def __init__(self, model_config):
        TorchBaseModel.__init__(self, model_config)
        self.d_model = model_config.hidden_size
        self.d_time = model_config.time_emb_size
        self.use_norm = model_config.use_ln

        self.n_layers = model_config.num_layers
        self.n_head = model_config.num_heads
        self.dropout = model_config.dropout_rate

        # diferente do THP: sem TimePositionalEncoding, o tempo entra só pelo viés da atenção
        # slopes fixos (buffer, não Parameter), como no artigo
        self.register_buffer('slopes', alibi_slopes(self.n_head))

        # escala do tempo: idealmente o gap médio entre eventos no treino, para que
        # Δt / time_scale ≈ "distância em número de eventos" e os slopes tenham o mesmo sentido do artigo
        self.time_scale = model_config.model_specs.get('alibi_time_scale', 1.0)

        self.factor_intensity_base = nn.Parameter(torch.empty([1, self.num_event_types], device=self.device))
        self.factor_intensity_decay = nn.Parameter(torch.empty([1, self.num_event_types], device=self.device))
        nn.init.xavier_normal_(self.factor_intensity_base)
        nn.init.xavier_normal_(self.factor_intensity_decay)

        self.layer_intensity_hidden = nn.Linear(self.d_model, self.num_event_types)
        self.softplus = ScaledSoftplus(self.num_event_types)

        # Add MLP layer
        # Equation (5) (THP)
        self.feed_forward = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.ReLU(),
            nn.Linear(self.d_model * 2, self.d_model)
        )

        self.stack_layers = nn.ModuleList([
            ALiBiEncoderLayer(
                self.d_model,
                ALiBiMultiHeadAttention(self.n_head, self.d_model, self.d_model, self.dropout,
                    output_linear=False),
                use_residual=False,
                feed_forward=self.feed_forward,
                dropout=self.dropout
            ) for _ in range(self.n_layers)
        ])

    def _compute_alibi_bias(self, time_seqs):
        # Δt é invariante a translação, então não precisa normalizar os timestamps como no HoTHP
        # [B, L, L] com t_i - t_j; clamp protege queries de pad (j > i já é coberto pela máscara)
        delta = (time_seqs[:, :, None] - time_seqs[:, None, :]).clamp(min=0) / self.time_scale

        # [B, H, L, L]
        return -self.slopes.view(1, -1, 1, 1) * delta[:, None, :, :]

    def forward(self, time_seqs, type_seqs, attention_mask):
        # mesmo viés para todas as camadas: calculado uma vez só
        bias = self._compute_alibi_bias(time_seqs)
        enc_output = self.layer_type_emb(type_seqs)

        for enc_layer in self.stack_layers:
            enc_output = enc_layer(
                enc_output,
                mask=attention_mask,
                bias=bias)

        return enc_output
