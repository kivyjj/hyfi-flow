import torch
import torch.nn as nn
from config import config

class HybridDataEncoder(nn.Module):

    def __init__(self, table_cat_dim, num_scalers, cat_encoders, seq_scalers, cat_cardinalities, table_num_dim, seq_feat_dim, seq_len):
        super().__init__()
        self.cat_encoders = cat_encoders
        self.num_scalers = num_scalers
        self.seq_scalers = seq_scalers
        self.table_num_dim = table_num_dim

        # 静态特征编码
        self.table_num_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, config.latent_dim),
                nn.GELU(),
                nn.LayerNorm(config.latent_dim)
            ) for _ in range(table_num_dim)
        ])

        if table_cat_dim is not None:
            self.static_cat_emb = nn.ModuleList([nn.Embedding(c, config.latent_dim) for c in cat_cardinalities])

        # ----------------------for ablations studies w/o tokenization------------------------
        # total_raw_dim = table_num_dim + len(cat_cardinalities) if table_cat_dim is not None else table_num_dim
        # self.naive_table_proj = nn.Sequential(
        #     nn.Linear(total_raw_dim, config.latent_dim),
        #     nn.GELU(),
        #     nn.LayerNorm(config.latent_dim)
        # )
        # ----------------------for ablations studies-----------------------------------------

        self.presence_emb = nn.Embedding(2, config.latent_dim)

        if seq_feat_dim is not None:
            self.seq_proj = nn.Linear(seq_feat_dim, config.latent_dim)
            self.pos_encoder = PositionalEncoding(config.d_model, max_len=seq_len)

        self.pre_norm_table = nn.LayerNorm(config.latent_dim)
        self.pre_norm_seq = nn.LayerNorm(config.latent_dim)

        self.t2s_attn = nn.MultiheadAttention(config.latent_dim, num_heads=config.num_heads, dropout=config.dropout, batch_first=True)
        self.s2t_attn = nn.MultiheadAttention(config.latent_dim, num_heads=config.num_heads, dropout=config.dropout, batch_first=True)

        self.gate_network = nn.Sequential(
            nn.Linear(config.latent_dim * 3, config.latent_dim),
            nn.Sigmoid()
        )

        self.output_proj = nn.Sequential(
            nn.Linear(config.latent_dim * 2, config.latent_dim * 2),
            nn.GELU(),
            nn.Linear(config.latent_dim * 2, config.latent_dim)
        )
        self.latent_norm = nn.LayerNorm(config.latent_dim)

    def forward(self, table_num_data, table_cat_data, seq_data, seq_padding_mask=None):
        """
                table_num_data: [Batch, table_num_dim]
                table_cat_data: [Batch, table_cat_dim]
                seq_data: [Batch, seq_len, seq_feat_dim]
                seq_mask: [Batch, seq_len] (1=有效, 0=填充)
                """
        batch_size = table_num_data.shape[0]

        z_num_list = []
        for i in range(self.table_num_dim):
            feat = self.table_num_proj[i](table_num_data[:, i:i+1]).unsqueeze(1)
            z_num_list.append(feat)
        z_num_feat = torch.cat(z_num_list, dim=1)
        z_cat_feats = [emb(table_cat_data[:, i]).unsqueeze(1) for i, emb in enumerate(self.static_cat_emb)]
        z_cat_feat = torch.cat(z_cat_feats, dim=1)
        z_table = torch.cat([z_num_feat, z_cat_feat], dim=1)

        # ----------------------for ablations studies w/o tokenization------------------------
        # raw_table_concat = torch.cat([table_num_data, table_cat_data.float()], dim=1)
        # z_table_flat = self.naive_table_proj(raw_table_concat)
        # z_table = z_table_flat.unsqueeze(1)
        # ----------------------for ablations studies-----------------------------------------

        z_seq = self.pos_encoder(self.seq_proj(seq_data))

        z_table_norm = self.pre_norm_table(z_table)
        z_seq_norm = self.pre_norm_seq(z_seq)
        key_padding_mask = (seq_padding_mask == 0) if seq_padding_mask is not None else None

        table_enhanced, _ = self.t2s_attn(
            query=z_table_norm,
            key=z_seq_norm,
            value=z_seq_norm,
            key_padding_mask=key_padding_mask
        )
        seq_enhanced, _ = self.s2t_attn(
            query=z_seq_norm,
            key=z_table_norm,
            value=z_table_norm,
            key_padding_mask=None
        )

        if seq_padding_mask is not None:
            seq_mask_expanded = seq_padding_mask.unsqueeze(-1)
            seq_pooled = (seq_enhanced * seq_mask_expanded).sum(dim=1) / seq_mask_expanded.sum(dim=1).clamp(min=1)
        else:
            seq_pooled = seq_enhanced.mean(dim=1)
        table_pooled = table_enhanced.mean(dim=1)

        combined_info = torch.cat([table_pooled, seq_pooled, table_pooled * seq_pooled], dim=-1)
        gate = self.gate_network(combined_info)

        fused = torch.cat([table_pooled * gate, seq_pooled * (1 - gate)], dim=-1)
        # ----------------------for ablations studies w/o att ------------------------
        # table_pooled = z_table_norm.mean(dim=1)
        # seq_pooled = z_seq_norm.mean(dim=1)
        #
        # fused = torch.cat([table_pooled, seq_pooled], dim=-1)
        # ----------------------for ablations studies---------------------------------
        z = self.output_proj(fused)

        if z.shape[0] > 1:
            z = self.latent_norm(z)

        return z, {
            'z_table': z_table,
            'z_seq': z_seq
        }

class PositionalEncoding(nn.Module):
    def  __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]
