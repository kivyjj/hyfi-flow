import torch.nn as nn
from finflow.modules.hybrid_data_encoder import PositionalEncoding
from config import config

class HybridDataDecoder(nn.Module):
    def __init__(self, table_cat_dim, cat_cardinalities, table_num_dim, seq_feat_dim, seq_len):
        super().__init__()
        self.table_cat_dim = table_cat_dim
        self.seq_len = seq_len

        self.decode_proj = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim * 2),
            nn.GELU(),
            nn.Linear(config.latent_dim * 2, config.latent_dim * 2)
        )

        if table_num_dim is not None:
            self.table_num_head = nn.Sequential(
                nn.Linear(config.latent_dim, config.latent_dim * 2),
                nn.LayerNorm(config.latent_dim * 2),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(config.latent_dim * 2, config.latent_dim),
                nn.SiLU(),
                nn.Linear(config.latent_dim, table_num_dim)
            )

        if table_cat_dim is not None:
            self.static_cat_heads = nn.ModuleList([
                nn.Linear(config.latent_dim, c) for c in cat_cardinalities
            ])

        if seq_feat_dim is not None:
            self.temporal_reconstruction = nn.Sequential(
                nn.Linear(config.latent_dim, config.latent_dim * 2),
                nn.GELU(),
                nn.Linear(config.latent_dim * 2, seq_feat_dim)
            )
            self.pos_encoder = PositionalEncoding(config.latent_dim, max_len=seq_len)
            # self.seq_transformer = nn.TransformerEncoder(
            #     nn.TransformerEncoderLayer(
            #         d_model=config.latent_dim,
            #         nhead=config.num_heads,
            #         dim_feedforward=config.latent_dim * 4,
            #         dropout=config.dropout,
            #         batch_first=True
            #     ),
            #     num_layers=2
            # )

    def forward(self, z):
        batch_size = z.shape[0]

        z_expanded = self.decode_proj(z)
        z_table_latent = z_expanded[:, :config.latent_dim]
        z_seq_latent = z_expanded[:, config.latent_dim:]

        out_table_num = self.table_num_head(z_table_latent)

        out_table_cat_logits = []
        for head in self.static_cat_heads:
            out_table_cat_logits.append(head(z_table_latent))

        z_seq_series = z_seq_latent.unsqueeze(1).expand(-1, self.seq_len, -1)
        z_seq_series = self.pos_encoder(z_seq_series)
        # z_seq_series = self.seq_transformer(
        #     z_seq_series
        # )

        out_seq = self.temporal_reconstruction(z_seq_series)

        return out_table_num, out_table_cat_logits, out_seq
