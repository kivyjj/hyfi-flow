import torch.nn as nn
import torch.nn.functional as F
from config import config


class ContinuousVectorField(nn.Module):

    def __init__(self, device):
        super().__init__()
        self.device = device
        self.input_dim = config.latent_dim  # 即 latent_dim

        # time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim)
        )

        # AdaLN
        self.ada_params = nn.Linear(
            config.hidden_dim,
            config.num_blocks * config.hidden_dim * 2
        )

        self.input_projection = nn.Linear(self.input_dim, config.hidden_dim)

        # main network（ResBlock + AdaLN）
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim * 2),
                nn.SiLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim * 2, config.hidden_dim)
            ) for _ in range(config.num_blocks)
        ])

        # output
        self.output_head = nn.Linear(config.hidden_dim, self.input_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

        nn.init.zeros_(self.ada_params.weight)
        nn.init.zeros_(self.ada_params.bias)

    def forward(self, z_t, t):
        batch_size = z_t.shape[0]

        t_emb = self.time_embed(t)  # [B, hidden_dim]
        ada_res = self.ada_params(t_emb).chunk(config.num_blocks * 2, dim=-1)
        h = self.input_projection(z_t)  # [B, hidden_dim]

        for i, block in enumerate(self.blocks):
            gamma, beta = ada_res[2 * i], ada_res[2 * i + 1]  # [B, hidden_dim]
            residual = h
            h = F.layer_norm(h, (config.hidden_dim,))
            h = h * (1 + gamma) + beta
            h = block(h)
            h = residual + h

        v_pred = self.output_head(h)  # [B, latent_dim]

        return v_pred
