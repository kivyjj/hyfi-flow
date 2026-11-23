import torch
import torch.nn as nn
import torch.nn.functional as F
from config import config
from hyfi_flow.modules.hybrid_data_encoder import HybridDataEncoder
from hyfi_flow.modules.hybrid_data_decoder import HybridDataDecoder
from hyfi_flow.modules.vector_field import ContinuousVectorField

class FlowMatchingSystem(nn.Module):
    def __init__(self, encoder: HybridDataEncoder, decoder: HybridDataDecoder, vector_field: ContinuousVectorField):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.vector_filed = vector_field

    def compute_flow_loss(self, z1):
        batch_size = z1.shape[0]
        device = z1.device

        z0 = torch.randn_like(z1)
        t = torch.rand(batch_size, 1, device=device)
        z_t = (1 - t) * z0 + t * z1
        v_t = z1 - z0
        v_pred = self.vector_filed(z_t, t)

        loss = F.mse_loss(v_pred, v_t, reduction='mean')
        return loss

    def compute_distribution_loss(self, z):
        z_std = torch.std(z, dim=0)
        std_loss = F.mse_loss(z_std, torch.ones_like(z_std))

        z_mean = torch.mean(z, dim=0)
        mean_loss = F.mse_loss(z_mean, torch.zeros_like(z_mean))

        corr = torch.corrcoef(z.T)
        diag_mask = torch.eye(corr.shape[0], device=z.device)
        ortho_loss = F.mse_loss(corr * (1 - diag_mask), torch.zeros_like(corr))

        total_dist_loss = 5.0 * std_loss + 5.0 * mean_loss + 2.0 * ortho_loss

        return total_dist_loss, {
        "std_loss": std_loss.item(),
        "mean_loss": mean_loss.item(),
        "ortho_loss": ortho_loss.item()
    }

    def forward(self, table_num_data, table_cat_data, seq_data, seq_padding_mask=None, mode='train'):
        if mode == 'encode':
            z, _ = self.encoder(table_num_data, table_cat_data, seq_data, seq_padding_mask)
            return z

        device = table_num_data.device

        if mode == 'train':
            z1, _ = self.encoder(table_num_data, table_cat_data, seq_data, seq_padding_mask)
            out_num, out_cat_logits, out_seq = self.decoder(z1)

            # recon loss
            loss_recon_num = F.mse_loss(out_num, table_num_data)

            loss_recon_cat = 0.0
            for i in range(len(out_cat_logits)):
                max_index = out_cat_logits[i].size(-1) - 1
                safe_target = torch.clamp(table_cat_data[:, i].long(), min=0, max=max_index)
                loss_recon_cat += F.cross_entropy(out_cat_logits[i], safe_target)
            loss_recon_cat = loss_recon_cat / max(1, len(out_cat_logits))

            valid_seq_padding_mask = seq_padding_mask.unsqueeze(-1) if seq_padding_mask is not None else torch.ones_like(seq_data)
            sq_diff = (out_seq - seq_data) ** 2
            masked_sq_diff = sq_diff * valid_seq_padding_mask
            valid_elements = valid_seq_padding_mask.sum().clamp(min=1.0)
            loss_recon_seq = masked_sq_diff.sum() / valid_elements
            diff_pred = out_seq[:, 1:, :] - out_seq[:, :-1, :]
            diff_true = seq_data[:, 1:, :] - seq_data[:, :-1, :]
            mask_diff = valid_seq_padding_mask[:, 1:, :] * valid_seq_padding_mask[:, :-1, :]
            total_seq_loss = loss_recon_seq
            w = config.DATASET_LOSS_WEIGHTS.get(config.dataname, {'num': 1.0, 'cat': 1.0, 'seq': 1.0})
            total_recon_loss = w['num'] * loss_recon_num + w['cat'] * loss_recon_cat + w['seq'] * total_seq_loss

            # Flow Matching loss
            flow_loss = self.compute_flow_loss(z1)
            # distribution loss
            dist_loss, dist_metrics = self.compute_distribution_loss(z1)
            #total loss
            total_loss = 1.0 * flow_loss + 5.0 * total_recon_loss + 0.5 * dist_loss
            losses = {
                'total': total_loss.item(),
                'flow': flow_loss.item(),
                'recon': total_recon_loss.item(),
                'recon_num': loss_recon_num.item(),
                'recon_cat': loss_recon_cat.item(),
                'recon_seq': loss_recon_seq.item(),
                'distribution': dist_loss.item(),
                **dist_metrics
            }
            return total_loss, losses, z1

        elif mode == 'generate_uncond':
            z = torch.randn(config.num_samples, config.latent_dim, device=device)
            # ODE
            steps = 50
            dt = 1.0 / steps
            for i in range(steps):
                t_val = i * dt
                t = torch.full((config.num_samples, 1), t_val, device=device)

                v_final = self.vector_filed(z, t)
                v_final = torch.clamp(v_final, min=-20.0, max=20.0)
                z = z + v_final * dt
                z = torch.clamp(z, min=-15.0, max=15.0)

            out_table_num, out_table_cat_logits, out_seq = self.decoder(z)
            temperature = 1.0
            sampled_cat_indices = []
            for logits in out_table_cat_logits:
                scaled_logits = logits / temperature
                probs = torch.softmax(scaled_logits, dim=-1)
                probs = probs + 1e-6
                probs = probs / probs.sum(dim=-1, keepdim=True)
                sampled_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
                sampled_cat_indices.append(sampled_idx)
            out_table_cat_indices = torch.stack(sampled_cat_indices, dim=1)

            return out_table_num, out_table_cat_indices, out_seq
