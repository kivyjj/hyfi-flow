import torch
from tqdm import tqdm
from config import config
from finflow.flow_matching_system import FlowMatchingSystem
import numpy as np
import pandas as pd
import time as t
import os
import gc
import finflow.utils as utils
import wandb
import warnings
from baseline.evaluate_tstr import evaluate_ml_efficacy_tstr
from baseline.evaluate_synthetic_data import evaluate_generation_metrics

class Trainer:
    def __init__(self, system: FlowMatchingSystem, project_name="FinFlow-Gate-Synthesis_FM"):
        self.system = system
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.system.to(self.device)

        self.save_dir = getattr(config, 'save_dir', './results')
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, 'generated_data'), exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, 'checkpoints'), exist_ok=True)

        self.optimizer = torch.optim.AdamW(
            self.system.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999)
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.epochs
        )

        self.history = {
            'train_loss': [],
            'val_loss': [],
            'latent_stats': []
        }

        wandb.init(
            project=project_name,
            name=f"Run_{int(t.time())}",
            config=vars(config)
        )

    def train_epoch(self, data_loader, epoch):
        self.system.train()
        total_loss = 0
        batch_losses = []
        pbar = tqdm(data_loader, desc=f"Epoch{epoch}")
        for batch_idx, batch in enumerate(pbar):
            table_num_data = batch['table_num'].to(self.device).float()
            table_cat_data = batch['table_cat'].to(self.device)
            seq_data = batch['sequence'].to(self.device).float()
            seq_padding_mask = batch['seq_padding_mask'].to(self.device).float() if 'seq_padding_mask' in batch else None

            loss, losses, z1 = self.system(table_num_data, table_cat_data, seq_data, seq_padding_mask, mode='train')

            self.optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.system.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            batch_losses.append(losses)
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'flow': f"{losses['flow']:.4f}",
                'recon': f"{losses['recon']:.4f}",
                'dist': f"{losses['distribution']:.4f}",
                'z_std': f"{z1.std().item():.3f}"
            })

        avg_loss = total_loss / len(data_loader)
        self.scheduler.step()

        return avg_loss, batch_losses

    def validate(self, dataloader):
        self.system.eval()
        val_losses = []

        with torch.no_grad():
            for batch in dataloader:
                table_num_data = batch['table_num'].to(self.device).float()
                table_cat_data = batch['table_cat'].to(self.device)
                sequence = batch['sequence'].to(self.device).float()
                seq_padding_mask = batch['seq_padding_mask'].to(self.device).float() if 'seq_padding_mask' in batch else None

                loss, losses, _ = self.system(table_num_data, table_cat_data, sequence, seq_padding_mask, mode='train')
                val_losses.append(loss.item())
            return np.nanmean(val_losses)

    def generate_and_save(self, epoch):
        self.system.eval()
        print(f"--- Generating samples for Epoch {epoch} ---")
        with torch.no_grad():
            dummy_num = torch.zeros(config.batch_size, config.table_num_dim, device=self.device)
            dummy_cat = torch.zeros(config.batch_size, config.table_cat_dim, device=self.device)
            dummy_seq = torch.zeros(config.batch_size, config.seq_len, config.seq_dim, device=self.device)

         # Unconditional Synthesis
            gen_num, gen_cat, gen_seq = self.system(
               dummy_num, dummy_cat, dummy_seq, mode='generate_uncond'
            )

            seq = gen_seq
            final_seq_data = utils.inverse_transform_sequence(
                self.system.encoder.seq_scalers,
                seq,
                config.seq_columns
            )
            final_num_data = utils.inverse_transform_table_num(
                self.system.encoder.num_scalers,
                gen_num,
                config.num_columns
            )
            final_cat_data = utils.decode_output_to_labels(
                self.system.encoder.cat_encoders,
                gen_cat,
                config.cat_columns
            )
            df_num = pd.DataFrame(final_num_data) if not isinstance(final_num_data, pd.DataFrame) else final_num_data
            df_cat = pd.DataFrame(final_cat_data) if not isinstance(final_cat_data, pd.DataFrame) else final_cat_data
            full_df = pd.concat([df_num, df_cat], axis=1)
            timestamp = int(t.time())
            csv_path = os.path.join(self.save_dir, 'generated_data', f'tabular_epoch{epoch}_{timestamp}.csv')
            full_df.to_csv(csv_path, index=False)

            seq_path = os.path.join(self.save_dir, 'generated_data', f'sequence_epoch{epoch}_{timestamp}.npy')
            np.save(seq_path, final_seq_data)

        print(f"Generated data saved to {self.save_dir}/generated_data/")

    def train(self, train_loader, val_loader, all_loader):
        start_time = t.time()
        for epoch in range(config.epochs + 1):
            train_loss, batch_losses = self.train_epoch(train_loader, epoch)
            val_loss = self.validate(val_loader)

            avg_flow = np.mean([b.get('flow', 0) for b in batch_losses])
            avg_recon = np.mean([b.get('recon', 0) for b in batch_losses])
            avg_dist = np.mean([b.get('distribution', 0) for b in batch_losses])
            log_dict = {
                "epoch": epoch,
                "Learning_Rate": self.optimizer.param_groups[0]['lr'],
                "Loss/Total_Train": train_loss,
                "Loss/Total_Val": val_loss,
                "Loss_Detail/Flow_Loss": avg_flow,
                "Loss_Detail/Recon_Loss": avg_recon,
                "Loss_Detail/Dist_Reg_Loss": avg_dist,
            }

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            print(f"Summary - Epoch {epoch}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

            if epoch == config.epochs:
                train_time = t.time() - start_time
                print(f"🎉 训练完成！耗时: {train_time / 60:.2f} 分钟")
                self.save_checkpoint(epoch)
                self.generate_and_save(epoch)
                latent_stats = self.analyze_latent_space(all_loader)
                log_dict.update({
                    "Latent_Space/Avg_Correlation": latent_stats['avg_corr'],
                    "Latent_Space/Gaussian_Score": latent_stats['gaussian_score'],
                    "Latent_Space/z_mean": latent_stats['z_mean'],
                    "Latent_Space/mean_abs": latent_stats['mean_abs'],
                    "Latent_Space/std_mean": latent_stats['std_mean'],
                    "Latent_Space/std_cv": latent_stats['std_cv']
                })
                eval_metrics, eval_tstr = self.evaluate(all_loader)
                log_dict.update({
                    "Metrics_Synthesis/Tabular_Cat_TVD": eval_metrics.get('tab_cat_tvd', 0),
                    "Metrics_Synthesis/Sequence_ACF": eval_metrics.get('seq_acf_mae', 0),
                    "Metrics_Synthesis/B-CMHD": eval_metrics.get('cross_modal_corr_diff', 0),
                    "Metrics_Synthesis/Joint_Diversity_Ratio": eval_metrics.get('joint_div_ratio', 0),
                    "Metrics_SDMetrics/Column_Shapes": eval_metrics.get('sdv_shape_score', 0),
                    "Metrics_SDMetrics/Pair_Trends": eval_metrics.get('sdv_trend_score', 0),
                    "Metrics_SDMetrics/TSTR_retention_rate": eval_tstr.get('utility_retention', 0),
                    "Metrics_Privacy/mean_dcr": eval_metrics.get('mean_dcr', 0),
                    "Metrics_Privacy/mean_nndr": eval_metrics.get('mean_nndr', 0)
                })
            wandb.log(log_dict)
        wandb.finish()

    def analyze_latent_space(self, dataloader):
        self.system.eval()

        with torch.no_grad():
            all_z = []
            for batch in dataloader:
                table_num_data = batch['table_num'].to(self.device).float()
                table_cat_data = batch['table_cat'].to(self.device)
                sequence = batch['sequence'].to(self.device).float()
                seq_padding_mask = batch['seq_padding_mask'].to(self.device).float() if 'seq_padding_mask' in batch else None

                z = self.system(table_num_data, table_cat_data, sequence, seq_padding_mask, mode='encode')
                all_z.append(z.cpu().numpy())

            all_z = np.vstack(all_z)
            corr_matrix = np.corrcoef(all_z.T)
            avg_corr = np.abs(corr_matrix[~np.eye(corr_matrix.shape[0], dtype=bool)]).mean()
            dim_stds = all_z.std(axis=0)
            dim_mean = all_z.mean(axis=0)
            gausse_score = self.compute_gaussian_score(all_z)
            print("\nlatent space analysis:")
            print(f"  shape: {all_z.shape[1]}, average corr：{avg_corr:.4f}")
            print(f"  mean: {all_z.mean(axis=0)[:5]}...")
            print(f"  std: {all_z.std(axis=0)[:5]}...")
            print(f"  gausse score: {gausse_score:.4f}")
            return {'avg_corr': avg_corr,
                    'gaussian_score': gausse_score,
                    'z_mean': dim_mean.mean(),
                    'mean_abs': np.abs(dim_mean).mean(),
                    'std_mean': dim_stds.mean(),
                    'std_cv': dim_stds.std()/dim_stds.mean()}

    @staticmethod
    def compute_gaussian_score(z):
        from scipy import stats
        # KS
        scores = []
        for i in range(min(10, z.shape[1])):
            stat, _ = stats.kstest(z[:, i], 'norm')
            scores.append(1 - stat)
        return np.mean(scores)
    def evaluate(self, data_loader):
        self.system.eval()
        print("\n=== Running Comprehensive Evaluation ===")
        total_params = sum(p.numel() for p in self.system.parameters() if p.requires_grad)
        print(f"FinFlow-Gate Total Parameters: {total_params / 1e6:.2f} M")
        metrics = {}
        tstr = {}
        gen_metrics, gen_tstr = self.evaluate_generation(data_loader)
        metrics.update(gen_metrics)
        tstr.update(gen_tstr)
        print("\n--- [Synthesis Metrics] ---")
        print(f"  [1. Uni-Modal] Tabular Cat Fidelity (TVD): {metrics['tab_cat_tvd']:.4f} (↓ better)")
        print(f"  [1. Uni-Modal] Sequence Fidelity (ACF):  {metrics['seq_acf_mae']:.4f} (↓ better)")
        print(f"  [2. Cross-Modal] Correlation Diff (CMCD): {metrics['cross_modal_corr_diff']:.4f} (↓ better)")
        print(f"  [3. Joint Dist] Diversity Ratio (JDDR): {metrics['joint_div_ratio']:.4f} (≈ 1.0 is best)")
        print(f"  [🏆 SDMetrics] Column Shapes Score: {metrics['sdv_shape_score'] * 100:.2f}% (↑ better)")
        print(f"  [🏆 SDMetrics] Pair Trends Score: {metrics['sdv_trend_score'] * 100:.2f}% (↑ better)")
        print(f"  [Privacy] mean_dcr: {metrics['mean_dcr'] * 100:.2f}% (↑ better)")
        print(f"  [Privacy] mean_nndr: {metrics['mean_nndr'] * 100:.2f}% (↑ better)")
        print("========================================")
        return metrics, tstr

    def evaluate_generation(self, data_loader):
        """
        Three-Dimensional Evaluation:
        1. Uni-Modal Fidelity: TVD for Categorical, ACF for Sequence
        2. Cross-Modal Correlation Difference: Tabular vs Temporal Profiles
        3. Joint Diversity Ratio: Global Euclidean Manifold
        4. SDMetrics Shapes & Trends for Tabular Only
        """

        real_num_list = []
        real_cat_list = []
        real_seq_list = []
        real_mask_list = []

        self.system.eval()
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                table_num = batch['table_num'].to(self.device).float()
                table_cat = batch['table_cat'].to(self.device)
                seq_data = batch['sequence'].to(self.device).float()
                seq_padding_mask = batch['seq_padding_mask'].to(
                    self.device).float() if 'seq_padding_mask' in batch else None

                real_num_list.append(table_num.cpu().numpy())
                real_cat_list.append(table_cat.cpu().numpy())
                real_seq_list.append(seq_data.cpu().numpy())
                if seq_padding_mask is not None:
                    real_mask_list.append(seq_padding_mask.cpu().numpy())

        # ========================================================
        # Step 1: 整合真实数据
        # ========================================================
        real_nums_np = np.vstack(real_num_list)
        real_cats_np = np.vstack(real_cat_list)
        real_seqs_np = np.vstack(real_seq_list)
        real_masks_np = np.vstack(real_mask_list) if real_mask_list else None

        total_samples = real_nums_np.shape[0]
        # ========================================================
        # 【核心修复】：分批生成 (Chunked Generation) 杜绝 OOM 爆炸
        # ========================================================
        print(f">> 正在分批生成 {total_samples} 条合成数据 (防止内存溢出)...")
        gen_num_list, gen_cat_list, gen_seq_list = [], [], []

        # 每次只生成 1000 条 (如果你显存够大，可以设为 2000；如果还爆，降到 500)
        chunk_size = 2000

        with torch.no_grad():
            for offset in range(0, total_samples, chunk_size):
                current_batch_size = min(chunk_size, total_samples - offset)
                config.num_samples = current_batch_size

                # 构造这一小批次的空输入
                dummy_num = torch.zeros(current_batch_size, config.table_num_dim, device=self.device)
                dummy_cat = torch.zeros(current_batch_size, config.table_cat_dim, device=self.device)
                dummy_seq = torch.zeros(current_batch_size, config.seq_len, config.seq_dim, device=self.device)

                b_gen_num, b_gen_cat, b_gen_seq = self.system(
                    dummy_num, dummy_cat, dummy_seq, None, mode='generate_uncond'
                )

                # 必须立即 detach 并转移到 CPU，防止 GPU 显存泄漏
                gen_num_list.append(b_gen_num.detach().cpu().numpy())
                gen_cat_list.append(b_gen_cat.detach().float().cpu().numpy())
                gen_seq_list.append(b_gen_seq.detach().cpu().numpy())

                # 清理临时变量释放显存
                del dummy_num, dummy_cat, dummy_seq, b_gen_num, b_gen_cat, b_gen_seq

        # 拼接所有生成的批次
        gen_nums_np = np.vstack(gen_num_list)
        gen_cats_np = np.vstack(gen_cat_list)
        gen_seqs_np = np.vstack(gen_seq_list)

        del gen_num_list, gen_cat_list, gen_seq_list
        gc.collect()

        # ========================================================
        # Step 2: 反归一化 (Decoding) 恢复真实物理量级
        # ========================================================
        print(">> 0. decoding (Inverse Transform)...")

        real_nums_dict = utils.inverse_transform_table_num(self.system.encoder.num_scalers, real_nums_np,
                                                           config.num_columns)
        gen_nums_dict = utils.inverse_transform_table_num(self.system.encoder.num_scalers, gen_nums_np,
                                                          config.num_columns)
        real_nums_np = np.column_stack([real_nums_dict[col] for col in config.num_columns])
        gen_nums_np = np.column_stack([gen_nums_dict[col] for col in config.num_columns])

        real_seqs_np = utils.inverse_transform_sequence(self.system.encoder.seq_scalers, real_seqs_np,
                                                        config.seq_columns)
        gen_seqs_np = utils.inverse_transform_sequence(self.system.encoder.seq_scalers, gen_seqs_np, config.seq_columns)

        # ========================================================
        # Step 3: 下游机器学习效用评估 (TSTR)
        # ========================================================
        print("------------------ TSTR Evaluation ---------------------")
        # 修改 target_col_idx 为你确定的目标列索引
        tstr = evaluate_ml_efficacy_tstr(
            real_nums_np, real_cats_np, real_seqs_np, real_masks_np,
            gen_nums_np, gen_cats_np, gen_seqs_np,
            target_col_idx=config.target_col_idx, is_categorical_target=config.is_categorical_target
        )

        # ========================================================
        # Step 4: 调用统一神级评估引擎 (Universal Evaluation)
        # ========================================================
        metrics = evaluate_generation_metrics(
            real_nums_np, real_cats_np, real_seqs_np, real_masks_np,
            gen_nums_np, gen_cats_np, gen_seqs_np
        )

        return metrics, tstr

    def save_checkpoint(self, epoch):
        save_path = os.path.join(self.save_dir, 'checkpoints', f'model_epoch_{epoch}.pt')
        torch.save({
            'epoch': epoch,
            'system_state': self.system.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'history': self.history,
        }, save_path)
        print(f"checkpoint saved: {save_path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.system.load_state_dict(checkpoint['system_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state'])
        self.history = checkpoint['history']
        print(f"checkpoint loaded: {path}")
