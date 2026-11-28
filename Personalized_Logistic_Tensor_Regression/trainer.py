"""
Personalized_Logistic_Tensor_Regression/trainer.py
Chứa 2 phiên bản Cá nhân hóa + hàm tự động xuất XAI hai luồng:
  - OriginalPersonalizedLTR : Bản gốc Algorithm 1 (u_i = tanh(X_i w), PE sin/cos, v cố định)
  - AdaptivePersonalizedLTR : Bản đề xuất (Bio Decay + Scaled Softmax + HyperNet + Van gamma + XAI 2 luồng)
"""

import os
import sys
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Tự động kết nối sang thư mục Standard_Logistic_Tensor_Regression để dùng chung load_data & utils
_CURR_DIR = os.path.dirname(os.path.abspath(__file__))
_STD_DIR = os.path.abspath(os.path.join(_CURR_DIR, "..", "Standard_Logistic_Tensor_Regression"))
if _STD_DIR not in sys.path:
    sys.path.insert(0, _STD_DIR)

from load_data import load_data_main
from utils import (
    device,
    positional_encoding_torch,
    compute_causal_history,
    get_patient_wise_single_split,
    prepare_fold_splits,
    train_ltr_model,
)


class OriginalPersonalizedLTR(nn.Module):
    """[Model 2] Personalized LTR gốc (Algorithm 1): u_i = tanh(X_i w), v cố định, không van gamma."""
    def __init__(self, embeddings, scaler_dim=4):
        super().__init__()
        emb_t = F.normalize(torch.as_tensor(embeddings, dtype=torch.float32), p=2, dim=1)
        self.register_buffer("embeddings", emb_t)
        self.code_num, self.code_dim = emb_t.shape

        self.w_code = nn.Parameter(torch.empty(self.code_dim))
        self.w = nn.Parameter(torch.empty(self.code_dim + scaler_dim, 2))
        self.b = nn.Parameter(torch.zeros(2))
        self.pe_scale = nn.Parameter(torch.tensor(0.05))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.w_code, mean=0.0, std=0.05)
        nn.init.xavier_uniform_(self.w)
        nn.init.zeros_(self.b)
        nn.init.constant_(self.pe_scale, 0.05)

    def forward(self, x_codes, x_scaler, x_time_raw, x_time_scaled, n_visits, c_hist):
        mask = (x_codes >= 0).float()
        deg = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        idx = x_codes.clamp(min=0).long()
        E_batch = self.embeddings[idx]

        alpha_batch = torch.tanh(torch.matmul(E_batch, self.w_code)) * mask
        x = torch.bmm(alpha_batch.unsqueeze(1), E_batch).squeeze(1) / deg
        x = torch.cat([x, x_scaler], dim=-1)
        x = x + self.pe_scale * positional_encoding_torch(x_time_scaled, x.shape[1])
        logits = torch.matmul(x, self.w) + self.b
        gamma = torch.ones((x_codes.shape[0], 1), device=x_codes.device)
        return logits, alpha_batch, gamma


class AdaptivePersonalizedLTR(nn.Module):
    """[Model 4] Adaptive Personalized LTR (Đề xuất): tích hợp trọn bộ 5 cải tiến toán học."""
    def __init__(self, embeddings, scaler_dim=4, rank_r=2, hyper_hidden=16):
        super().__init__()
        self.rank_r = rank_r
        emb_t = F.normalize(torch.as_tensor(embeddings, dtype=torch.float32), p=2, dim=1)
        self.register_buffer("embeddings", emb_t)
        self.code_num, self.code_dim = emb_t.shape
        self.feat_dim = self.code_dim + scaler_dim

        # Cải tiến 1: Nhân suy giảm thời gian sinh học
        self.w_mu = nn.Parameter(torch.full((self.code_dim,), -2.0))
        # Cải tiến 2: Scaled Softmax Attention
        self.w_att = nn.Parameter(torch.empty(self.code_dim))
        # Nhánh Tập thể nền (v_pop)
        self.v_pop = nn.Parameter(torch.empty(self.feat_dim, 2))
        self.b = nn.Parameter(torch.zeros(2))

        # Cải tiến 3: HyperNet hạng thấp (delta_v = U_i V_i^T) + Van thích nghi lịch sử gamma_{i,t}
        self.hyper_fc = nn.Linear(self.code_dim, hyper_hidden)
        self.hyper_U = nn.Linear(hyper_hidden, self.feat_dim * rank_r)
        self.hyper_V = nn.Linear(hyper_hidden, rank_r * 2)
        self.w_n = nn.Parameter(torch.tensor(0.8))
        self.w_h = nn.Linear(self.code_dim, 1, bias=False)
        self.b_gamma = nn.Parameter(torch.tensor(-1.5))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.w_att, mean=0.0, std=0.05)
        nn.init.xavier_uniform_(self.v_pop)
        nn.init.zeros_(self.b)
        nn.init.xavier_uniform_(self.hyper_fc.weight)
        nn.init.zeros_(self.hyper_fc.bias)
        nn.init.normal_(self.hyper_U.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.hyper_U.bias)
        nn.init.normal_(self.hyper_V.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.hyper_V.bias)
        nn.init.zeros_(self.w_h.weight)

    def forward(self, x_codes, x_scaler, x_time_raw, x_time_scaled, n_visits, c_hist, return_xai=False):
        B = x_codes.shape[0]
        mask = (x_codes >= 0).float()
        idx = x_codes.clamp(min=0).long()
        E_batch = self.embeddings[idx]

        # Cải tiến 1: Suy giảm thời gian sinh học
        t_log = torch.log1p(x_time_raw.clamp(min=0.0)).unsqueeze(1)
        decay = torch.exp(-F.softplus(self.w_mu).unsqueeze(0) * t_log)
        X_tilde = E_batch * decay.unsqueeze(1)

        # Cải tiến 2: Scaled Softmax Attention
        scores = (torch.matmul(X_tilde, self.w_att) / math.sqrt(self.code_dim)).masked_fill(mask == 0, -1e9)
        u = F.softmax(scores, dim=1) * mask
        has_code = (mask.sum(dim=1, keepdim=True) > 0).float()
        u = u / u.sum(dim=1, keepdim=True).clamp(min=1e-8) * has_code

        c_it = torch.bmm(u.unsqueeze(1), X_tilde).squeeze(1)
        feat = torch.cat([c_it, x_scaler], dim=-1)

        # Cải tiến 3: Cá nhân hóa thích nghi v_{i,t} = v_pop + gamma_{i,t} * delta_v_{i,t}
        h = F.relu(self.hyper_fc(c_hist))
        U_i = self.hyper_U(h).view(B, self.feat_dim, self.rank_r)
        V_i = self.hyper_V(h).view(B, self.rank_r, 2)
        delta_v = torch.bmm(U_i, V_i) / math.sqrt(self.rank_r)

        n_log = torch.log1p(n_visits.clamp(min=0.0)).unsqueeze(1)
        gamma = torch.sigmoid(self.w_n * n_log + self.w_h(c_hist) + self.b_gamma)

        v_eff = self.v_pop.unsqueeze(0) + gamma.unsqueeze(-1) * delta_v
        logits = torch.bmm(feat.unsqueeze(1), v_eff).squeeze(1) + self.b

        if not return_xai:
            return logits, delta_v, gamma

        # Cải tiến 5: Phân rã XAI hai luồng (cộng tính chính xác theo log-odds)
        w_pop_diff = self.v_pop[: self.code_dim, 1] - self.v_pop[: self.code_dim, 0]
        delta_w_diff = delta_v[:, : self.code_dim, 1] - delta_v[:, : self.code_dim, 0]
        phi_pop = u * torch.matmul(X_tilde, w_pop_diff)
        phi_pers = gamma * u * torch.sum(X_tilde * delta_w_diff.unsqueeze(1), dim=-1)
        phi_total = phi_pop + phi_pers
        return logits, delta_v, gamma, u, phi_pop, phi_pers, phi_total


@torch.no_grad()
def export_dual_stream_xai(model, split_dict, word_index, tau, log_prior, save_csv_path, top_k=5, max_cases=50):
    """Xuất bảng giải thích XAI hai luồng (phi_pop vs. phi_pers) ra file CSV."""
    model.eval()
    idx_to_code = {v: k for k, v in word_index.items()}

    pos_multi = np.where((split_dict["y"] == 1) & (split_dict["nv"] >= 3))[0]
    pos_all = np.where(split_dict["y"] == 1)[0]
    selected = np.unique(np.concatenate([pos_multi, pos_all]))[:max_cases]

    rows = []
    for i in selected:
        bx = torch.from_numpy(split_dict["X"][i : i + 1]).long().to(device)
        bsc = torch.from_numpy(split_dict["sc"][i : i + 1]).float().to(device)
        btr = torch.from_numpy(split_dict["tm_raw"][i : i + 1]).float().to(device)
        bts = torch.from_numpy(split_dict["tm_sc"][i : i + 1]).float().to(device)
        bnv = torch.from_numpy(split_dict["nv"][i : i + 1]).float().to(device)
        bch = torch.from_numpy(split_dict["ch"][i : i + 1]).float().to(device)

        logits, _, gamma, _, phi_pop, phi_pers, phi_total = model(
            bx, bsc, btr, bts, bnv, bch, return_xai=True
        )
        prob_cal = float(F.softmax(logits + tau * log_prior, dim=1)[0, 1].item())
        gamma_val = float(gamma[0, 0].item())

        codes = split_dict["X"][i]
        valid_pos = np.where(codes >= 0)[0]
        if len(valid_pos) == 0:
            continue

        p_pop = phi_pop[0, valid_pos].cpu().numpy()
        p_pers = phi_pers[0, valid_pos].cpu().numpy()
        p_tot = phi_total[0, valid_pos].cpu().numpy()
        c_ids = codes[valid_pos]

        order = np.argsort(-np.abs(p_tot))[:top_k]
        for rank, idx_o in enumerate(order, 1):
            rows.append({
                "patient_ID": int(split_dict["pat"][i]),
                "visit_number_N": int(split_dict["nv"][i]),
                "time_elapse_days": round(float(split_dict["tm_raw"][i]), 1),
                "true_label": int(split_dict["y"][i]),
                "pred_prob_calibrated": round(prob_cal, 4),
                "gate_gamma": round(gamma_val, 4),
                "xai_rank": rank,
                "icd_code": idx_to_code.get(int(c_ids[idx_o]), str(c_ids[idx_o])),
                "phi_pop_collective": round(float(p_pop[idx_o]), 5),
                "phi_pers_individual": round(float(p_pers[idx_o]), 5),
                "phi_total": round(float(p_tot[idx_o]), 5),
            })

    df_xai = pd.DataFrame(rows)
    df_xai.to_csv(save_csv_path, index=False)
    return df_xai


if __name__ == "__main__":
    dataset = load_data_main(pooling_methods="attention", time_unit="days", embeddings_root="../data_temp")
    nv, ch = compute_causal_history(dataset["main_features"], dataset["patient_ID"], dataset["embeddings"])
    tr_m, va_m, te_m = get_patient_wise_single_split(dataset["patient_ID"], dataset["labels"], random_state=1995)
    splits = prepare_fold_splits(dataset, nv, ch, tr_m, va_m, te_m)

    emb = dataset["embeddings"]
    rows = []
    best_adapt, adapt_log_prior = None, None

    for name, mdl, is_imp, lr in [
        ("2. Personalized LTR (GOC)",  OriginalPersonalizedLTR(emb), False, 5e-3),
        ("4. Adaptive PLTR (DE XUAT)", AdaptivePersonalizedLTR(emb), True,  3e-3),
    ]:
        trained_mdl, metrics, _, _, log_prior = train_ltr_model(mdl, splits, is_improved=is_imp, lr=lr, seed=1995)
        metrics["Model"] = name
        rows.append(metrics)
        if name.startswith("4."):
            best_adapt, adapt_log_prior = trained_mdl, log_prior

    cols = ["Model", "AUROC", "AUPRC", "F1", "Recall", "Precision", "Brier", "ECE", "Max_Prob", "Mean_Gamma"]
    print("\n=== TEST NHANH 1 SPLIT: PERSONALIZED GOC vs. ADAPTIVE PLTR ===")
    print(pd.DataFrame(rows)[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    out_dir = os.path.join(_CURR_DIR, "results_single")
    os.makedirs(out_dir, exist_ok=True)
    df_xai = export_dual_stream_xai(
        best_adapt, splits["test"], dataset["word_index"], tau=1.0,
        log_prior=adapt_log_prior, save_csv_path=os.path.join(out_dir, "xai_dual_stream.csv")
    )
    print("\n--- XEM TRUOC 10 DONG XAI HAI LUONG ---")
    print(df_xai.head(10).to_string(index=False))