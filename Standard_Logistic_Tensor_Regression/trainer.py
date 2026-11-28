"""
Standard_Logistic_Tensor_Regression/trainer.py
Chứa 2 phiên bản Tập thể (Population-level):
  - OriginalStandardLTR : Bản gốc (code_weight tĩnh + tanh + PE sin/cos + Weighted CE)
  - ImprovedStandardLTR : Bản cải tiến (Bio Decay + Scaled Softmax + PA-Focal Loss, gamma = 0)
"""

import os
import math
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from load_data import load_data_main
from utils import (
    compute_causal_history,
    get_patient_wise_single_split,
    prepare_fold_splits,
    train_ltr_model,
)


class OriginalStandardLTR(nn.Module):
    """[Model 1] Standard LTR gốc: học 1 trọng số tĩnh cho mỗi mã ICD trên toàn quần thể."""
    def __init__(self, embeddings, scaler_dim=4):
        super().__init__()
        emb_t = F.normalize(torch.as_tensor(embeddings, dtype=torch.float32), p=2, dim=1)
        self.register_buffer("embeddings", emb_t)
        self.code_num, self.code_dim = emb_t.shape

        self.code_weight = nn.Parameter(torch.empty(self.code_num, 1))
        self.w = nn.Parameter(torch.empty(self.code_dim + scaler_dim, 2))
        self.b = nn.Parameter(torch.zeros(2))
        self.pe_scale = nn.Parameter(torch.tensor(0.05))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.code_weight, mean=0.2, std=0.05)
        nn.init.xavier_uniform_(self.w)
        nn.init.zeros_(self.b)
        nn.init.constant_(self.pe_scale, 0.05)

    def forward(self, x_codes, x_scaler, x_time_raw, x_time_scaled, n_visits, c_hist):
        from utils import positional_encoding_torch

        alpha_all = torch.tanh(self.code_weight).squeeze(1)
        mask = (x_codes >= 0).float()
        deg = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        idx = x_codes.clamp(min=0).long()

        E_batch = self.embeddings[idx]
        alpha_batch = alpha_all[idx] * mask
        x = torch.bmm(alpha_batch.unsqueeze(1), E_batch).squeeze(1) / deg
        x = torch.cat([x, x_scaler], dim=-1)
        x = x + self.pe_scale * positional_encoding_torch(x_time_scaled, x.shape[1])
        logits = torch.matmul(x, self.w) + self.b
        gamma = torch.zeros((x_codes.shape[0], 1), device=x_codes.device)
        return logits, alpha_batch, gamma


class ImprovedStandardLTR(nn.Module):
    """[Model 3] Standard LTR cải tiến: Bio Decay + Scaled Softmax + PA-Focal Loss (gamma = 0)."""
    def __init__(self, embeddings, scaler_dim=4):
        super().__init__()
        emb_t = F.normalize(torch.as_tensor(embeddings, dtype=torch.float32), p=2, dim=1)
        self.register_buffer("embeddings", emb_t)
        self.code_num, self.code_dim = emb_t.shape
        self.feat_dim = self.code_dim + scaler_dim

        # Cải tiến 1: Tốc độ suy giảm thời gian sinh học w_mu
        self.w_mu = nn.Parameter(torch.full((self.code_dim,), -2.0))
        # Cải tiến 2: Vector chú ý mã bệnh cho Scaled Softmax
        self.w_att = nn.Parameter(torch.empty(self.code_dim))
        # Hệ số hồi quy Tập thể v_pop & bias b
        self.v_pop = nn.Parameter(torch.empty(self.feat_dim, 2))
        self.b = nn.Parameter(torch.zeros(2))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.w_att, mean=0.0, std=0.05)
        nn.init.xavier_uniform_(self.v_pop)
        nn.init.zeros_(self.b)

    def forward(self, x_codes, x_scaler, x_time_raw, x_time_scaled, n_visits, c_hist):
        B = x_codes.shape[0]
        mask = (x_codes >= 0).float()
        idx = x_codes.clamp(min=0).long()
        E_batch = self.embeddings[idx]

        # Cải tiến 1: Nhân cổng suy giảm sinh học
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
        logits = torch.matmul(feat, self.v_pop) + self.b

        zero_aux = torch.zeros((B, 1), device=x_codes.device)
        gamma = torch.zeros((B, 1), device=x_codes.device)
        return logits, zero_aux, gamma


if __name__ == "__main__":
    dataset = load_data_main(pooling_methods="attention", time_unit="days", embeddings_root="../data_temp")
    nv, ch = compute_causal_history(dataset["main_features"], dataset["patient_ID"], dataset["embeddings"])
    tr_m, va_m, te_m = get_patient_wise_single_split(dataset["patient_ID"], dataset["labels"], random_state=1995)
    splits = prepare_fold_splits(dataset, nv, ch, tr_m, va_m, te_m)

    emb = dataset["embeddings"]
    rows = []
    for name, mdl, is_imp, lr in [
        ("1. Standard LTR (GOC)",      OriginalStandardLTR(emb), False, 5e-3),
        ("3. Standard LTR (CAI TIEN)", ImprovedStandardLTR(emb), True,  3e-3),
    ]:
        _, metrics, _, _, _ = train_ltr_model(mdl, splits, is_improved=is_imp, lr=lr, seed=1995)
        metrics["Model"] = name
        rows.append(metrics)

    cols = ["Model", "AUROC", "AUPRC", "F1", "Recall", "Precision", "Brier", "ECE", "Max_Prob"]
    print("\n=== TEST NHANH 1 SPLIT: STANDARD GOC vs. STANDARD CAI TIEN ===")
    print(pd.DataFrame(rows)[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))