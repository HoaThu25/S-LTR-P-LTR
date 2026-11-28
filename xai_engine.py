"""
Standard_Logistic_Tensor_Regression/xai.py
Hệ thống XAI nâng cấp cho 4 mô hình LTR / Adaptive PLTR (MIMIC-IV Heart Failure):
1. Phân rã hai luồng cộng tính chính xác: phi_total = phi_pop + phi_pers (ICD + Labs).
2. Kiểm định định lượng: Deletion (Comprehensiveness), Insertion (Sufficiency) & Random Baseline.
3. Đối chứng độc lập với Entity-Level KernelSHAP (Spearman, Top-5 Overlap, tốc độ, biểu đồ slide).
"""

import inspect
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
import matplotlib.pyplot as plt


DEFAULT_LAB_NAMES = ["BP", "HR", "CHLOR", "SOD"]


def _detect_pad_idx(X_indices, pad_idx=None):
    if pad_idx is not None:
        return int(pad_idx)
    return -1 if np.any(X_indices < 0) else 0


def _unwrap_model(model):
    return getattr(model, "estimator", model)


def _forward_raw(model, bx, bsc, bt, bnv=None, bch=None, bt_sc=None):
    """Gọi forward tương thích tự động cho mô hình 3, 4, 5 hoặc 6 đầu vào (có cả tm_raw & tm_sc)."""
    est = _unwrap_model(model)
    sig = inspect.signature(est.forward)
    params = [k for k in sig.parameters.keys() if k != "self"]
    bt_s = bt if bt_sc is None else bt_sc

    if len(params) >= 6 and bnv is not None and bch is not None:
        p2 = params[2].lower()
        if "sc" in p2 or "norm" in p2:
            return est(bx, bsc, bt_s, bt, bnv, bch)
        return est(bx, bsc, bt, bt_s, bnv, bch)
    if len(params) >= 5 and bnv is not None and bch is not None:
        return est(bx, bsc, bt, bnv, bch)
    if len(params) >= 4 and bnv is not None:
        return est(bx, bsc, bt, bnv)
    return est(bx, bsc, bt)

def _extract_logits_and_probs(raw_out):
    """Chuẩn hóa đầu ra (tensor / tuple / dict) về cặp (logits_1d, probs_1d)."""
    if isinstance(raw_out, dict):
        logits = raw_out.get("logits", raw_out.get("logit", raw_out.get("out")))
    elif isinstance(raw_out, (tuple, list)):
        logits = raw_out[0]
    else:
        logits = raw_out

    if logits.ndim == 2 and logits.shape[1] == 2:
        probs = F.softmax(logits, dim=1)[:, 1]
        score = logits[:, 1] - logits[:, 0]
    else:
        score = logits.reshape(-1)
        probs = torch.sigmoid(score)
    return score, probs


@torch.no_grad()
def predict_probs_batch(
    model,
    X_indices,
    lab_feats,
    time_feats,
    num_visits=None,
    c_hist=None,
    batch_size=256,
):
    """Dự đoán xác suất suy tim theo batch cho toàn bộ 4 mô hình."""
    est = _unwrap_model(model)
    est.eval()
    device = next(est.parameters()).device

    n = len(X_indices)
    probs_all = np.zeros(n, dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bx = torch.from_numpy(np.asarray(X_indices[start:end])).long().to(device)
        bsc = torch.from_numpy(np.asarray(lab_feats[start:end])).float().to(device)
        bt = torch.from_numpy(np.asarray(time_feats[start:end])).float().to(device)
        bnv = (
            torch.from_numpy(np.asarray(num_visits[start:end])).float().to(device)
            if num_visits is not None
            else None
        )
        bch = (
            torch.from_numpy(np.asarray(c_hist[start:end])).float().to(device)
            if c_hist is not None
            else None
        )
        raw_out = _forward_raw(est, bx, bsc, bt, bnv, bch)
        _, probs = _extract_logits_and_probs(raw_out)
        probs_all[start:end] = probs.detach().cpu().numpy()

    return probs_all


def _try_exact_dual_stream_single(est, bx, bsc, bt, bnv, bch, pad_idx):
    """
    Thử trích xuất phân rã nội tại chính xác phi_pop & phi_pers trực tiếp từ mô hình.
    Hỗ trợ:
      1) Mô hình có sẵn phương thức `explain_visit(...)` hoặc `forward_with_xai(...)`.
      2) Mô hình có các tầng chuẩn của AdaptivePersonalizedLTR / ImprovedStandardLTR.
    Trả về None nếu là mô hình lạ để chuyển sang fallback tính hiệu ứng biên theo logit.
    """
    # Nhánh 1: Mô hình đã cài sẵn hàm giải thích chuyên dụng
    for method_name in ("explain_visit", "decompose_visit", "forward_with_xai"):
        if hasattr(est, method_name):
            fn = getattr(est, method_name)
            try:
                res = fn(bx, bsc, bt, bnv, bch)
                if isinstance(res, dict) and "icd_pop" in res and "icd_pers" in res:
                    return res
            except TypeError:
                pass

    # Nhánh 2: Trích xuất trực tiếp từ các tham số của ImprovedStandardLTR / AdaptivePersonalizedLTR
    emb_tensor = None
    if hasattr(est, "embeddings") and isinstance(est.embeddings, torch.Tensor):
        emb_tensor = est.embeddings
    elif hasattr(est, "emb") and isinstance(est.emb, torch.nn.Embedding):
        emb_tensor = est.emb.weight

    if emb_tensor is None:
        return None

    codes = bx[0]  # (L,)
    valid_mask = codes != pad_idx
    if not torch.any(valid_mask):
        return {
            "icd_pop": {},
            "icd_pers": {},
            "lab_pop": np.zeros(bsc.shape[1], dtype=np.float32),
            "lab_pers": np.zeros(bsc.shape[1], dtype=np.float32),
            "gamma": 0.0,
        }

    # Lấy vector embedding và áp dụng suy giảm sinh học nếu có w_mu
    safe_codes = codes.clamp(min=0)
    x_emb = emb_tensor[safe_codes]  # (L, D)
    emb_dim = x_emb.shape[1]

    if hasattr(est, "w_mu"):
        t_val = torch.clamp(bt[0], min=0.0)
        decay = torch.exp(-F.softplus(est.w_mu) * torch.log1p(t_val))
        x_tilde = x_emb * decay.unsqueeze(0)
    else:
        x_tilde = x_emb

    # Tính trọng số attention u (L,)
    u = None
    if hasattr(est, "w_attn"):
        scores = torch.matmul(x_tilde, est.w_attn.reshape(-1)) / np.sqrt(float(emb_dim))
        scores = scores.masked_fill(~valid_mask, -1e9)
        u = F.softmax(scores, dim=0)
    elif hasattr(est, "attn_w"):
        scores = torch.matmul(x_tilde, est.attn_w.reshape(-1)) / np.sqrt(float(emb_dim))
        scores = scores.masked_fill(~valid_mask, -1e9)
        u = F.softmax(scores, dim=0)

    # Tìm trọng số quần thể v_pop (D + d,)
    v_pop = None
    for attr in ("v_pop", "v", "right_weight"):
        if hasattr(est, attr):
            cand = getattr(est, attr)
            if isinstance(cand, torch.Tensor):
                v_pop = cand[:, 1] - cand[:, 0] if (cand.ndim == 2 and cand.shape[1] == 2) else cand.reshape(-1)
                break
            if isinstance(cand, torch.nn.Linear):
                w = cand.weight
                v_pop = (w[1] - w[0]) if w.shape[0] == 2 else w.reshape(-1)
                break

    if u is None or v_pop is None or v_pop.numel() != emb_dim + bsc.shape[1]:
        return None

    # Tìm nhánh cá nhân hóa delta_v và van gamma nếu là AdaptivePersonalizedLTR
    delta_v = torch.zeros_like(v_pop)
    gamma_val = 0.0
    if bch is not None and bnv is not None and hasattr(est, "compute_personalization"):
        dv, g = est.compute_personalization(bnv, bch)
        delta_v = dv[0].reshape(-1)
        gamma_val = float(g[0].item())
    elif bch is not None and bnv is not None and hasattr(est, "forward"):
        # Thử lấy gamma / delta_v nếu forward trả về dict
        raw_out = _forward_raw(est, bx, bsc, bt, bnv, bch)
        if isinstance(raw_out, dict):
            if "delta_v" in raw_out and "gamma" in raw_out:
                delta_v = raw_out["delta_v"][0].reshape(-1)
                gamma_val = float(raw_out["gamma"][0].item())

    v_pop_code, v_pop_lab = v_pop[:emb_dim], v_pop[emb_dim:]
    v_pers_code = gamma_val * delta_v[:emb_dim]
    v_pers_lab = gamma_val * delta_v[emb_dim:]

    # Đóng góp cộng tính chính xác cho từng vị trí mã ICD
    phi_pop_pos = (u * torch.matmul(x_tilde, v_pop_code)).detach().cpu().numpy()
    phi_pers_pos = (u * torch.matmul(x_tilde, v_pers_code)).detach().cpu().numpy()

    icd_pop, icd_pers = {}, {}
    codes_np = codes.detach().cpu().numpy()
    valid_np = valid_mask.detach().cpu().numpy()
    for pos, is_valid in enumerate(valid_np):
        if not is_valid:
            continue
        c_id = int(codes_np[pos])
        icd_pop[c_id] = icd_pop.get(c_id, 0.0) + float(phi_pop_pos[pos])
        icd_pers[c_id] = icd_pers.get(c_id, 0.0) + float(phi_pers_pos[pos])

    lab_vec = bsc[0]
    lab_pop = (lab_vec * v_pop_lab).detach().cpu().numpy()
    lab_pers = (lab_vec * v_pers_lab).detach().cpu().numpy()

    return {
        "icd_pop": icd_pop,
        "icd_pers": icd_pers,
        "lab_pop": lab_pop,
        "lab_pers": lab_pers,
        "gamma": gamma_val,
    }


@torch.no_grad()
def compute_dual_stream_attribution(
    model,
    X_indices,
    lab_feats,
    time_feats,
    num_visits=None,
    c_hist=None,
    lab_names=None,
    pad_idx=None,
):
    """
    Tính phân rã XAI cho từng lượt khám:
      - icd_pop:   {code_id: đóng góp tập thể}
      - icd_pers:  {code_id: độ lệch cá nhân}
      - icd_total: {code_id: phi_pop + phi_pers}
      - lab_pop / lab_pers / lab_total: {lab_name: đóng góp}
      - gamma: độ mở van cá nhân hóa (nếu có)
      - mode: 'exact_dual_stream' hoặc 'marginal_logit_fallback'
    """
    est = _unwrap_model(model)
    est.eval()
    device = next(est.parameters()).device

    pad_val = _detect_pad_idx(X_indices, pad_idx)
    if lab_names is None:
        lab_names = DEFAULT_LAB_NAMES[: lab_feats.shape[1]]

    n = len(X_indices)
    probs_out = np.zeros(n, dtype=np.float32)
    attributions = []
    warned_fallback = False

    for i in range(n):
        bx = torch.from_numpy(np.asarray(X_indices[i : i + 1])).long().to(device)
        bsc = torch.from_numpy(np.asarray(lab_feats[i : i + 1])).float().to(device)
        bt = torch.from_numpy(np.asarray(time_feats[i : i + 1])).float().to(device)
        bnv = (
            torch.from_numpy(np.asarray(num_visits[i : i + 1])).float().to(device)
            if num_visits is not None
            else None
        )
        bch = (
            torch.from_numpy(np.asarray(c_hist[i : i + 1])).float().to(device)
            if c_hist is not None
            else None
        )

        raw_out = _forward_raw(est, bx, bsc, bt, bnv, bch)
        base_logit, base_prob = _extract_logits_and_probs(raw_out)
        probs_out[i] = float(base_prob[0].item())

        exact_res = _try_exact_dual_stream_single(est, bx, bsc, bt, bnv, bch, pad_val)

        if exact_res is not None:
            icd_pop = exact_res["icd_pop"]
            icd_pers = exact_res["icd_pers"]
            icd_total = {c: icd_pop[c] + icd_pers.get(c, 0.0) for c in icd_pop}
            lab_pop = {name: float(val) for name, val in zip(lab_names, exact_res["lab_pop"])}
            lab_pers = {name: float(val) for name, val in zip(lab_names, exact_res["lab_pers"])}
            lab_total = {name: lab_pop[name] + lab_pers[name] for name in lab_names}
            attributions.append({
                "prob": probs_out[i],
                "gamma": float(exact_res.get("gamma", 0.0)),
                "icd_pop": icd_pop,
                "icd_pers": icd_pers,
                "icd_total": icd_total,
                "lab_pop": lab_pop,
                "lab_pers": lab_pers,
                "lab_total": lab_total,
                "mode": "exact_dual_stream",
            })
        else:
            # Fallback chuẩn cho mô hình gốc / mô hình chưa lộ rõ tên tham số nội bộ:
            # đo hiệu ứng biên chính xác theo độ lệch logit khi ẩn từng thực thể.
            if not warned_fallback:
                print(
                    "[XAI Info] Su dung che do Leave-One-Out Logit cho mo hinh nay "
                    "(khong tim thay tach nhanh v_pop/delta_v truc tiep)."
                )
                warned_fallback = True

            codes_i = X_indices[i]
            unique_codes = list(dict.fromkeys(int(c) for c in codes_i if c != pad_val))
            icd_total, icd_pop, icd_pers = {}, {}, {}

            for c in unique_codes:
                mod_x = codes_i.copy()
                mod_x[mod_x == c] = pad_val
                bx_m = torch.from_numpy(mod_x[None, :]).long().to(device)
                m_logit, _ = _extract_logits_and_probs(_forward_raw(est, bx_m, bsc, bt, bnv, bch))
                eff = float((base_logit[0] - m_logit[0]).item())
                icd_total[c] = eff
                icd_pop[c] = eff
                icd_pers[c] = 0.0

            lab_total, lab_pop, lab_pers = {}, {}, {}
            for l_idx, name in enumerate(lab_names):
                mod_sc = lab_feats[i].copy()
                mod_sc[l_idx] = 0.0
                bsc_m = torch.from_numpy(mod_sc[None, :]).float().to(device)
                m_logit, _ = _extract_logits_and_probs(_forward_raw(est, bx, bsc_m, bt, bnv, bch))
                eff = float((base_logit[0] - m_logit[0]).item())
                lab_total[name] = eff
                lab_pop[name] = eff
                lab_pers[name] = 0.0

            attributions.append({
                "prob": probs_out[i],
                "gamma": 0.0,
                "icd_pop": icd_pop,
                "icd_pers": icd_pers,
                "icd_total": icd_total,
                "lab_pop": lab_pop,
                "lab_pers": lab_pers,
                "lab_total": lab_total,
                "mode": "marginal_logit_fallback",
            })

    return probs_out, attributions


def evaluate_faithfulness_benchmark(
    model,
    X_indices,
    lab_feats,
    time_feats,
    labels,
    num_visits=None,
    c_hist=None,
    top_ks=(1, 3, 5),
    eval_mode="positive",
    max_samples=200,
    n_random_runs=3,
    pad_idx=None,
    seed=1995,
):
    """
    Đánh giá định lượng độ trung thực XAI trên nhóm ca suy tim dương tính hoặc nguy cơ cao:
      - Deletion Drop (Comprehensiveness): xóa Top-k mã -> xác suất tụt càng mạnh càng tốt.
      - Insertion Sufficiency Gap: chỉ giữ Top-k mã -> chênh lệch (orig - ins) càng nhỏ càng tốt.
      - Random Deletion Drop: xóa ngẫu nhiên k mã để làm đường đối chứng.
    """
    pad_val = _detect_pad_idx(X_indices, pad_idx)
    all_probs = predict_probs_batch(model, X_indices, lab_feats, time_feats, num_visits, c_hist)

    labels_np = np.asarray(labels)
    if eval_mode == "positive":
        cand_idx = np.where(labels_np == 1)[0]
        # Ưu tiên các ca dương tính có dự đoán rủi ro cao nhất
        order = np.argsort(-all_probs[cand_idx])
        sel_idx = cand_idx[order[:max_samples]]
    else:
        sel_idx = np.argsort(-all_probs)[:max_samples]

    X_sub = X_indices[sel_idx]
    SC_sub = lab_feats[sel_idx]
    T_sub = time_feats[sel_idx]
    NV_sub = num_visits[sel_idx] if num_visits is not None else None
    CH_sub = c_hist[sel_idx] if c_hist is not None else None

    orig_probs, attrs = compute_dual_stream_attribution(
        model, X_sub, SC_sub, T_sub, NV_sub, CH_sub, pad_idx=pad_val
    )

    rng = np.random.default_rng(seed)
    results = {"Evaluated_Samples": int(len(sel_idx)), "Mean_Orig_Risk": float(np.mean(orig_probs))}

    for k in top_ks:
        X_del = X_sub.copy()
        X_ins = np.full_like(X_sub, pad_val)

        for i in range(len(sel_idx)):
            attr_dict = attrs[i]["icd_total"]
            if not attr_dict:
                continue
            sorted_codes = sorted(attr_dict.keys(), key=lambda c: attr_dict[c], reverse=True)
            top_k_codes = sorted_codes[: min(k, len(sorted_codes))]

            # Deletion: ẩn Top-k mã quan trọng nhất
            mask_top = np.isin(X_sub[i], top_k_codes)
            X_del[i, mask_top] = pad_val

            # Insertion: chỉ giữ lại Top-k mã quan trọng nhất
            X_ins[i, mask_top] = X_sub[i, mask_top]

        del_probs = predict_probs_batch(model, X_del, SC_sub, T_sub, NV_sub, CH_sub)
        ins_probs = predict_probs_batch(model, X_ins, SC_sub, T_sub, NV_sub, CH_sub)

        # Random Deletion Baseline (trung bình qua n_random_runs lần rút ngẫu nhiên)
        rand_drops = []
        for _ in range(n_random_runs):
            X_rand = X_sub.copy()
            for i in range(len(sel_idx)):
                valid_unique = list(dict.fromkeys(int(c) for c in X_sub[i] if c != pad_val))
                if not valid_unique:
                    continue
                chosen = rng.choice(valid_unique, size=min(k, len(valid_unique)), replace=False)
                X_rand[i, np.isin(X_sub[i], chosen)] = pad_val
            rand_probs = predict_probs_batch(model, X_rand, SC_sub, T_sub, NV_sub, CH_sub)
            rand_drops.append(np.mean(orig_probs - rand_probs))

        del_drop = float(np.mean(orig_probs - del_probs))
        rand_drop = float(np.mean(rand_drops))
        suff_gap = float(np.mean(orig_probs - ins_probs))

        results[f"Deletion_Drop_Top{k}"] = del_drop
        results[f"Random_Drop_Top{k}"] = rand_drop
        results[f"Deletion_Gain_vs_Rand_Top{k}"] = del_drop - rand_drop
        results[f"Insertion_Prob_Top{k}"] = float(np.mean(ins_probs))
        results[f"Sufficiency_Gap_Top{k}"] = suff_gap

    return results


def evaluate_and_plot_shap_comparison(
    model,
    X_indices,
    lab_feats,
    time_feats,
    labels,
    num_visits=None,
    c_hist=None,
    idx_to_icd=None,
    lab_names=None,
    n_cases=30,
    nsamples=200,
    out_dir="results_xai",
    pad_idx=None,
    seed=1995,
):
    """
    Chạy Entity-Level KernelSHAP (bật/tắt trực tiếp từng mã ICD & chỉ số lâm sàng)
    để đối chứng với XAI nội tại về:
      1) Tương quan hạng Spearman (rho)
      2) Độ trùng khớp Top-5 mã quan trọng nhất (Top-5 Overlap)
      3) Thời gian giải thích (ms/bệnh nhân vs. giây/bệnh nhân)
      4) Xuất biểu đồ so sánh trực quan (Dual-Stream vs. SHAP) cho ca suy tim điển hình.
    """
    try:
        import shap
    except ImportError:
        print("[SHAP] Chua cai thu vien shap. Chay lenh: pip install shap")
        return None

    os.makedirs(out_dir, exist_ok=True)
    pad_val = _detect_pad_idx(X_indices, pad_idx)
    if lab_names is None:
        lab_names = DEFAULT_LAB_NAMES[: lab_feats.shape[1]]

    all_probs = predict_probs_batch(model, X_indices, lab_feats, time_feats, num_visits, c_hist)
    pos_idx = np.where(np.asarray(labels) == 1)[0]
    sel_idx = pos_idx[np.argsort(-all_probs[pos_idx])[:n_cases]]

    # Đo thời gian XAI nội tại
    t0_int = time.perf_counter()
    _, attrs = compute_dual_stream_attribution(
        model,
        X_indices[sel_idx],
        lab_feats[sel_idx],
        time_feats[sel_idx],
        num_visits[sel_idx] if num_visits is not None else None,
        c_hist[sel_idx] if c_hist is not None else None,
        lab_names=lab_names,
        pad_idx=pad_val,
    )
    intrinsic_ms_per_case = (time.perf_counter() - t0_int) * 1000.0 / max(1, len(sel_idx))

    spearman_list, top5_list = [], []
    shap_records = []
    t0_shap = time.perf_counter()

    for local_i, global_i in enumerate(sel_idx):
        codes_i = X_indices[global_i]
        active_codes = list(dict.fromkeys(int(c) for c in codes_i if c != pad_val))
        n_icd = len(active_codes)
        n_lab = len(lab_names)
        n_ent = n_icd + n_lab
        if n_icd < 2:
            continue

        sc_i = lab_feats[global_i]
        t_i = time_feats[global_i]
        nv_i = num_visits[global_i] if num_visits is not None else None
        ch_i = c_hist[global_i] if c_hist is not None else None

        def predict_mask(mask_matrix):
            mask_matrix = np.atleast_2d(mask_matrix)
            B = mask_matrix.shape[0]
            X_b = np.repeat(codes_i[None, :], B, axis=0)
            SC_b = np.repeat(sc_i[None, :], B, axis=0)
            T_b = np.full(B, t_i, dtype=np.float32)
            NV_b = np.full(B, nv_i, dtype=np.float32) if nv_i is not None else None
            CH_b = np.repeat(ch_i[None, :], B, axis=0) if ch_i is not None else None

            for b in range(B):
                off_codes = [active_codes[j] for j in range(n_icd) if mask_matrix[b, j] < 0.5]
                if off_codes:
                    X_b[b, np.isin(X_b[b], off_codes)] = pad_val
                for l in range(n_lab):
                    if mask_matrix[b, n_icd + l] < 0.5:
                        SC_b[b, l] = 0.0

            return predict_probs_batch(model, X_b, SC_b, T_b, NV_b, CH_b, batch_size=256)

        np.random.seed(seed + local_i)
        explainer = shap.KernelExplainer(predict_mask, np.zeros((1, n_ent)))
        sv = explainer.shap_values(np.ones((1, n_ent)), nsamples=nsamples, silent=True)
        sv = np.asarray(sv).reshape(-1)

        sv_icd = sv[:n_icd]
        sv_lab = sv[n_icd:]
        attr_i = attrs[local_i]
        int_icd = np.array([attr_i["icd_total"].get(c, 0.0) for c in active_codes], dtype=np.float32)

        if n_icd >= 3 and np.std(sv_icd) > 1e-12 and np.std(int_icd) > 1e-12:
            rho, _ = spearmanr(int_icd, sv_icd)
            if np.isfinite(rho):
                spearman_list.append(float(rho))

        k_ov = min(5, n_icd)
        top_int = set(np.argsort(-int_icd)[:k_ov])
        top_shp = set(np.argsort(-sv_icd)[:k_ov])
        top5_list.append(len(top_int & top_shp) / float(k_ov))

        shap_records.append({
            "global_idx": int(global_i),
            "prob": float(attr_i["prob"]),
            "gamma": float(attr_i["gamma"]),
            "active_codes": active_codes,
            "sv_icd": sv_icd,
            "sv_lab": sv_lab,
            "attr": attr_i,
        })

    shap_ms_per_case = (time.perf_counter() - t0_shap) * 1000.0 / max(1, len(shap_records))

    # Vẽ biểu đồ Case Study so sánh Dual-Stream vs. SHAP cho ca điển hình đầu tiên
    fig_path = None
    if shap_records:
        case = shap_records[0]
        fig_path = os.path.join(out_dir, "dual_stream_vs_shap_case.png")
        _plot_case_comparison(case, idx_to_icd, lab_names, fig_path)

    summary = {
        "Cases_Evaluated": len(shap_records),
        "Spearman_Rho_Mean": float(np.mean(spearman_list)) if spearman_list else np.nan,
        "Spearman_Rho_Std": float(np.std(spearman_list)) if spearman_list else np.nan,
        "Top5_Overlap_Mean": float(np.mean(top5_list)) if top5_list else np.nan,
        "Intrinsic_Time_ms": float(intrinsic_ms_per_case),
        "KernelSHAP_Time_ms": float(shap_ms_per_case),
        "Speedup_Factor": float(shap_ms_per_case / max(1e-6, intrinsic_ms_per_case)),
        "Figure_Path": fig_path,
    }
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, "shap_vs_intrinsic_summary.csv"), index=False)
    return summary


def _plot_case_comparison(case, idx_to_icd, lab_names, save_path, top_n=10):
    """Vẽ cặp biểu đồ ngang so sánh Dual-Stream XAI (trái) và Entity-Level SHAP (phải)."""
    attr = case["attr"]
    rows = []

    for j, c_id in enumerate(case["active_codes"]):
        label = f"ICD:{idx_to_icd[c_id]}" if (idx_to_icd and c_id in idx_to_icd) else f"ICD_{c_id}"
        rows.append({
            "entity": label,
            "pop": attr["icd_pop"].get(c_id, 0.0),
            "pers": attr["icd_pers"].get(c_id, 0.0),
            "total": attr["icd_total"].get(c_id, 0.0),
            "shap": float(case["sv_icd"][j]),
        })

    for l, name in enumerate(lab_names):
        rows.append({
            "entity": f"Lab:{name}",
            "pop": attr["lab_pop"].get(name, 0.0),
            "pers": attr["lab_pers"].get(name, 0.0),
            "total": attr["lab_total"].get(name, 0.0),
            "shap": float(case["sv_lab"][l]),
        })

    df = pd.DataFrame(rows)
    df["abs_total"] = df["total"].abs()
    df = df.sort_values("abs_total", ascending=False).head(top_n).iloc[::-1]

    y_pos = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)

    # Trái: Phân rã 2 luồng nội tại (Tập thể vs. Cá nhân)
    ax0 = axes[0]
    h = 0.38
    ax0.barh(y_pos + h / 2, df["pop"], height=h, color="#2B6CB0", label="Collective Risk (φ_pop)")
    ax0.barh(y_pos - h / 2, df["pers"], height=h, color="#DD6B20", label="Personalized Dev. (φ_pers)")
    ax0.axvline(0.0, color="#4A5568", lw=0.9)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(df["entity"], fontsize=9.5)
    ax0.set_xlabel("Logit Contribution")
    ax0.set_title(
        f"Intrinsic Dual-Stream XAI\n(HF Risk = {case['prob']:.3f}, Gate γ = {case['gamma']:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    ax0.legend(loc="lower right", fontsize=8.5)
    ax0.grid(axis="x", linestyle="--", alpha=0.35)

    # Phải: Đối chứng độc lập Entity-Level KernelSHAP
    ax1 = axes[1]
    colors = ["#E53E3E" if v >= 0 else "#3182CE" for v in df["shap"]]
    ax1.barh(y_pos, df["shap"], height=0.58, color=colors)
    ax1.axvline(0.0, color="#4A5568", lw=0.9)
    ax1.set_xlabel("SHAP Value (Δ Probability)")
    ax1.set_title("Post-hoc Entity-Level KernelSHAP\n(Independent Verification)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)