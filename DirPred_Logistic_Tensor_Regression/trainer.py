import os
import sys
import copy
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
import torch.optim as optim
import torch.utils.data
import torch.nn.functional as F
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn import preprocessing

try:
    import utils
    from load_data import *
except ImportError:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for search_dir in (
        project_root,
        os.path.join(project_root, 'Standard_Logistic_Tensor_Regression'),
        os.path.join(project_root, 'Personalized_Logistic_Tensor_Regression'),
    ):
        if os.path.exists(os.path.join(search_dir, 'utils.py')) or os.path.exists(os.path.join(search_dir, 'load_data.py')):
            if search_dir not in sys.path:
                sys.path.insert(0, search_dir)
            break
    import utils
    from load_data import *

dtype = torch.float32
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def build_dataset_loader(features, scalers, times, labels=None, batch_size=64, infinite=False):
    if np.issubdtype(features.dtype, np.integer):
        tensor_features = torch.from_numpy(features).long()
    else:
        tensor_features = torch.from_numpy(features).float()
    tensor_scalers = torch.from_numpy(scalers).float()
    tensor_time = torch.from_numpy(times).float()

    if labels is not None:
        tensor_labels = torch.from_numpy(labels.astype(np.int64))
        dataset = torch.utils.data.TensorDataset(
            tensor_features.to(device),
            tensor_scalers.to(device),
            tensor_time.to(device),
            tensor_labels.to(device)
        )
    else:
        dataset = torch.utils.data.TensorDataset(
            tensor_features.to(device),
            tensor_scalers.to(device),
            tensor_time.to(device)
        )

    if infinite:
        data_loader = utils.repeater(
            torch.utils.data.DataLoader(dataset, int(batch_size), shuffle=True, drop_last=True)
        )
    else:
        data_loader = torch.utils.data.DataLoader(dataset, int(batch_size), shuffle=False)

    return features, data_loader

def stick_breaking_kuma(a, b, training=True):
    if training:
        u = torch.rand_like(a).clamp(min=1e-6, max=1.0 - 1e-6)
        o = torch.pow(1.0 - torch.pow(u, 1.0 / (b + 1e-6)), 1.0 / (a + 1e-6))
    else:
        log_beta = (
            torch.lgamma(1.0 + 1.0 / (a + 1e-6))
            + torch.lgamma(b + 1e-6)
            - torch.lgamma(1.0 + 1.0 / (a + 1e-6) + b + 1e-6)
        )
        o = (b * torch.exp(log_beta)).clamp(min=1e-6, max=1.0 - 1e-6)

    o_trunc = o.clone()
    o_trunc[:, -1] = 1.0

    one_minus_o = 1.0 - o_trunc[:, :-1]
    cum_prod = torch.cumprod(one_minus_o, dim=1)
    prefix = torch.cat([torch.ones((a.shape[0], 1), device=a.device), cum_prod], dim=1)
    pi = o_trunc * prefix
    return pi, o

def kl_kuma_beta(a, b, beta_prior, n_terms=10):
    euler_gamma = 0.5772156649
    a = a.clamp(min=1e-3, max=50.0)
    b = b.clamp(min=1e-3, max=50.0)
    beta_p = beta_prior.clamp(min=1e-3, max=50.0)

    term1 = ((a - 1.0) / a) * (-euler_gamma - torch.digamma(b) - 1.0 / b)
    term2 = (
        torch.log(a * b + 1e-8)
        + torch.lgamma(torch.tensor(1.0, device=a.device))
        + torch.lgamma(beta_p)
        - torch.lgamma(1.0 + beta_p)
    )
    term3 = -(b - 1.0) / b

    taylor_sum = torch.zeros_like(a)
    for m in range(1, n_terms + 1):
        log_B = torch.lgamma(m / a) + torch.lgamma(b) - torch.lgamma(m / a + b)
        taylor_sum = taylor_sum + (1.0 / (m + a * b)) * torch.exp(log_B)

    term4 = (beta_p - 1.0) * b * taylor_sum
    kl = term1 + term2 + term3 + term4
    return torch.mean(torch.sum(kl[:, :-1], dim=1))

class DirPred_Net(nn.Module):
    def __init__(self, n_classes=2, code_dim=100, scaler_dim=4, k_trunc=30, embeddings=None):
        super(DirPred_Net, self).__init__()
        self.n_classes = n_classes
        self.code_dim = code_dim
        self.scaler_dim = scaler_dim
        self.total_dim = code_dim + scaler_dim
        self.k_trunc = k_trunc
        self.model_type = 'dirltr'

        if embeddings is not None:
            emb_t = F.normalize(torch.as_tensor(embeddings, dtype=torch.float32), p=2, dim=1)
            self.register_buffer('embeddings', emb_t)
        else:
            self.embeddings = None

        self.dim_weight = Parameter(torch.Tensor(self.code_dim, 1))
        self.pe_scale = Parameter(torch.tensor(0.05))

        self.f2_a = nn.Linear(self.total_dim, self.k_trunc)
        self.f3_b = nn.Linear(self.total_dim, self.k_trunc)
        self.f4_prior = nn.Linear(self.total_dim, self.k_trunc)

        self.cluster_centers = Parameter(torch.Tensor(self.k_trunc, self.total_dim))
        self.w = Parameter(torch.Tensor(self.total_dim, n_classes))
        self.b = Parameter(torch.zeros(n_classes))

    def forward(self, x, x_scaler=None, x_time=None):
        if self.embeddings is None:
            raise ValueError('DirPred_Net requires embeddings to be set during initialization.')

        mask = (x >= 0).float()
        deg = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        idx = x.clamp(min=0).long()
        E_batch = self.embeddings[idx]

        alpha = torch.permute(E_batch.matmul(self.dim_weight), (0, 2, 1))
        alpha = torch.tanh(alpha) * mask.unsqueeze(1)
        x_rep = torch.bmm(alpha, E_batch).squeeze(1) / deg

        if x_scaler is not None:
            v_i = torch.cat([x_rep, x_scaler], dim=-1)
        else:
            v_i = x_rep
            
        if x_time is not None:
            v_i = v_i + self.pe_scale * utils.positional_encoding(x_time, v_i.shape[1], n=10000)

        a_kuma = F.softplus(self.f2_a(v_i)) + 0.1
        b_kuma = F.softplus(self.f3_b(v_i)) + 0.1
        beta_prior = F.softplus(self.f4_prior(v_i.detach())) + 5.0 # Nồng độ beta lớn ép sinh cụm

        pi_cluster, _ = stick_breaking_kuma(a_kuma, b_kuma, training=self.training)
        z_cluster = torch.matmul(pi_cluster, self.cluster_centers)

        fused_state = 0.5 * v_i + 0.5 * z_cluster
        out = torch.matmul(fused_state, self.w) + self.b

        w_diff = self.w[:self.code_dim, 1] - self.w[:self.code_dim, 0]
        beta = E_batch.matmul(w_diff) * mask
        
        self.importance = alpha
        
        # Trả về thêm v_i và z_cluster để tính hàm Reconstruction Loss
        return out, alpha, beta, pi_cluster, a_kuma, b_kuma, beta_prior, v_i, z_cluster

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.dim_weight.data)
        nn.init.xavier_uniform_(self.cluster_centers.data)
        nn.init.xavier_uniform_(self.w.data)
        nn.init.zeros_(self.b.data)
        nn.init.constant_(self.pe_scale.data, 0.05)
        nn.init.xavier_uniform_(self.f2_a.weight)
        nn.init.zeros_(self.f2_a.bias)
        nn.init.xavier_uniform_(self.f3_b.weight)
        nn.init.zeros_(self.f3_b.bias)
        nn.init.xavier_uniform_(self.f4_prior.weight)
        nn.init.zeros_(self.f4_prior.bias)

class DirPred_LTR(BaseEstimator, ClassifierMixin):
    def __init__(self,
                 n_classes=2,
                 batch_size=128,
                 weighted_loss=[1.0, 10.0],
                 split_method='patient_wise',
                 report_freq=300,
                 patience_step=500,
                 max_steps=3000,
                 learning_rate=0.003,
                 regu_l1=0.01,
                 kl_weight=0.005,
                 regu_align=0.05,
                 random_state=1995,
                 embeddings=None):
        self.n_classes = n_classes
        self.batch_size = batch_size
        self.weighted_loss = weighted_loss
        self.split_method = split_method
        self.report_freq = report_freq
        self.patience_step = patience_step
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.regu_l1 = regu_l1
        self.kl_weight = kl_weight
        self.regu_align = regu_align
        self.random_state = random_state
        self.embeddings = embeddings
        self.loss_records = []

    def fit(self, X_train, X_scaler, X_time, y_train):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        if self.embeddings is None:
            emb, _, _ = read_embeddings_and_names('../data_temp')
            self.embeddings = emb

        code_dim = self.embeddings.shape[1] if self.embeddings is not None else 100
        scaler_dim = X_scaler.shape[1]

        _, train_loader = build_dataset_loader(X_train, X_scaler, X_time, y_train, self.batch_size, infinite=True)
        _, train_loader_for_eval = build_dataset_loader(X_train, X_scaler, X_time, y_train, 512, infinite=False)

        net = DirPred_Net(n_classes=self.n_classes, code_dim=code_dim, scaler_dim=scaler_dim, embeddings=self.embeddings)
        net.reset_parameters()
        net.to(device)
        
        if self.weighted_loss is not None:
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(self.weighted_loss, dtype=dtype, device=device))
        else:
            criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(net.parameters(), lr=self.learning_rate)

        self.loss_records = []
        for global_step, (inputs, scaler, time_val, labels) in enumerate(train_loader, 0):
            labels = labels.type(torch.long)
            optimizer.zero_grad()
            
            # Step decay
            if (global_step + 1) % 500 == 0:
                for g in optimizer.param_groups:
                    g['lr'] *= 0.7
                    
            # Nhận thêm v_i và z_cluster để ép mô hình học
            out, alpha, beta, pi_cluster, a_kuma, b_kuma, beta_prior, v_i, z_cluster = net(inputs, scaler, time_val)
            
            cross_entropy = criterion(out, labels)
            l1_loss = torch.mean(torch.abs(alpha))
            kl_loss = kl_kuma_beta(a_kuma, b_kuma, beta_prior)
            align_loss = torch.mean(torch.log(1 + torch.exp(-torch.multiply(torch.squeeze(alpha, dim=1), beta))))
            
            # Reconstruction Loss: Tâm cụm phải mô phỏng lại đặc trưng gốc của bệnh nhân
            recon_loss = F.mse_loss(z_cluster, v_i.detach())

            # Cải tiến hàm Loss tổng cho dữ liệu siêu thưa thớt
            loss = cross_entropy + self.regu_l1 * l1_loss + self.kl_weight * kl_loss + self.regu_align * align_loss + 2.0 * recon_loss

            loss.backward()
            optimizer.step()
            self.loss_records.append(float(loss.detach().cpu().item()))

            if (global_step + 1) % self.report_freq == 0:
                _, _, _, _, f1_train, auc_train, aucpr_train, _, _ = self._model_testing(net, train_loader_for_eval)
                print(f'Step {global_step + 1}, Total Loss: {loss.item():.3f} (CE: {cross_entropy.item():.3f}, Recon: {recon_loss.item():.3f}), '
                      f'Train AUC: {auc_train:.3f}, Train AUPRC: {aucpr_train:.3f}, Train F1: {f1_train:.3f}')
                      
            if global_step >= self.max_steps - 1:
                break

        self.estimator = net
        self.classes_ = unique_labels(y_train)
        return self

    def predict(self, X, scaler, time_val):
        check_is_fitted(self)
        probs, _ = self.predict_proba(X, scaler, time_val)
        return np.argmax(probs, axis=1)

    def predict_proba(self, X, scaler, time_val):
        check_is_fitted(self)
        _, test_loader = build_dataset_loader(X, scaler, time_val, batch_size=512, infinite=False)
        prob_list = []
        weight_list = []
        pi_list = []
        self.estimator.eval()
        with torch.no_grad():
            for inputs, sc, tm in test_loader:
                out, alpha, _, pi_cluster, _, _, _, _, _ = self.estimator(inputs, sc, tm)
                prob = F.softmax(out, dim=1)
                prob_list.append(prob.cpu().numpy())
                weight_list.append(alpha.squeeze(1).cpu().numpy())
                pi_list.append(pi_cluster.cpu().numpy())

        prob_list = np.concatenate(prob_list, axis=0)
        weight_list = np.concatenate(weight_list, axis=0) if weight_list else np.empty((0,))
        self.last_pi = np.concatenate(pi_list, axis=0) if pi_list else np.empty((0,))
        weight_list = np.round(weight_list, 4)
        return prob_list, weight_list

    def _model_testing(self, net, test_loader):
        pred_list, label_list, prob_list = [], [], []
        net.eval()
        with torch.no_grad():
            for inputs, scaler, time_val, labels in test_loader:
                labels = labels.type(torch.long)
                # Bỏ qua 2 biến trả về cuối cùng khi test
                out, _, _, _, _, _, _, _, _ = net(inputs, scaler, time_val)
                prob = F.softmax(out, dim=1)
                pred = torch.argmax(out, dim=1)
                
                pred_list.append(pred.cpu())
                label_list.append(labels.cpu())
                prob_list.append(prob.cpu())
        net.train()

        pred = torch.cat(pred_list, dim=0).numpy()
        labels = torch.cat(label_list, dim=0).numpy()
        probs = torch.cat(prob_list, dim=0).numpy()

        acc = np.sum(pred == labels) / len(labels)
        sen = np.sum(pred[labels == 1]) / max(1, np.sum(labels))
        spe = np.sum(1 - pred[labels == 0]) / max(1, np.sum(1 - labels))
        pre = np.sum(pred[labels == 1]) / (np.sum(pred) + 1e-8)
        f1 = sklearn.metrics.f1_score(labels, pred, zero_division=0)
        fpr, tpr, _ = sklearn.metrics.roc_curve(labels, probs[:, 1], pos_label=1)
        auc = sklearn.metrics.auc(fpr, tpr)
        aucpr = sklearn.metrics.average_precision_score(labels, probs[:, 1])
        return acc, sen, spe, pre, f1, auc, aucpr, probs, labels

if __name__ == '__main__':
    dataset = load_data_main('attention', time_unit='days', embeddings_root='../data_temp')
    main_features = dataset['main_features']
    embeddings = dataset['embeddings']
    labels = dataset['labels']
    patient_ID = dataset['patient_ID']
    lab_features = dataset['lab_features']
    time_elapse = dataset['time_elapse']

    ss_train_test = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=1995)
    X_train, X_scaler, X_elapse, y_train, pat, X_test, X_scaler_test, X_elapse_test, y_test, _ = utils.split_dataset(
        ss_train_test, main_features, lab_features, time_elapse, labels, patient_ID, 'patient_wise', index=0
    )

    lab_scaler = preprocessing.StandardScaler().fit(X_scaler)
    X_scaler = lab_scaler.transform(X_scaler)
    X_scaler_test = lab_scaler.transform(X_scaler_test)

    # Use log1p instead of StandardScaler for time to preserve positive domain for Positional Encoding
    X_elapse = np.log1p(X_elapse)
    X_elapse_test = np.log1p(X_elapse_test)

    print("\n================ Training DirLTR_MIMIC ================")
    classifier = DirPred_LTR(
        n_classes=2,
        batch_size=128,
        weighted_loss=[1.0, 20.0],
        max_steps=3000,
        report_freq=300,
        learning_rate=0.003,
        regu_l1=0.01,
        kl_weight=0.005,
        regu_align=0.05,
        embeddings=embeddings
    )
    classifier.fit(X_train, X_scaler, X_elapse, y_train)
    
    # 1. Lấy xác suất dự đoán thô
    probs_train, _ = classifier.predict_proba(X_train, X_scaler, X_elapse)
    probs_test, _ = classifier.predict_proba(X_test, X_scaler_test, X_elapse_test)
    
    # 2. Threshold Tuning: Tìm ngưỡng tối ưu F1 trên tập Train
    precision_p, recall_p, thresholds = sklearn.metrics.precision_recall_curve(y_train, probs_train[:, 1])
    f1_scores = 2 * precision_p * recall_p / (precision_p + recall_p + 1e-8)
    best_thresh = thresholds[np.argmax(f1_scores[:-1])] if len(thresholds) > 0 else 0.5
    print(f"\n[Tuning] Ngưỡng xác suất cắt tối ưu tìm được trên tập Train: {best_thresh:.4f}")
    
    # 3. Đánh giá lại trên Test bằng ngưỡng tối ưu
    pred_test = (probs_test[:, 1] >= best_thresh).astype(int)
    acc = sklearn.metrics.accuracy_score(y_test, pred_test)
    recall = sklearn.metrics.recall_score(y_test, pred_test)
    precision = sklearn.metrics.precision_score(y_test, pred_test, zero_division=0)
    f1 = sklearn.metrics.f1_score(y_test, pred_test, zero_division=0)
    auc = sklearn.metrics.roc_auc_score(y_test, probs_test[:, 1])
    aucpr = sklearn.metrics.average_precision_score(y_test, probs_test[:, 1])
    
    print(f"\n# ============== Test Metrics (DirLTR - Threshold {best_thresh:.4f}) ==============#")
    print(f"Accuracy: {acc:.4f}, Recall: {recall:.4f}, Precision: {precision:.4f}")
    print(f"F1-Score: {f1:.4f}, AUC: {auc:.4f}, AUPRC: {aucpr:.4f}")
    
    # 4. Kiểm tra số Cụm (Phenogroups) tự sinh
    pi_all = classifier.last_pi
    assigned_clusters = np.argmax(pi_all, axis=1)
    unique_clusters, counts = np.unique(assigned_clusters, return_counts=True)
    
    print(f"\n# ============== Discovery of Phenogroups (Test Set, N={len(X_test)}) ==============#")
    print(f"Model discovered {len(unique_clusters)} active clinical phenogroups out of K_max=30 limit:")
    for c_id, cnt in zip(unique_clusters, counts):
        print(f" - Cluster {c_id}: {cnt} visits ({cnt / len(assigned_clusters) * 100:.1f}%)")

    # Save
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'train_and_test')
    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, 'model_DirLTR_MIMIC.mdl'), 'wb') as f:
        pickle.dump(classifier, f)