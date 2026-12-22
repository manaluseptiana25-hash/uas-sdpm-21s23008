"""
UAS 21S4104 Sains Data dan Pembelajaran Mesin - Pipeline Inti
Nama : Septiana Manalu
NIM  : 21S23008
Jalur: Digital / Jasa (Prediksi Risiko Churn Pelanggan)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def load_synthetic_demo_data(n_samples=1500):
    """
    Membuat dataset sintetis berlabel jelas untuk uji pipeline.
    Ganti fungsi ini dengan pd.read_csv('dataset_publik.csv') saat demo final.
    """
    tenure = np.random.randint(1, 72, size=n_samples)
    monthly_charge = np.random.normal(65, 20, size=n_samples).clip(15, 150)
    support_tickets = np.random.poisson(1.8, size=n_samples)
    usage_hours = np.random.normal(35, 15, size=n_samples).clip(2, 90)
    contract_monthly = np.random.binomial(1, 0.55, size=n_samples)

    logit = (
        -0.04 * tenure
        + 0.025 * monthly_charge
        + 0.45 * support_tickets
        - 0.02 * usage_hours
        + 1.1 * contract_monthly
        - 1.5
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (np.random.rand(n_samples) < prob).astype(int)

    df = pd.DataFrame({
        'tenure': tenure,
        'monthly_charge': monthly_charge,
        'support_tickets': support_tickets,
        'usage_hours': usage_hours,
        'contract_monthly': contract_monthly,
        'churn': churn
    })
    return df

def manual_neuron_demo(x, w, b, y_true=1, lr=0.1):
    """E5: Demonstrasi komponen neural network secara manual dengan NumPy."""
    z = float(np.dot(w, x) + b)
    a = 1.0 / (1.0 + np.exp(-z))  # sigmoid
    eps = 1e-12
    loss = -(y_true * np.log(a + eps) + (1 - y_true) * np.log(1 - a + eps))
    grad_z = a - y_true
    grad_w = grad_z * x
    grad_b = grad_z
    w_new = w - lr * grad_w
    b_new = b - lr * grad_b
    return {'z': z, 'sigmoid': a, 'bce_loss': loss, 'w_new': w_new, 'b_new': b_new}

def evaluate_model(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'precision': round(precision_score(y_true, y_pred, zero_division=0), 4),
        'recall': round(recall_score(y_true, y_pred, zero_division=0), 4),
        'f1': round(f1_score(y_true, y_pred, zero_division=0), 4),
        'roc_auc': round(roc_auc_score(y_true, y_prob), 4),
        'cm': confusion_matrix(y_true, y_pred).tolist()
    }

def main():
    df = load_synthetic_demo_data()
    print('Shape:', df.shape, '| Churn rate:', round(df['churn'].mean(), 4))

    X = df.drop(columns=['churn'])
    y = df['churn']

    # Split dulu sebelum scaling untuk mencegah data leakage
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 1. Manual NumPy Neuron
    x_sample = X_train_s[0]
    w_init = np.array([0.2, -0.1, 0.3, -0.2, 0.4])
    res_manual = manual_neuron_demo(x_sample, w_init, b=0.05, y_true=int(y_train.iloc[0]), lr=0.1)
    print('[Manual NN]', res_manual)

    # 2. Baseline Model
    baseline = LogisticRegression(C=1.0, random_state=RANDOM_SEED)
    baseline.fit(X_train_s, y_train)
    print('[Baseline LogReg]', evaluate_model(y_val, baseline.predict_proba(X_val_s)[:, 1]))

    # 3. ANN / MLP Standar
    mlp_std = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu',
                            learning_rate_init=1e-3, max_iter=200, random_state=RANDOM_SEED)
    mlp_std.fit(X_train_s, y_train)
    print('[MLP Standar]', evaluate_model(y_val, mlp_std.predict_proba(X_val_s)[:, 1]))

    # 4. Konfigurasi DL Pembanding (L2 + Early Stopping)
    mlp_reg = MLPClassifier(hidden_layer_sizes=(128, 64, 32), activation='relu',
                            alpha=1e-2, early_stopping=True, learning_rate_init=1e-3,
                            max_iter=300, random_state=RANDOM_SEED)
    mlp_reg.fit(X_train_s, y_train)
    print('[MLP Regularized]', evaluate_model(y_val, mlp_reg.predict_proba(X_val_s)[:, 1]))

    # E10: Uji Threshold
    probs_test = mlp_reg.predict_proba(X_test_s)[:, 1]
    for th in [0.35, 0.50, 0.65]:
        print(f'[Test Threshold={th}]', evaluate_model(y_test, probs_test, threshold=th))

if __name__ == '__main__':
    main()
