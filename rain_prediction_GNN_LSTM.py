"""Compare Random Forest, standalone GNN, standalone LSTM, and GNN-LSTM
for next-day rain prediction from 7 days of Peachtree weather-station data.

Expected CSV columns include STATION, NAME, LATITUDE, LONGITUDE, DATE,
AWND, PRCP, TMAX, TMIN, and WDF5.
"""
import os, random, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    roc_curve)

warnings.filterwarnings("ignore", category=UserWarning)

#CONFIG
CSV_FILE = "Peachtree_365(2).csv"
OUTPUT_DIR = "outputs_comparison"
WINDOW = 7
RAIN_THRESHOLD = 0.01  # inches; target is PRCP > threshold
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
SEED = 42
EPOCHS = 100
PATIENCE = 12
LR = 1e-3
GNN_HIDDEN = 32
LSTM_HIDDEN = 32
RF_TREES = 400
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FEATURES = ["AWND", "PRCP", "TMAX", "TMIN", "WDF5_sin", "WDF5_cos"]
MODELS = ["Standalone GNN", "Standalone LSTM", "GNN-LSTM"]
os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
print("Device:", DEVICE)

#LOAD / ALIGN DATA
df = pd.read_csv(CSV_FILE)
required = ["STATION", "NAME", "LATITUDE", "LONGITUDE", "DATE", "AWND", "PRCP", "TMAX", "TMIN", "WDF5"]
missing_cols = [c for c in required if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns in CSV: {missing_cols}")
df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
df = df.dropna(subset=["DATE"]).sort_values(["DATE", "STATION"])
df["WDF5_sin"] = np.sin(np.deg2rad(df["WDF5"]))
df["WDF5_cos"] = np.cos(np.deg2rad(df["WDF5"]))
stations = sorted(df["STATION"].unique())
station_names = df.groupby("STATION")["NAME"].first().to_dict()
station_meta = df.groupby("STATION")[["LATITUDE", "LONGITUDE"]].first().loc[stations]
dates = pd.date_range(df["DATE"].min(), df["DATE"].max(), freq="D")
N_STATIONS = len(stations)
if N_STATIONS < 2:
    raise ValueError("This experiment requires at least 2 stations to construct a spatial graph.")

# Arrays: date x station x feature; target date x station.
raw_features, rain_targets = [], []
for st in stations:
    s = df[df.STATION == st].drop_duplicates("DATE").set_index("DATE").sort_index().reindex(dates)
    # Keep unknown target labels unknown; do not impute rain/no-rain targets.
    prcp = s["PRCP"].to_numpy(dtype=float)
    labels = np.where(np.isfinite(prcp), (prcp > RAIN_THRESHOLD).astype(float), np.nan)
    rain_targets.append(labels)
    raw_features.append(s[FEATURES].to_numpy(dtype=float))
X_raw = np.stack(raw_features, axis=1)  # days x stations x features
Y_daily = np.stack(rain_targets, axis=1) # days x stations
n_days, _, n_features = X_raw.shape
train_end = int(n_days * TRAIN_RATIO)
val_end = int(n_days * (TRAIN_RATIO + VAL_RATIO))

# Impute feature missing values using training-period medians only, by station-feature.
for si in range(N_STATIONS):
    for fi in range(n_features):
        train_values = X_raw[:train_end, si, fi]
        med = np.nanmedian(train_values)
        if not np.isfinite(med): med = 0.0
        X_raw[:, si, fi] = np.where(np.isfinite(X_raw[:, si, fi]), X_raw[:, si, fi], med)

# Standardization is fit on training dates only.
scaler = StandardScaler()
scaler.fit(X_raw[:train_end].reshape(-1, n_features))
X_all = scaler.transform(X_raw.reshape(-1, n_features)).reshape(X_raw.shape).astype(np.float32)

#GRAPH
def haversine_km(a, b):
    R = 6371.0
    lat1, lon1 = np.radians(a); lat2, lon2 = np.radians(b)
    dlat, dlon = lat2-lat1, lon2-lon1
    h = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2*R*np.arcsin(np.sqrt(h))

coords = station_meta.to_numpy(dtype=float)
D = np.zeros((N_STATIONS, N_STATIONS), dtype=np.float32)
for i in range(N_STATIONS):
    for j in range(N_STATIONS):
        D[i,j] = haversine_km(coords[i], coords[j])
A = np.zeros_like(D)
# Connect each station to its closest other station; make connections undirected.
for i in range(N_STATIONS):
    j = np.argsort(D[i])[1]
    A[i,j] = A[j,i] = 1.0
A += np.eye(N_STATIONS, dtype=np.float32)
degree = A.sum(axis=1)
norm_adj = (np.diag(1.0 / np.sqrt(degree)) @ A @ np.diag(1.0 / np.sqrt(degree))).astype(np.float32)
A_T = torch.tensor(norm_adj, dtype=torch.float32, device=DEVICE)
print("Stations:", station_names)
print("Graph distances (km):\n", np.round(D, 2))

#7-DAY SAMPLES 
Xs, Ys, target_indices = [], [], []
for t in range(WINDOW, n_days):
    Xs.append(X_all[t-WINDOW:t])  # 7 days ending the day before target
    Ys.append(Y_daily[t])         # target rain labels for date t
    target_indices.append(t)
Xs = np.asarray(Xs, dtype=np.float32)  # samples x 7 x stations x features
Ys = np.asarray(Ys, dtype=np.float32)   # samples x stations
target_indices = np.asarray(target_indices)
train_mask = target_indices < train_end
val_mask = (target_indices >= train_end) & (target_indices < val_end)
test_mask = target_indices >= val_end
X_train, Y_train = Xs[train_mask], Ys[train_mask]
X_val, Y_val = Xs[val_mask], Ys[val_mask]
X_test, Y_test = Xs[test_mask], Ys[test_mask]
dates_train = dates[target_indices[train_mask]]
dates_val = dates[target_indices[val_mask]]
dates_test = dates[target_indices[test_mask]]
print(f"Train/validation/test samples: {len(X_train)}/{len(X_val)}/{len(X_test)}")

#TORCH DATA
def tensor(x): return torch.tensor(x, dtype=torch.float32, device=DEVICE)
Xtr, Ytr = tensor(X_train), tensor(Y_train)
Xva, Yva = tensor(X_val), tensor(Y_val)
Xte, Yte = tensor(X_test), tensor(Y_test)

#Training-only positive class weight to help with class imbalance.
known_train = Y_train[np.isfinite(Y_train)]
pos_count = np.sum(known_train == 1)
neg_count = np.sum(known_train == 0)
pos_weight_value = float(neg_count / max(pos_count, 1))
pos_weight_value = float(np.clip(pos_weight_value, 1.0, 20.0))
pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=DEVICE)

def masked_bce(logits, targets):
    mask = torch.isfinite(targets)
    if not mask.any(): return None
    return nn.functional.binary_cross_entropy_with_logits(logits[mask], targets[mask], pos_weight=pos_weight)

#MODEL COMPONENTS
class GraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__(); self.linear = nn.Linear(in_dim, out_dim)
    def forward(self, x, adjacency):
        # Works with station x features or batch x stations x features.
        return self.linear(adjacency @ x)

class GNNEncoder(nn.Module):
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.gc1 = GraphConv(in_dim, hidden)
        self.gc2 = GraphConv(hidden, hidden)
        self.act = nn.ReLU()
    def forward(self, x, adjacency):
        return self.act(self.gc2(self.act(self.gc1(x, adjacency)), adjacency))

class StandaloneGNN(nn.Module):
    """Spatial graph encoding; mean-pools the 7 daily node embeddings."""
    def __init__(self, in_dim, hidden):
        super().__init__(); self.gnn = GNNEncoder(in_dim, hidden); self.head = nn.Linear(hidden, 1)
    def forward(self, x, adjacency):
        # x: batch x days x stations x features
        B, T, S, F = x.shape
        daily = []
        for t in range(T):
            h = self.gnn(x[:, t], adjacency)  #batch x stations x hidden
            daily.append(h)
        h7 = torch.stack(daily, dim=1).mean(dim=1)  #average across days
        return self.head(h7).squeeze(-1)  #batch x stations

class StandaloneLSTM(nn.Module):
    """Temporal sequence model, no graph aggregation; one sequence per station."""
    def __init__(self, in_dim, hidden):
        super().__init__(); self.lstm = nn.LSTM(in_dim, hidden, batch_first=True); self.head = nn.Linear(hidden, 1)
    def forward(self, x, adjacency=None):
        B, T, S, F = x.shape
        #Batch x stations x time x features, then merge batch/station
        seq = x.permute(0, 2, 1, 3).reshape(B*S, T, F)
        out, _ = self.lstm(seq)
        logits = self.head(out[:, -1]).reshape(B, S)
        return logits

class GNNLSTM(nn.Module):
    """Spatial graph encoding each day followed by temporal LSTM per station."""
    def __init__(self, in_dim, gnn_hidden, lstm_hidden):
        super().__init__(); self.gnn = GNNEncoder(in_dim, gnn_hidden)
        self.lstm = nn.LSTM(gnn_hidden, lstm_hidden, batch_first=True)
        self.head = nn.Linear(lstm_hidden, 1)
    def forward(self, x, adjacency):
        B, T, S, F = x.shape
        embeddings = [self.gnn(x[:, t], adjacency) for t in range(T)]
        #Batch x stations x time x hidden
        seq = torch.stack(embeddings, dim=1).permute(0, 2, 1, 3).reshape(B*S, T, -1)
        out, _ = self.lstm(seq)
        return self.head(out[:, -1]).reshape(B, S)

#NEURAL TRAINING WITH EARLY STOPPING
def train_neural(model, model_name):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    best_val = float("inf"); best_state = None; stale = 0
    train_losses, val_losses = [], []
    for epoch in range(EPOCHS):
        model.train(); optimizer.zero_grad()
        logits = model(Xtr, A_T)
        loss = masked_bce(logits, Ytr)
        if loss is None: raise RuntimeError("Training split contains no known labels.")
        loss.backward(); optimizer.step(); train_losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            vloss = masked_bce(model(Xva, A_T), Yva)
        val_losses.append(float(vloss.item()))
        print(f"{model_name:15s} epoch {epoch+1:03d} train={loss.item():.4f} val={vloss.item():.4f}")
        if vloss.item() < best_val:
            best_val = vloss.item()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"{model_name}: early stopping at epoch {epoch+1}")
                break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(Xte, A_T)).cpu().numpy()
    pred = (probs >= 0.5).astype(int)
    # Loss curves
    plt.figure(figsize=(7, 4))
    plt.plot(train_losses, label="Training loss")
    plt.plot(val_losses, label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("Masked weighted BCE loss"); plt.title(f"{model_name} Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{model_name.lower().replace(' ', '_')}_loss.png"), dpi=250)
    plt.close()
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, f"{model_name.lower().replace(' ', '_')}.pth"))
    return model, probs, pred


#TRAIN THE THREE NEURAL MODELS
gnn_model, gnn_prob, gnn_pred = train_neural(StandaloneGNN(n_features, GNN_HIDDEN), "Standalone GNN")
lstm_model, lstm_prob, lstm_pred = train_neural(StandaloneLSTM(n_features, LSTM_HIDDEN), "Standalone LSTM")
gnnlstm_model, hybrid_prob, hybrid_pred = train_neural(GNNLSTM(n_features, GNN_HIDDEN, LSTM_HIDDEN), "GNN-LSTM")

#PERFORMANCE TABLES
def calculate_metrics(y, pred, prob):
    valid = np.isfinite(y)
    yt = y[valid].astype(int); yp = pred[valid].astype(int); pp = prob[valid]
    if len(yt) == 0:
        return {"Samples": 0, "Accuracy": np.nan, "Precision": np.nan, "Recall": np.nan,
                "F1": np.nan, "ROC_AUC": np.nan, "PR_AUC": np.nan}
    auc = roc_auc_score(yt, pp) if len(np.unique(yt)) == 2 else np.nan
    pr_auc = average_precision_score(yt, pp) if len(np.unique(yt)) == 2 else np.nan
    return {"Samples": int(len(yt)), "Accuracy": accuracy_score(yt, yp),
            "Precision": precision_score(yt, yp, zero_division=0),
            "Recall": recall_score(yt, yp, zero_division=0),
            "F1": f1_score(yt, yp, zero_division=0), "ROC_AUC": auc, "PR_AUC": pr_auc}

model_predictions = {
    "Standalone GNN": (gnn_prob, gnn_pred),
    "Standalone LSTM": (lstm_prob, lstm_pred),
    "GNN-LSTM": (hybrid_prob, hybrid_pred),
}
summary_rows, station_rows = [], []
for model_name, (probs, preds) in model_predictions.items():
    overall = calculate_metrics(Y_test, preds, probs)
    summary_rows.append({"Model": model_name, **overall})
    for s_idx, s_id in enumerate(stations):
        m = calculate_metrics(Y_test[:, s_idx], preds[:, s_idx], probs[:, s_idx])
        station_rows.append({"Model": model_name, "Station_ID": s_id,
                           "Station_Name": station_names[s_id], **m})
summary_df = pd.DataFrame(summary_rows).sort_values("F1", ascending=False)
station_df = pd.DataFrame(station_rows)
summary_df.to_csv(os.path.join(OUTPUT_DIR, "overall_performance.csv"), index=False)
station_df.to_csv(os.path.join(OUTPUT_DIR, "station_performance.csv"), index=False)

# Print performance tables in console
print("\nOVERALL MODEL PERFORMANCE")
print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nPERFORMANCE BY STATION")
print(station_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Markdown tables for convenient reporting
with open(os.path.join(OUTPUT_DIR, "performance_tables.md"), "w") as f:
    f.write("# Rain Prediction Model Comparison\n\n## Overall Test Performance\n\n")
    f.write(summary_df.to_markdown(index=False, floatfmt=".4f"))
    f.write("\n\n## Performance by Station\n\n")
    f.write(station_df.to_markdown(index=False, floatfmt=".4f"))

#REPORTS, CONFUSION MATRICES, ROC
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, (model_name, (prob, pred)) in zip(axes.flat, model_predictions.items()):
    valid = np.isfinite(Y_test)
    cm = confusion_matrix(Y_test[valid].astype(int), pred[valid].astype(int), labels=[0, 1])
    ax.imshow(cm)
    ax.set_title(model_name)
    ax.set_xticks([0, 1], ["No Rain", "Rain"]); ax.set_yticks([0, 1], ["No Rain", "Rain"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for r in range(2):
        for c in range(2): ax.text(c, r, str(cm[r, c]), ha="center", va="center")
fig.suptitle("Test Confusion Matrices: Model Comparison")
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=250)
plt.close(fig)

plt.figure(figsize=(7, 6))
for model_name, (prob, pred) in model_predictions.items():
    valid = np.isfinite(Y_test)
    yt = Y_test[valid].astype(int); pp = prob[valid]
    if len(np.unique(yt)) == 2:
        fpr, tpr, _ = roc_curve(yt, pp)
        auc = roc_auc_score(yt, pp)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves - All Models")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_comparison.png"), dpi=250)
plt.close()

# Detailed classification reports, overall across stations
with open(os.path.join(OUTPUT_DIR, "classification_reports.txt"), "w") as f:
    for name, (prob, pred) in model_predictions.items():
        valid = np.isfinite(Y_test)
        yt = Y_test[valid].astype(int); yp = pred[valid]
        f.write(f"\n{name}\n")
        f.write(classification_report(yt, yp, labels=[0, 1], target_names=["No Rain", "Rain"], zero_division=0))

#PREDICTION OUTPUT CSV 
output_rows = []
for si, station in enumerate(stations):
    for k, date in enumerate(dates_test):
        actual = Y_test[k, si]
        actual_text = "Missing" if not np.isfinite(actual) else ("Rain" if int(actual) == 1 else "No Rain")
        row = {"Date": date, "Station_ID": station, "Station_Name": station_names[station], "Actual_Rain": actual_text}
        for model_name, (prob, pred) in model_predictions.items():
            key = model_name.replace(" ", "_").replace("-", "_")
            row[f"{key}_Probability"] = float(prob[k, si])
            row[f"{key}_Prediction"] = "Rain" if int(pred[k, si]) == 1 else "No Rain"
        output_rows.append(row)
pred_df = pd.DataFrame(output_rows)
pred_df.to_csv(os.path.join(OUTPUT_DIR, "test_predictions_all_models.csv"), index=False)

# Summary of experiment configuration
with open(os.path.join(OUTPUT_DIR, "experiment_info.txt"), "w") as f:
    f.write(f"Dataset: {CSV_FILE}\nStations: {stations}\nFeatures: {FEATURES}\nWindow: {WINDOW} days\nRain threshold: PRCP > {RAIN_THRESHOLD} inches\nTrain dates: {dates[0].date()} through {dates[train_end-1].date()}\nValidation dates: {dates[train_end].date()} through {dates[val_end-1].date()}\nTest dates: {dates[val_end].date()} through {dates[-1].date()}\nGraph: nearest-neighbor station graph, symmetric, with self loops\nDevice: {DEVICE}\n")
print(f"\nFinished. Results saved in: {OUTPUT_DIR}/")
print("Files: overall_performance.csv, station_performance.csv, performance_tables.md,")
print("       test_predictions_all_models.csv, confusion_matrices.png, roc_comparison.png,")
print("       classification_reports.txt, experiment_info.txt, model .pth weights, and loss plots.")
