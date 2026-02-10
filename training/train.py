def train_model(model, dataloader, optimizer, loss_fn):
    model.train()
    total_loss = 0
    for X, y in dataloader:
        optimizer.zero_grad()
        preds = model(X)
        loss = loss_fn(preds, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)
import numpy as np
import training

from training.evaluate import evaluate_model, print_comparison
from baselines.persistence import evaluate_persistence
from utils.metrics import mae, rmse, mape

# ------------------------------------
# 1. Evaluate trained deep model
# ------------------------------------
y_true, y_pred, model_metrics = evaluate_model(
    model,
    test_loader,
    device="cpu"  # or "cuda"
)

# ------------------------------------
# 2. Collect input history for baseline
# ------------------------------------
X_history = []

for X_batch, _ in test_loader:
    X_history.append(X_batch.numpy())

X_history = np.concatenate(X_history, axis=0)

# ------------------------------------
# 3. Evaluate persistence baseline
# ------------------------------------
metrics = {
    "MAE": mae,
    "RMSE": rmse,
    "MAPE": mape
}

baseline_metrics = evaluate_persistence(
    X_history,
    y_true,
    metrics
)

# ------------------------------------
# 4. Print comparison
# ------------------------------------
print_comparison(model_metrics, baseline_metrics)
