"""Plot true values against best-epoch predictions for saved model outputs."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_outputs import _load_pair_csv, _tail_align


OUTPUT_DIR = Path("outputs")
FIGURE_DIR = OUTPUT_DIR / "figures"


def load_best_prediction_pairs(output_dir=OUTPUT_DIR):
    """Load predictions saved when each model reached its best checkpoint."""

    output_dir = Path(output_dir)
    true = np.load(output_dir / "true.npy")
    return {
        "ResTT": (true[19:], np.load(output_dir / "RTT.npy")),
        "LSTM": (true, np.load(output_dir / "lstm.npy")),
        "SLSTM": _load_pair_csv(output_dir / "SLSTM_DC.csv"),
        "VA-LSTM": (true, np.load(output_dir / "VAlstm.npy")),
        "STA-LSTM": (true, np.load(output_dir / "STAlstm.npy")),
    }


def plot_pair(model_name, y_true, y_pred, output_path, samples=None):
    """Save one comparison plot."""

    if samples is None:
        samples = min(np.asarray(y_true).size, np.asarray(y_pred).size)
    y_true, y_pred = _tail_align(y_true, y_pred, samples)
    x = np.arange(samples)

    plt.figure(figsize=(9, 4))
    plt.plot(x, y_true, color="#d62728", label="True", linewidth=1.5)
    plt.plot(x, y_pred, color="#1f77b4", label="Predicted", linewidth=1.3)
    plt.xlabel("Sample")
    plt.ylabel("C4 content")
    plt.title(model_name)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pairs = load_best_prediction_pairs()
    common_samples = min(
        min(np.asarray(y_true).size, np.asarray(y_pred).size)
        for y_true, y_pred in pairs.values()
    )

    saved = []
    for model_name, (y_true, y_pred) in pairs.items():
        output_path = FIGURE_DIR / ("%s_prediction.png" % model_name.replace("-", "_"))
        plot_pair(model_name, y_true, y_pred, output_path, samples=common_samples)
        saved.append(output_path)

    print("Saved figures:")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
