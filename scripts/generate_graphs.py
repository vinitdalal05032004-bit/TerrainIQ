import os
import json
import matplotlib.pyplot as plt

def generate_graphs(history_path="outputs/training_history.json", output_dir="outputs/graphs"):
    if not os.path.exists(history_path):
        print(f"Error: {history_path} not found.")
        return

    with open(history_path, "r") as f:
        history = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    
    epochs = range(1, history["total_epochs"] + 1)

    # 1. Loss Graph
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_losses"], "b-o", label="Training Loss")
    plt.plot(epochs, history["val_losses"], "r-o", label="Validation Loss")
    plt.title("Training and Validation Loss", fontsize=14, fontweight="bold")
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=300, bbox_inches="tight")
    print(f"Saved: {os.path.join(output_dir, 'loss_curve.png')}")

    # 2. IoU Graph
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["val_ious"], "g-o", label="Validation IoU")
    plt.title("Validation Mean IoU Over Epochs", fontsize=14, fontweight="bold")
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Mean IoU", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.savefig(os.path.join(output_dir, "iou_curve.png"), dpi=300, bbox_inches="tight")
    print(f"Saved: {os.path.join(output_dir, 'iou_curve.png')}")

if __name__ == "__main__":
    generate_graphs()
