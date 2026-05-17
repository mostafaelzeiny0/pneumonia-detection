import torch
from src.dataset import get_dataloaders
from src.model import build_model, count_parameters
from src.train import train_model
from src.evaluate import evaluate_model

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, classes = get_dataloaders()

    model = build_model(num_classes=2, dropout=0.3).to(device)
    count_parameters(model)

    config = {
        "epochs": 15,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 5,
        "class_weights": [3875/1341, 1.0]
    }

    history = train_model(model, train_loader, val_loader, config, device)

    # Load best model and evaluate on test set
    print("\n🔍 Evaluating best model on test set...")
    model.load_state_dict(torch.load("outputs/best_model.pth", map_location=device))
    auc = evaluate_model(model, test_loader, classes, device)
    print(f"\nFinal Test AUC: {auc:.4f}")