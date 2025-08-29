import os
import json
import torch
import torch.nn.functional as F
from torch.utils.data.dataloader import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter

from SHIELD.SHIELD import xshield,xshield_on_features
from SHIELD.procedures import procedures
from SHIELD.procedures.cargar_datos import get_datosTFM
from ReVel.perturbations import get_perturbation

# ==========================
# CONFIGURACIÓN FIJA
# ==========================
n_classes = 14
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

config_name = "HSHIELD_1.0_1.0"
percentage = 12.0
batch_size = 32
save_model_dir = f"results/TFMdataset/{config_name}"

# ==========================
# SOLO TEST
# ==========================
if __name__ == "__main__":
    # Modelo
    classifier = procedures.classifier("efficientnet-b2", n_classes)
    classifier.to(device)

    # Cargar mejor modelo
    model_path = os.path.join(save_model_dir, "model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No se encontró el modelo entrenado en {model_path}")
    classifier.load_state_dict(torch.load(model_path, map_location=device))
    classifier.eval()

    # Datos de test
    perturbation = get_perturbation(
        name="square",
        dim=9,
        num_classes=n_classes,
        final_size=(224, 224),
        kernel=150.0,
        max_dist=20,
        ratio=0.5,
    )
    test = get_datosTFM(
        perturbation=perturbation, train=False, dir="./datosTFM/"
    )
    TestLoader = DataLoader(test, batch_size=2, shuffle=False)

    # Función de pérdida
    def loss_f(ypred, y_label):
        return F.cross_entropy(ypred, torch.argmax(y_label, 1))

    # ==========================
    # Evaluación
    # ==========================
    test_loss, test_acc, test_reg = procedures.validation_step(
        ds_loader=TestLoader, 
        model=classifier, 
        loss_f=loss_f,
        reg_f=lambda x,y:1*xshield_on_features(model=x,input=y,percentage=77,device=device) + 1*xshield(model=x,input=y,percentage=12,device=device), 

        device=device
    )

    log_dir = f"results/TFMdataset/{config_name}"
    os.makedirs(log_dir, exist_ok=True)  # Crea la carpeta si no existe, pero NO la borra
    writer = SummaryWriter(log_dir=log_dir)

    writer.add_scalar("Test/Loss", test_loss, 0)
    writer.add_scalar("Test/Accuracy", test_acc, 0)
    writer.add_scalar("Test/Regularization", test_reg, 0)
    writer.close()
