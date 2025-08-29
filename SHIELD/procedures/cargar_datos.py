import torch
from torchvision import datasets, transforms

def get_datosTFM(perturbation, train=True, dir="./datosTFM"):

    transform = transforms.Compose([
        transforms.Lambda(lambda x: perturbation.transform(x))
    ])
    target_transform = perturbation.target_transform

    subdir = "train" if train else "val"
    data_path = f"{dir}/{subdir}"

    dataset = datasets.ImageFolder(
        root=data_path,
        transform=transform,
        target_transform=target_transform
    )

    return dataset
