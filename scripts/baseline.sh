#!/bin/bash

# Nombre del proceso
#SBATCH --partition dios # Cola para ejecutar 
#SBATCH --gres=gpu:1 # Numero de gpus a usar
#SBATCH --mem=32G # Memoria a usar
#SBATCH --output=logs/%x_%j.out     # Salida estándar 
#SBATCH --error=logs/%x_%j.er      # Salida de error

export PATH="/opt/anaconda/anaconda3/bin:$PATH"
export PATH="/opt/anaconda/bin:$PATH"

eval "$(conda shell.bash hook)"

conda activate /mnt/homeGPU/clara/.conda
 


printf "$(date '+%H:%M:%S')\n"



#python - <<'EOF'
#import torch
#print("CUDA disponible?:", torch.cuda.is_available())
#if torch.cuda.is_available():
#    print("Versión de CUDA en PyTorch:", torch.version.cuda)
#    print("GPU detectada:", torch.cuda.get_device_name(0))
#else:
#    print("No se detecta GPU compatible con CUDA.")
#EOF

# Baseline
python -u SHIELD/tests/mitrain.py --pretrained_model "efficientnet-b2" 
# python -u SHIELD/tests/train.py --dataset $1 --pretrained_model $model --shield --percentage $percentage

printf "$(date '+%H:%M:%S')\n"
