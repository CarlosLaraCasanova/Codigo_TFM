#!/bin/bash

# Nombre del proceso
#SBATCH --partition dios # Cola para ejecutar 
#SBATCH -w atenea 
#SBATCH --gres=gpu:1 # Numero de gpus a usar
#SBATCH --mem=32G # Memoria a usar
#SBATCH --output=logs/%x_%j.out     # Salida estándar 
#SBATCH --error=logs/%x_%j.er      # Salida de error

export PATH="/opt/anaconda/anaconda3/bin:$PATH"
export PATH="/opt/anaconda/bin:$PATH"
export PYTHONPATH="/mnt/homeGPU/clara/codigo"

eval "$(conda shell.bash hook)"


conda activate /mnt/homeGPU/clara/.conda
 


printf "$(date '+%H:%M:%S')\n"


python -u SHIELD/tests/mitrain_hibrido.py --pretrained_model "efficientnet-b2"  --xmulti $1 --fxmulti $2

printf "$(date '+%H:%M:%S')\n"
