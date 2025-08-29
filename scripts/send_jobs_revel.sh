#!/bin/bash


experiments=(
#    "Baseline_efficientnet-b2"
#    "MI_XSHIELD_efficientnet-b2_75.0"
    "X-SHIELD_efficientnet-b2_6.0"
    "X-SHIELD_efficientnet-b2_3.0"

#     "FXSHIELD_efficientnet-b2_77.0"
#     "FRSHIELD_efficientnet-b2_77.0"
#     "MI_RSHIELD_efficientnet-b2_3.0"
#      "HSHIELD_1.0_1.0"
)


for DB in `ls ./results/`
do
    echo $DB
    
    for experiment in "${experiments[@]}"
    do
        # Verifica si el experimento existe en el directorio de resultados
        if [ -d "./results/${DB}/${experiment}" ]; then
            echo "Ejecutando experimento: $experiment"

            # Ejecuta el script revel_metrics.sh
            sbatch --job-name="${DB}${experiment}" ./mi_revel_metrics.sh ./results/${DB}/${experiment}/
        else
            echo "El experimento ${experiment} no existe en ./results/${DB}/"
        fi
    done
done
