#!/bin/bash

for fxmulti in 1 2 3   
do
    
    sbatch --job-name="hexp_1_${fxmulti}"  mi_hshield.sh 1 $fxmulti
    
done
