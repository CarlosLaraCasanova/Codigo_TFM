#!/bin/bash

for percentage in 77   
do
    
    sbatch --job-name="rexp_${percentage}"  mi_xshield.sh $percentage
    
done
