#!/bin/bash

for percentage in 3 6 9 12 
do
    
    sbatch --job-name="xexp_${percentage}"  xshield.sh $percentage
    
done
