#!/bin/bash
#SBATCH -A CFD230
#SBATCH -J abe_sep_m50crs_param1
#SBATCH -o log-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL,INVALID_DEPEND
#SBATCH --mail-user=mpw2@stanford.edu
#SBATCH -t 2:00:00
# #SBATCH -p batch
# #SBATCH -q debug
#SBATCH -p service
#SBATCH -q develop

#SBATCH -N 2
#SBATCH -n 16
#SBATCH --ntasks-per-node 8
#SBATCH -c 1
#SBATCH --threads-per-core=1
#SBATCH -m block:cyclic
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=closest

date

srun -N2 -n16 -c1 --ntasks-per-node 8 --cpu-bind=threads --threads-per-core=1 -m block:cyclic --gpus-per-task=1 --gpu-bind=closest /ccs/proj/$PROJ_CODE/mpw2/cascade/usr_blprobe/cascade/bin/charles_ig_gpu.exe -i charles.in

date

