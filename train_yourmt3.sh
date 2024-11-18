#!/bin/bash
#SBATCH --time=2-00:00:00            # Run time (up to 2 days)
#SBATCH --nodes=1                  # Request 1 node
#SBATCH --mem=750G                 # Request memory
#SBATCH -c 1                       # Request 1 CPU core
#SBATCH -p gpu                     # Partition to use (for H100 GPU)
#SBATCH --gres=gpu:H100.80gb:1     # Request 1 H100 GPU
#SBATCH --job-name=yourmt3_train   # Job name
#SBATCH --error=yourmt3_trainfull_error_%j.err    # Error log file
#SBATCH --output=yourmt3_trainfull_output_%j.out  # Output log file

echo "Running in shell: " "$SHELL"  # Verify the shell

# Load modules (if necessary - you might need to adjust based on the HPC's Spack setup)
spack load cuda@11.8.0
spack load cudnn@8.6.0.163-11.8
spack load miniconda3 

# Activate conda environment
eval "$(conda shell.bash hook)"

export TMPDIR=/share/prj-amt/tmp
export TRITON_CACHE_DIR=/share/prj-amt/tmp/triton_cache
export TEMP=$TMPDIR
export TMP=$TMPDIR
export CCACHE_DIR=$TMPDIR
export CCACHE_TEMPDIR=$TMPDIR
export CCACHE_DISABLE=1

conda activate amtenv


# Run your training script (adjusted for your project and arguments)
srun python train.py uzltzg0x -p full_slakh2024_1 -d all_cross_final -it 100000 -vit 10000 -epe rope -rp 1 -enc perceiver-tf -sqr 1 -ff moe -wf 4 -nmoe 8 -kmoe 2 -act silu -ac spec -hop 300 -bsz 11 22 -xk 5 -tk mc13_full_plus_256 -dec multi-t5 -nl 26 -edr 0.05 -ddr 0.05 -atc 1 -sb 1 -ps -2 2 -st ddp -wb disabled
