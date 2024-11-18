#!/bin/bash
#SBATCH --time=10:00:00            # Adjusted time as needed
#SBATCH --nodes=1                  # Number of nodes
#SBATCH --mem=750G                 # Memory requirement
#SBATCH -c 1                       # CPU cores
#SBATCH -p gpu                     # Partition (GPU)
#SBATCH --gres=gpu:H100.80gb:1     # Request GPU resources
#SBATCH --job-name=yourmt3_test    # Job name adjusted for testing
#SBATCH --error=yourmt3_test_full_error_%j.err    # Error log file
#SBATCH --output=yourmt3_test_full_output_%j.out  # Output log file

echo "Running in shell: " "$SHELL"

# Load necessary modules
spack load cuda@11.8.0
spack load cudnn@8.6.0.163-11.8
spack load miniconda3 

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate amtenv

# Set environment variables
export TMPDIR=/share/prj-amt/tmp
export TRITON_CACHE_DIR=/share/prj-amt/tmp/triton_cache
export TEMP=$TMPDIR
export TMP=$TMPDIR
export CCACHE_DIR=$TMPDIR
export CCACHE_TEMPDIR=$TMPDIR
export CCACHE_DISABLE=1

# Run your testing script with the appropriate arguments
# srun python test.py cmc1ouno \
#     -p full_slakh2024_1 \
#     -d all_eval_final \
#     -epe rope \
#     -rp 1 \
#     -enc perceiver-tf \
#     -sqr 1 \
#     -ff moe \
#     -wf 4 \
#     -nmoe 8 \
#     -kmoe 2 \
#     -act silu \
#     -ac spec \
#     -hop 300 \
#     -tk mc13_full_plus_256 \
#     -dec multi-t5 \
#     -nl 26 \
#     -atc 1 \
#     -st ddp \
#     -wb disabled \
#     -w True  # Write model output to file

srun python test.py mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2 \
    -p 2024 \
    -d all_eval_final \
    -epe rope \
    -rp 1 \
    -enc perceiver-tf \
    -sqr 1 \
    -ff moe \
    -wf 4 \
    -nmoe 8 \
    -kmoe 2 \
    -act silu \
    -ac spec \
    -hop 300 \
    -tk mc13_full_plus_256 \
    -dec multi-t5 \
    -nl 26 \
    -atc 1 \
    -st ddp \
    -wb disabled \
    -w False  # Write model output to file
