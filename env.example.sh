# Copy to env.sh and `source env.sh` before running anything (non-interactive shells skip ~/.bashrc).
export VIDACT_DATA=/ephemeral/vidact_data      # datasets, VAE latents, text embeddings (~300 GB with the pool)
export VIDACT_RUNS=/ephemeral/vidact_runs      # checkpoints, logs, evaluations
export HF_HOME=/ephemeral/hf
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl     # headless rendering
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source .venv/bin/activate
