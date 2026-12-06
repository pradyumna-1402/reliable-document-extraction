# Source on Grace before running anything:  source grace/env.sh
module purge
module load GCC/13.3.0 OpenMPI/5.0.3 PyTorch/2.9.1-CUDA-12.6.0 Transformers/4.55.0 Arrow/17.0.0 >/dev/null 2>&1
export PY="$EBROOTPYTHON/bin/python3"          # the module's Python (not the Anaconda one on PATH)
export PROJ="$SCRATCH/rde_project"
export HF_HOME="$PROJ/.hf_cache"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJ/pylib${PYTHONPATH:+:$PYTHONPATH}"   # sentencepiece + protobuf (Donut tokenizer)
cd "$PROJ"
