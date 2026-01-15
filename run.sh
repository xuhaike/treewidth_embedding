# uv run python generate_tree_data.py

uv run python train_embeddings.py \
    --dim 1000 \
    --epochs 100 \
    --lr 0.1 \
    --temperature 1.0 \
    --scheduler-patience 20 \
