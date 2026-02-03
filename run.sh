# uv run python generate_tree_data.py

# uv run python train_embeddings.py \
#     --dim 100 \
#     --epochs 100 \
#     --lr 0.01 \
#     --temperature 1.0 \
#     --scheduler-patience 20 \

uv run python train_embeddings.py \
    --dim 3 \
    --epochs 200 \
    --lr 0.01 \
    --batch-size 32 \
    --temperature 1.0