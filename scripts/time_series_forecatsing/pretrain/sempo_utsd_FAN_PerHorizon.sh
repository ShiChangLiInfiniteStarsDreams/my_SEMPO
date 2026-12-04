export CUDA_VISIBLE_DEVICES=0,1
# 让 torchrun 的退出码能穿透管道（供自动重试脚本判断是否崩溃）
set -o pipefail

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/Pretrain" ]; then
    mkdir ./logs/Pretrain
fi
# 把当前 Conda 环境的动态库目录放到系统库搜索路径最前面（解决 scipy 的 GLIBCXX 问题）
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

data_name=utsd
seq_len=512
label_len=48
patch_len=64
stride=64

# 说明：
# 只保留第二段 MoP 微调（is_pretraining 0 / is_training 1），无需重新预训练。
# FAN_PerHorizon 构造时通过 setting 替换逻辑（_FAN_PerHorizon_ -> _SEMPO_CL_SwiGLU_）
# 自动复用第一段产出的 SEMPO_CL_SwiGLU_UTSD 预训练主干。
# 辅助 loss 使用「每个 horizon 一个 MLP」，各自预测自己的非平稳分量，监督长度与预测长度 1:1 对齐。
for pred_len in 96
do
  torchrun --nnodes=1 --nproc_per_node=2 --master_port=29503 run.py \
    --task_name long_term_forecast \
    --is_pretraining 0 \
    --is_training 1 \
    --is_zeroshot 0 \
    --root_path ./dataset/$data_name/ \
    --data_path $data_name.npy \
    --model_id $data_name'_'$seq_len'_'$pred_len \
    --model FAN_PerHorizon \
    --data UTSD \
    --features M \
    --seq_len $seq_len \
    --label_len $label_len \
    --pred_len $pred_len \
    --patch_len $patch_len \
    --stride $stride \
    --c_in 1 \
    --e_layers 3 \
    --d_layers 3 \
    --percent 100 \
    --train_epochs 20 \
    --pretrain_epochs 10 \
    --batch_size 2048 \
    --des 'Exp' \
    --domain_len 128 \
    --d_model 256 \
    --learning_rate 1e-3 \
    --warmup_steps 10000 \
    --lradj constant_with_warmup \
    --head_type pretrain \
    --num_workers 2 \
    --patience 6 \
    --use_multi_gpu \
    --checkpoints ./checkpoints/my_checkpoints/ \
    --fan_topk 20 \
    --itr 1 2>&1 | tee -a "logs/Pretrain/FAN_PerHorizon_${data_name}_${seq_len}_${pred_len}_is_tuning.log"
done
