export CUDA_VISIBLE_DEVICES=1

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/Few-shot" ]; then
    mkdir ./logs/Few-shot
fi

#这行命令会把当前 Conda 环境的动态库目录放到系统库搜索路径的最前面：
#你的 SciPy 需要新版 libstdc++.so.6。之前系统先加载了旧版本，导致 GLIBCXX_3.4.29 not found；加上这行后，
#程序会优先找 Conda 环境里的库。你随后测试 import scipy 成功，说明它解决了当时的库加载问题。
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

data_name=ETTh1
model_name=SEMPO_SwiGLU_DirBlanking
seq_len=512
label_len=48
patch_len=64
stride=64


#
#for percent in 5
#do
#for pred_len in 96 192 336
#do
#  torchrun --nnodes=1 --nproc_per_node=1 --master_port=29502 run.py \
#    --task_name long_term_forecast \
#    --is_pretraining 0 \
#    --is_training 1 \
#    --is_zeroshot 0 \
#    --root_path ./dataset/ETT-small/ \
#    --data_path $data_name.csv \
#    --model_id $data_name'_'$seq_len'_'$pred_len \
#    --model $model_name \
#    --data CI \
#    --features M \
#    --seq_len $seq_len \
#    --label_len $label_len \
#    --pred_len $pred_len \
#    --patch_len $patch_len \
#    --stride $stride \
#    --c_in 1 \
#    --e_layers 3 \
#    --d_layers 3 \
#    --percent $percent \
#    --train_epochs 20 \
#    --pretrain_epochs 10 \
#    --batch_size 128 \
#    --des 'Exp' \
#    --domain_len 128 \
#    --d_model 256 \
#    --learning_rate 1e-4 \
#    --head_type prediction \
#    --num_workers 10 \
#    --patience 6 \
#    --use_multi_gpu \
#    --itr 1 2>&1 | tee -a "logs/Few-shot/${model_name}_${data_name}_${seq_len}_${pred_len}_${percent}_is_fewshot.log"
#done
#done
##    --itr 1 >logs/Few-shot/$model_name'_'$data_name'_'$seq_len'_'$pred_len'_'$percent'_is_fewshot.log'
##原始的最后一行

# './dataset/ETT-small/ETTh1.csv'
for percent in 5
do
  for pred_len in 96 192 336
  do
    log_file="logs/Few-shot/${model_name}_${data_name}_${seq_len}_${pred_len}_${percent}_is_fewshot.log"
    mkdir -p "$(dirname "$log_file")"

    torchrun --nnodes=1 --nproc_per_node=1 --master_port=29502 run.py \
      --task_name long_term_forecast \
      --is_pretraining 0 \
      --is_training 1 \
      --is_zeroshot 0 \
      --root_path "./dataset/ETT-small/${data_name}/" \
      --data_path "$data_name.csv" \
      --model_id "${data_name}_${seq_len}_${pred_len}" \
      --model "$model_name" \
      --data CI \
      --features M \
      --seq_len "$seq_len" \
      --label_len "$label_len" \
      --pred_len "$pred_len" \
      --patch_len "$patch_len" \
      --stride "$stride" \
      --c_in 1 \
      --e_layers 3 \
      --d_layers 3 \
      --percent "$percent" \
      --train_epochs 20 \
      --pretrain_epochs 10 \
      --batch_size 128 \
      --des 'Exp' \
      --domain_len 128 \
      --d_model 256 \
      --learning_rate 1e-3 \
      --warmup_steps 10000 \
      --lradj constant_with_warmup \
      --head_type prediction \
      --num_workers 10 \
      --patience 6 \
      --use_multi_gpu \
      --itr 1 2>&1 | tee "$log_file"
  done
done