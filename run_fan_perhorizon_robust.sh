#!/bin/bash
# FAN_PerHorizon MoP 微调：无人值守自动重试 + 断点续训
# 训练若崩溃（非 0 退出码），自动等待后重启；训练脚本内已有断点续训，重启会从最近 checkpoint 继续。
set -o pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate myconda
cd ~/my_SEMPO

MAX_ATTEMPTS=30
RETRY_WAIT=60
LOG=logs/robust_run_FAN_PerHorizon.log

echo "=============================================================" >> $LOG
echo "robust runner(FAN_PerHorizon) 启动于 $(date '+%F %T')" >> $LOG

for attempt in $(seq 1 $MAX_ATTEMPTS); do
    echo "===== 第 $attempt 次启动 $(date '+%F %T') =====" >> $LOG
    bash scripts/time_series_forecatsing/pretrain/sempo_utsd_FAN_PerHorizon.sh
    code=$?
    echo "===== 第 $attempt 次结束，退出码=$code $(date '+%F %T') =====" >> $LOG
    if [ $code -eq 0 ]; then
        echo "训练正常结束" >> $LOG
        exit 0
    fi
    echo "训练异常退出(退出码=$code)，${RETRY_WAIT}s 后自动重试..." >> $LOG
    sleep $RETRY_WAIT
done

echo "达到最大重试次数($MAX_ATTEMPTS)，停止。$(date '+%F %T')" >> $LOG
exit 1
