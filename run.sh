#!/usr/bin/env bash
set -euo pipefail

task_name=""
cuda_device=0
run_dir_name="output"
seed=42
batch_size=16
model_name="meta-llama/Llama-2-7b-hf"
model_path=""

low_rank_dimension=""
user_low_rank_dimension=""
intervene_layer=""
positions=""
stage2_max_epoch=""

stage1_max_epoch=3
stage1_lr=1e-4
stage1_weight_decay=1e-2
stage1_warmup_ratio=0.1
stage2_lr=1e-4
stage2_weight_decay=1e-2
stage2_warmup_ratio=0.1

while [[ $# -gt 0 ]]; do
    case $1 in
        --task_name=*) task_name="${1#*=}"; shift ;;
        --cuda_device=*) cuda_device="${1#*=}"; shift ;;
        --run_dir_name=*) run_dir_name="${1#*=}"; shift ;;
        --seed=*) seed="${1#*=}"; shift ;;
        --batch_size=*) batch_size="${1#*=}"; shift ;;
        --model_name=*) model_name="${1#*=}"; shift ;;
        --model_path=*) model_path="${1#*=}"; shift ;;
        --low_rank_dimension=*) low_rank_dimension="${1#*=}"; shift ;;
        --user_low_rank_dimension=*) user_low_rank_dimension="${1#*=}"; shift ;;
        --intervene_layer=*) intervene_layer="${1#*=}"; shift ;;
        --positions=*) positions="${1#*=}"; shift ;;
        --max_epoch=*) stage2_max_epoch="${1#*=}"; shift ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
done

if [[ -z "$task_name" ]]; then
    echo "--task_name is required"
    exit 1
fi

share_weights="--share_weights"
update_local=1
use_alpha=0
data_type="user_top_100_history"

case "$task_name" in
    movie_tagging)
        : ${low_rank_dimension:=32}
        : ${user_low_rank_dimension:=4}
        : ${intervene_layer:="14;15"}
        : ${positions:="f7+l7"}
        : ${stage2_max_epoch:=4}
        task_id="LaMP_2M"
        ;;
    news_categorize)
        : ${low_rank_dimension:=16}
        : ${user_low_rank_dimension:=32}
        : ${intervene_layer:="14;15;16"}
        : ${positions:="f7+l7"}
        : ${stage2_max_epoch:=6}
        task_id="LaMP_2N"
        ;;
    news_headline)
        : ${low_rank_dimension:=32}
        : ${user_low_rank_dimension:=4}
        : ${intervene_layer:="14;15;16"}
        : ${positions:="l7"}
        : ${stage2_max_epoch:=4}
        task_id="LaMP_4"
        ;;
    *)
        echo "Unsupported task_name: $task_name"
        exit 1
        ;;
esac

combined_run_dir="./${run_dir_name}/${task_name}/lr=${low_rank_dimension}_ulr=${user_low_rank_dimension}_il=${intervene_layer}_pl=${positions}_ul=${update_local}_ua=${use_alpha}"
stage1_dir="${combined_run_dir}/task_reft"
stage2_dir="${combined_run_dir}/perfit_data_type=${data_type}_ep=${stage2_max_epoch}_seed=${seed}"
result_dir="${combined_run_dir}/result_data_type=${data_type}_ep=${stage2_max_epoch}_seed=${seed}"
task_reft_ckpt="${stage1_dir}/ckpt/k0-${task_name}-${task_name}-task_reft_ckpt"

mkdir -p "${stage1_dir}" "${stage2_dir}" "${result_dir}"

export CUDA_VISIBLE_DEVICES="${cuda_device}"
export HF_HOME="$(pwd)/.hf_eval_cache"
export HF_MODULES_CACHE="$(pwd)/.cache_hf_modules"
export HF_EVALUATE_OFFLINE=1

if [[ ! -d "${task_reft_ckpt}" ]]; then
    python3 train/stage1_train.py                 --task_name "${task_name}"                 --model_name "${model_name}"                 --model_path "${model_path}"                 --run_dir "${stage1_dir}"                 --batch_size "${batch_size}"                 --max_epoch "${stage1_max_epoch}"                 --seed "${seed}"                 --low_rank_dimension "${low_rank_dimension}"                 --user_low_rank_dimension "${user_low_rank_dimension}"                 --intervene_layer "${intervene_layer}"                 --positions "${positions}"                 --learning_rate "${stage1_lr}"                 --weight_decay "${stage1_weight_decay}"                 --warmup_ratio "${stage1_warmup_ratio}"                 --update_local "${update_local}"                 --use_alpha "${use_alpha}"                 ${share_weights}
else
    echo "Reuse stage-1 checkpoint: ${task_reft_ckpt}"
fi

python3 train/stage2_train.py             --task_name "${task_name}"             --model_name "${model_name}"             --model_path "${model_path}"             --task_reft "${task_reft_ckpt}"             --run_dir "${stage2_dir}"             --data_type "${data_type}"             --batch_size "${batch_size}"             --max_epoch "${stage2_max_epoch}"             --seed "${seed}"             --learning_rate "${stage2_lr}"             --weight_decay "${stage2_weight_decay}"             --warmup_ratio "${stage2_warmup_ratio}"             --intervene_layer "${intervene_layer}"             --positions "${positions}"             ${share_weights}

python3 ./eval/eval_task.py             --golds_json "./data/${task_name}/${data_type}_label.json"             --preds_json "${stage2_dir}/predictions.json"             --task_name "${task_id}"             --output_file "${result_dir}/${data_type}_all.json"

echo "Result file: ${result_dir}/${data_type}_all.json"
