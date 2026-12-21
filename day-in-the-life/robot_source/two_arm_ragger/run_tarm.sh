#!/bin/bash
# usage: bash run_tarm.sh <GPU> <OUT> [CAM=True/False] [CKPT name in ckpt/]   (/data01 hosts; 0058)
GPU=$1; OUT=$2; CAM=${3:-True}; CK=${4:-tarm_s0_ep60000.pth}; W=/data01/kagaram2/website_tarm; ENVP=/data01/kagaram2/ragger_rb/env
L=$(nvidia-smi --query-gpu=index,ecc.errors.uncorrected.volatile.total,memory.used --format=csv,noheader,nounits -i $GPU)
UUID=$(nvidia-smi --query-gpu=gpu_uuid --format=csv,noheader -i $GPU); APPS=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$UUID")
echo "$(hostname) $(date -u +%FT%TZ) gpu: $L apps=$APPS"
ECC=$(echo "$L" | awk -F', ' '{print $2}'); MEM=$(echo "$L" | awk -F', ' '{print $3}')
[ "$ECC" = "0" ] && [ "$APPS" = "0" ] && [ "$MEM" -lt 100 ] || { echo "ABORT: GPU $GPU not clean/idle"; exit 1; }
mkdir -p $OUT; cd $W/code
export CUDA_DEVICE_ORDER=PCI_BUS_ID TORCH_EXTENSIONS_DIR=/data01/kagaram2/ragger_rb/torch_ext_$(hostname -s) PYTHONNOUSERSITE=1 CPATH=/data01/kagaram2/ragger_rb/include LD_LIBRARY_PATH=$ENVP/lib PYTORCH_JIT=0 CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$W/code:$W/code/rl_games:/data01/kagaram2/ragger_rb/isaacgym/python   # Isaac Gym is not installed in the packed env (0041)
COMMON="task=AllegroKukaTwoArmsLSTM task/env=reorientation ++task.env.useSparseReward=False headless=True multi_gpu=False train.params.config.good_reset_boundary=0 task.env.goodResetBoundary=0 train.params.config.use_others_experience=none train.params.config.off_policy_ratio=1.0 train.params.config.expl_type=none train.params.config.expl_reward_type=none train.params.config.expl_reward_coef_scale=1.0 train.params.network.space.continuous.fixed_sigma=fixed train.params.config.mixed_precision=False"
FLAG="train.params.config.horizon_length=32 train.params.config.seq_length=32 ++train.params.config.posmask_keep=32 ++train.params.config.carry_steps=16 ++train.params.config.carry_train_all=True ++train.params.config.carry_critic_rows=kept ++train.params.config.carry_reseed_state=True train.params.config.clip_value=False ++train.params.config.posmask_adv_norm_global=True ++train.params.config.value_norm_trained_only=True"
TEST="seed=0 num_envs=1 test=True checkpoint=$W/ckpt/$CK ++train.params.config.player.deterministic=True ++train.params.config.player.games_num=4 ++task.env.enableCameraSensors=$CAM wandb_activate=False experiment=tarm_web_s0_ep60000 hydra.run.dir=$OUT/hydra"
echo "cmd: python -u $W/tarm_logger.py $OUT $COMMON $TEST $FLAG" > $OUT/cmd.txt
setsid nohup bash -c "$ENVP/bin/python -u $W/tarm_logger.py $OUT $COMMON $TEST $FLAG; echo EXIT_CODE \$?" > $OUT/run.log 2>&1 < /dev/null &
echo "launched pid $!"
