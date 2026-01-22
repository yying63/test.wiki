# 事故认定书开发文档

## 一. 引言

本⽂档旨在介绍基于k100环境的事故认定书抽取⼤模型全流程复现⽅案，涵盖模型训练、推理服务部署与测评等环节。⽤⼾可依照本说明实现完整管道的快速复现，从⽽⾼效开展⼤模型的训练与推理⼯作。

## 二. 流程

本⼩节将系统阐述在k100环境下实现事故认定书抽取⼤模型的完整流程，内容涵盖训练、推理与测评的具体步骤，并详细说明镜像启动⽅式、脚本参数设置及含义、配置⽅法以及模型存放路径等关键要点。

### 1. 训练

在模型训练阶段，依托Swift框架，基于297条事故认定书数据和3000条医疗表单数据开展单机多卡训练，重点阐述镜像启动、多卡配置⽅法及训练完成后权重合并的完整流程。

#### 1.1 启动swift镜像

进⼊k100服务器后，需要启动训练框架的Docker镜像以进⾏操作。当前服务器上的Docker镜像已处于挂载状态，⽆需重复启动，可直接通过命令`docker exec -it swifttorch241 bash`进⼊镜像环境。  
如需重新启动镜像并重新挂载数据及模型⽬录，应先停⽌并删除已有镜像【docker stop <IMAGE ID> && docker rm <IMAGE ID>】，然后在启动命令中修改-v参数后的⽬录路径即可。

``` bash
docker run -id --network=host --name=swifttorch241 --privileged --device=/dev/kfd --device=/dev/dri --device=/dev/mkfd --ipc=host --shm-size=256G --group-add video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined -u root --ulimit stack=-1:-1 --ulimit memlock=-1:-1 -v /data/docker-hub-picc/LLaMA-Factory-main/scjds-v4-250813/:/home/scjds-v4-250813 swift:torch2.4.1 /bin/bash
```

#### 1.2 训练

在开始训练前，先通过命令`docker exec -it swifttorch241 bash`进⼊Docker镜像， 再执⾏`cd /data/code-workspace/rds-extract-v1/train_script`进⼊指定⽬录，最后运⾏`bash rds_sft.sh`即可启动 训练。（详细的run_sft_ds训练脚本如下所⽰）
``` bash
#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# author: Gao
# purpose: Run LoRA SFT with Deepspeed (ROCm/AMD) using swift.cli.sft
# usage: bash run_sft_ds.sh

set -euo pipefail

# 模型、数据
MODEL_DIR=${MODEL_DIR:-/data/code-workspace/model_and_data/Qwen2___5-VL-3B-Instruct}
DATASET_1=${DATASET_1:-/data/code-workspace/rds-extract/datasets/picc_train_data/rds_picc.json}

# 参数
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
NUM_EPOCHS=${NUM_EPOCHS:-4}
PER_DEV_TRAIN_BS=${PER_DEV_TRAIN_BS:-1}
PER_DEV_EVAL_BS=${PER_DEV_EVAL_BS:-1}
LR=${LR:-2e-5}
LORA_RANK=${LORA_RANK:-8}
LORA_ALPHA=${LORA_ALPHA:-16}
TARGET_MODULES=${TARGET_MODULES:-q_proj k_proj v_proj o_proj}
GRAD_ACC=${GRAD_ACC:-2}
EVAL_STEPS=${EVAL_STEPS:-500}
SAVE_STEPS=${SAVE_STEPS:-500}
SAVE_LIMIT=${SAVE_LIMIT:-2}
LOGGING_STEPS=${LOGGING_STEPS:-10}
MAX_LENGTH=${MAX_LENGTH:-8192} # 6148 8192
IMAGE_MAX_PIXELS=${IMAGE_MAX_PIXELS:-1845056} # 2845056
WARMUP_RATIO=${WARMUP_RATIO:-0.1}
DL_NUM_WORKERS=${DL_NUM_WORKERS:-4}

# Deepspeed配置参数地址
DS_CONFIG=${DS_CONFIG:-/data/docker-hub-picc/LLaMA-Factory-main/examples/deepspeed/ds_z3_config.json}

# 输出地址
OUTPUT_DIR=${OUTPUT_DIR:-/data/code-workspace/model_and_data/checkpoints/rds-20251224/}
MODEL_AUTHOR=${MODEL_AUTHOR:-swift}
MODEL_NAME=${MODEL_NAME:-Qwen2.5-3B-vl-sft}

# 日志目录
LOG_DIR=${LOG_DIR:-${OUTPUT_DIR}/logs}

[[ -d "${MODEL_DIR}" ]] || { echo "[ERR] MODEL_DIR 不存在: ${MODEL_DIR}"; exit 1; }
[[ -f "${DATASET_1}" ]] || { echo "[ERR] DATASET_1 不存在: ${DATASET_1}"; exit 1; }
[[ -f "${DS_CONFIG}" ]] || { echo "[ERR] Deepspeed 配置不存在: ${DS_CONFIG}"; exit 1; }

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

TS=$(date +"%Y%m%d-%H%M%S")
LOGFILE="${LOG_DIR}/train_${TS}.log"

echo "==== Launch Deepspeed SFT ===="
echo "MODEL_DIR=${MODEL_DIR}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "LOGFILE=${LOGFILE}"
echo "=============================="

CMD=(
  env HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  deepspeed
  --num_gpus=8
  --module swift.cli.sft
  --model "${MODEL_DIR}"
  --train_type lora
  --dataset "${DATASET_1}"
  --torch_dtype "${TORCH_DTYPE}"
  --num_train_epochs "${NUM_EPOCHS}"
  --per_device_train_batch_size "${PER_DEV_TRAIN_BS}"
  --per_device_eval_batch_size "${PER_DEV_EVAL_BS}"
  --learning_rate "${LR}"
  --lora_rank "${LORA_RANK}"
  --lora_alpha "${LORA_ALPHA}"
  --target_modules q_proj k_proj v_proj o_proj
  --gradient_accumulation_steps "${GRAD_ACC}"
  --eval_steps "${EVAL_STEPS}"
  --save_steps "${SAVE_STEPS}"
  --save_total_limit "${SAVE_LIMIT}"
  --logging_steps "${LOGGING_STEPS}"
  --max_length "${MAX_LENGTH}"
  --max_pixels "${IMAGE_MAX_PIXELS}"
  --output_dir "${OUTPUT_DIR}"
  --warmup_ratio "${WARMUP_RATIO}"
  --attn_impl sdpa  # eager sdpa flash_attn
  --dataloader_num_workers "${DL_NUM_WORKERS}"
  --model_author "${MODEL_AUTHOR}"
  --model_name "${MODEL_NAME}"
  --deepspeed "${DS_CONFIG}"
)

# 默认后台运行
RUN_BG=${RUN_BG:-1}

# 根据RUN_BG决定是否后台运行
if [[ "${RUN_BG}" == "1" ]]; then
  nohup "${CMD[@]}" > "${LOGFILE}" 2>&1 &
  PID=$!
  echo "[OK] Swift-sft已后台启动，PID=${PID}"
  echo "[LOG] tail -f ${LOGFILE}"

  # tail -f ${LOGFILE}
else
  set -x
  "${CMD[@]}" 2>&1 | tee -a "${LOGFILE}"
  set +x
fi

echo "==== Done. Logs: ${LOGFILE} ===="

```

**下面针对脚本中的参数进行说明：**
1. **模型、数据、配置文件路径配置:**
- MODEL_DIR：（默认：/data/code-workspace/model_and_data/Qwen2___5-VL-3B-Instruct）预训练基座模型存放根目录。
- DATASET_1：（默认：/data/code-workspace/model_and_data/modelscope/alpaca-gpt4-data-zh/alpaca-gpt4-data-zh.json）训练数据集文件路径。
- DS_CONFIG：（默认：/data/docker-hub-picc/LLaMA-Factory-main/examples/deepspeed/ds_z3_config.json）Deepspeed分布式训练配置文件路径。
- OUTPUT_DIR：（默认：/data/code-workspace/model_and_data/checkpoints/rds-20251224/）训练产出物（权重、检查点）输出根目录。
- LOG_DIR：（默认：${OUTPUT_DIR}/logs）训练日志存放目录。

2. **微调相关配置:**
- TORCH_DTYPE：（默认：bfloat16）模型训练的张量数据精度类型。
- LORA_RANK：（默认：8）LoRA微调的秩，控制适配器维度大小。
- LORA_ALPHA：（默认：16）LoRA缩放系数，平衡适配器更新幅度。
- TARGET_MODULES：（默认：q_proj k_proj v_proj o_proj）注入LoRA适配器的目标模型模块。
- MAX_LENGTH：（默认：8192）单条样本的最大文本序列长度，超长内容会被截断。
- IMAGE_MAX_PIXELS：（默认：1845056）多模态训练的输入图片最大像素值限制。

3. **训练流程控制相关配置:**
- NUM_EPOCHS：（默认：4）模型训练的总轮次。
- PER_DEV_TRAIN_BS：（默认：1）单卡训练批次大小。
- PER_DEV_EVAL_BS：（默认：1）单卡评估批次大小。
- LR：（默认：2e-5）模型训练学习率。
- GRAD_ACC：（默认：2）梯度累积步数。
- EVAL_STEPS：（默认：500）训练评估间隔步数。
- SAVE_STEPS：（默认：500）模型权重保存间隔步数。
- SAVE_LIMIT：（默认：2）最大保留的权重检查点数量。
- LOGGING_STEPS：（默认：10）训练日志打印间隔步数。
- WARMUP_RATIO：（默认：0.1）学习率预热占总训练步数的比例。
- DL_NUM_WORKERS：（默认：4）数据集加载的工作线程数。

4. **分布式/设备相关配置:**
- HIP_VISIBLE_DEVICES：（默认：0,1,2,3,4,5,6,7）ROCm/AMD环境指定使用的显卡编号。
- attn_impl：（默认：sdpa）注意力机制实现方式，可选 eager/sdpa/flash_attn。

5. **运行方式：**
- RUN_BG：（默认：1）脚本运行方式，1为后台运行，0为前台运行。

6. **模型元信息配置：**
- MODEL_AUTHOR：（默认：swift）微调后模型的作者标识。
- MODEL_NAME：（默认：Qwen2.5-3B-vl-sft）微调后模型的名称标识。

#### 1.3 合并权重

训练完成后，进⼊`/data/code-workspace/rds-extract-v1/train_script`执⾏权重合并（ merge_lora.sh ）。具体操作为：先进⼊`/data/code-workspace/rds-extract-v1/train_script`⽬录，编辑`merge_lora.sh`脚本，将其中的`ADAPTER_DIR`修改为最新⽣成的checkpoint路径，并根据需要调整 `OUTPUT_DIR`等参数，最后运⾏`bash merge_lora.sh`即可完成模型合并。以下为完整的合并脚本。
``` bash

#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# author: Gao
# purpose: Merge LoRA adapter into base model weights using swift export
# usage: bash merge_lora.sh

set -euo pipefail

export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-2}

# base模型地址
MODEL_DIR=${MODEL_DIR:-/data/code-workspace/model_and_data/Qwen2___5-VL-3B-Instruct}

# LoRA adapter checkpoint
ADAPTER_DIR=${ADAPTER_DIR:-/data/code-workspace/model_and_data/checkpoints/rds/v1-20251222-134635/checkpoint-820}

# 输出合并后目录
OUTPUT_DIR=${OUTPUT_DIR:-/data/code-workspace/model_and_data/merge_model/rds_3b/}
MODEL_AUTHOR=${MODEL_AUTHOR:-swift}
MODEL_NAME=${MODEL_NAME:-rds-3b}

LOG_DIR=${LOG_DIR:-/data/code-workspace/model_and_data/logs}

mkdir -p  "${LOG_DIR}"

TS=$(date +"%Y%m%d-%H%M%S")
LOGFILE="${LOG_DIR}/merge_${TS}.log"

echo "==== Start merging LoRA into base model ===="
echo "MODEL_DIR:   ${MODEL_DIR}"
echo "ADAPTER_DIR: ${ADAPTER_DIR}"
echo "OUTPUT_DIR:  ${OUTPUT_DIR}"
echo "LOGFILE:     ${LOGFILE}"
echo "============================================"

CMD=(
  swift export
  --model "${MODEL_DIR}"
  --adapter "${ADAPTER_DIR}"
  --merge_lora true
  --torch_dtype bfloat16
  --output_dir "${OUTPUT_DIR}"
  --max_length 22000
  --model_author "${MODEL_AUTHOR}"
  --model_name "${MODEL_NAME}"
)

set -x
"${CMD[@]}" 2>&1 | tee -a "${LOGFILE}"
set +x

echo "==== Done. Logs: ${LOGFILE} ===="


```

**下面针对脚本中的参数进行说明：**
1. **模型、适配器、配置文件路径配置:**
- MODEL_DIR：（默认：/data/code-workspace/model_and_data/Qwen2___5-VL-3B-Instruct）待合并的基座模型存放根目录。
- ADAPTER_DIR：（默认：/data/code-workspace/model_and_data/checkpoints/rds/v1-20251222-134635/checkpoint-820）训练完成的LoRA适配器权重检查点目录。
- OUTPUT_DIR：（默认：/data/code-workspace/model_and_data/merge_model/rds_3b/）合并后完整模型权重的输出保存目录。
- LOG_DIR：（默认：/data/code-workspace/model_and_data/logs）合并过程日志文件的存放目录。
- LOGFILE：（默认：${LOG_DIR}/merge_年月日-时分秒.log）合并日志文件完整路径，按时间自动命名，避免日志覆盖。

2. **模型合并相关配置:**
- TORCH_DTYPE：（默认：bfloat16）合并后模型的张量数据精度类型。
- merge_lora：（默认：true）是否执行将LoRA适配器权重合并至基座模型的核心开关，固定为true。
- max_length：（默认：22000）合并后模型支持的最大文本序列长度。

3. **设备相关配置:**
- HIP_VISIBLE_DEVICES：（默认：2）ROCm/AMD显卡环境指定执行合并任务的显卡编号。

4. **模型元信息配置:**
- MODEL_AUTHOR：（默认：swift）合并后模型的作者标识信息。
- MODEL_NAME：（默认：rds-3b）合并后模型的名称标识信息。


### 2. 启动推理服务

模型训练完成后，需要以服务挂载的⽅式将⼤模型接⼊业务场景。这⾥基于 vLLM 框架，实现模型的并发处理与显存资源管理，主要包括镜像启动和服务启动两个环节。

#### 2.1 编辑启动推理服务的脚本
退出docker镜像，执行命令进入目录`cd /data/code-workspace/rds-extract-v1/`，编辑启动脚本`start_rds.sh`，将model_path地址改为1.3中合并权重后的地址
``` bash
model_name='rds-3b'
model_path='/data/code-workspace/model_and_data/merge_model/rds_3b'
port=12022

if [ ! -d "$model_path" ]; then
  echo "model_path not exist"
  exit -1
fi

docker_name=$model_name"-"$port
# 默认在运行目录下创建日志目录
log_dir=`pwd`"/logs/log_"$docker_name
if [ ! -d "$log_dir" ]; then
  mkdir -p $log_dir
fi

docker run -it -d --name $docker_name -p $(($port))-$(($port+2)):7711-7713 --shm-size=16G \
        --device=/dev/kfd --device=/dev/dri/ --device=/dev/mkfd \
        --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
        -e NCCL_P2P_LEVEL=PXB \
        -e LD_LIBRARY_PATH=/usr/local/lib/python3.10/site-packages/torch/lib/:/opt/dtk/hip/lib:/opt/dtk/llvm/lib:/opt/dtk/lib:/opt/dtk/lib64:/opt/hyhal/lib:/opt/hyhal/lib64:/opt/dtk-24.04.3/hip/lib:/opt/dtk-24.04.3/llvm/lib:/opt/dtk-24.04.3/lib:/opt/dtk-24.04.3/lib64:/opt/hyhal/lib:/opt/hyhal/lib64:/usr/local/lib/:/usr/local/lib64/:/opt/mpi/lib:/opt/hwloc/lib:/usr/local/lib/python3.10/site-packages/torch/lib/:/opt/dtk/hip/lib:/opt/dtk/llvm/lib:/opt/dtk/lib:/opt/dtk/lib64:/opt/hyhal/lib:/opt/hyhal/lib64:/opt/dtk-24.04.3/hip/lib:/opt/dtk-24.04.3/llvm/lib:/opt/dtk-24.04.3/lib:/opt/dtk-24.04.3/lib64:/opt/hyhal/lib:/opt/hyhal/lib64:/usr/local/lib/:/usr/local/lib64/:/opt/mpi/lib:/opt/hwloc/lib \
        -v /root/upload/:/upload -v /opt/hyhal:/opt/hyhal -v /data:/data\
        -v $model_path:/models -v $log_dir:/opt/uniscale-inference-server/log \
        image.sourcefind.cn:5000/dcu/admin/base/vllm:0.9.2-ubuntu22.04-dtk25.04.2-py3.10_uniscale \
        python /opt/uniscale-inference-server/docker_start.py  \
        --model_name $model_name    \
        --model_path /models \
        --system_default_prompt "你是一个乐于助人、受人尊重且诚实的助手。请你提供专业、有逻辑、内容真实、有价值的详细回复。" \
        --prompt_type 'unigpt-chat-v7a' \
        --max_len 10240     \
        --prompt_len 8192  \
        --tp 2        \
        --do_sample False                          \
        --repetition_penalty 1.05    \
        --temperature 0.2            \
        --top_p 0.95                    \
        --max_concurrent 10         \
        --backend 'vllm'             \
        --port $port \
        --gpu_ids '"6,7"' \
        #--splitfuse_num 256      \


```


**下面针对脚本中的参数进行说明：**
1. **基础模型与端口核心配置:**
- model_name：（默认：rds-3b）启动服务的模型名称标识，用于命名容器和标识服务。
- model_path：（默认：/data/code-workspace/model_and_data/merge_model/rds_3b）合并后完整模型权重的存放绝对路径。
- port：（默认：12022）模型推理服务对外暴露的主端口号。

2. **容器与日志目录配置:**
- docker_name：（默认：${model_name}-${port}）docker容器的名称，由模型名+端口号拼接生成，唯一标识容器。
- log_dir：（默认：当前运行目录/logs/log_${docker_name}）模型推理服务的日志存放目录，自动创建，与容器名绑定。

3. **Docker容器运行环境配置:**
- --shm-size=16G：（默认：16G）容器的共享内存大小配置，保障大模型推理的内存交互效率。
- --device：（默认：/dev/kfd、/dev/dri/、/dev/mkfd）挂载AMD/DCU显卡相关硬件设备，ROCm环境必备。
- --cap-add=SYS_PTRACE：（默认：生效）添加容器系统权限，允许进程调试跟踪，保障服务运行权限。
- --security-opt seccomp=unconfined：（默认：生效）关闭容器的安全限制策略，适配AMD显卡驱动运行。
- -e NCCL_P2P_LEVEL=PXB：（默认：PXB）设置分布式通信的P2P传输级别，优化多卡通信效率。
- -e LD_LIBRARY_PATH：（默认：超长系统库路径）指定容器内依赖的系统库、ROCm/DCU驱动库、torch库等加载路径。
- -v 挂载目录：（默认：多目录挂载）本地目录与容器内目录映射，包含上传目录、驱动目录、数据根目录、模型目录、日志目录。

4. **镜像与启动脚本配置:**
- 镜像地址：（默认：image.sourcefind.cn:5000/dcu/admin/base/vllm:0.9.2-ubuntu22.04-dtk25.04.2-py3.10_uniscale）运行推理服务的基础docker镜像，适配AMD DCU+VLLM推理框架。
- 启动脚本：（默认：python /opt/uniscale-inference-server/docker_start.py）容器内启动推理服务的核心执行脚本。

5. **模型推理服务核心配置:**
- --model_name：（默认：${model_name}）容器内指定的模型名称，与外部变量一致。
- --model_path：（默认：/models）容器内映射后的模型权重路径，对应本地model_path。
- --system_default_prompt：（默认：你是一个乐于助人、受人尊重且诚实的助手。请你提供专业、有逻辑、内容真实、有价值的详细回复。）模型对话的系统默认提示词，定义模型的角色与回复准则。
- --prompt_type：（默认：unigpt-chat-v7a）对话的prompt模板格式类型，适配统一的对话格式。
- --max_len：（默认：10240）模型推理的总序列最大长度（输入+输出）。
- --prompt_len：（默认：8192）模型推理的最大输入提示词序列长度。

6. **分布式推理与硬件配置:**
- --tp：（默认：2）模型的张量并行数，指定多卡推理时的模型分片数量，与gpu_ids数量匹配。
- --gpu_ids：（默认："6,7"）指定推理服务使用的显卡编号，AMD/DCU显卡id，与张量并行数对应。
- --splitfuse_num：（默认：注释状态/256）可选配置，模型推理的分片融合数量，优化推理速度（当前未启用）。

7. **模型生成采样策略配置:**
- --do_sample：（默认：False）是否开启采样生成，False为贪心解码，生成结果确定性强；True为随机采样，结果多样性高。
- --repetition_penalty：（默认：1.05）重复惩罚系数，抑制模型生成重复内容，数值越大惩罚越强。
- --temperature：（默认：0.2）生成温度系数，控制生成结果的随机性，数值越小结果越确定，越大越多样。
- --top_p：（默认：0.95）采样的核采样阈值，仅选取累计概率≥0.95的token进行采样，平衡多样性与合理性。

8. **服务性能与限流配置:**
- --max_concurrent：（默认：10）服务支持的最大并发请求数，限制同时处理的推理请求量，防止显卡过载。
- --backend：（默认：vllm）指定推理服务的后端框架，固定为vllm（高性能大模型推理框架）。
- --port：（默认：${port}）容器内映射的服务端口，与外部暴露的主端口一致。


#### 2.2 删除历史推理docker容器并启动推理服务
根据2.1中脚本中的docker_name，执行`docker ps -a`查询是否有已存在的docker容器，若有，执行`docker rm -f 容器名称`删除。  
执行`bash start_rds.sh`启动推理服务。脚本将启动一个docker容器，并执行python脚本启动推理服务。服务日志目录为`./logs/log_rds-3b-12055`（根据启动的docker名称生成）。或执行`docker logs -f 容器名称`直接输出日志。


**终端发送下⾯的请求，查看服务是否启⽤成功：**
注：需要修改对应的model参数
``` bash
curl http://127.0.0.1:12022/v1/chat/completions   -H "Content-Type: application/json"   -H "Authorization: Bearer sk-xxx"   -d '{    "model": "rds-3b",    "messages": [{"role":"user","content":"你好，你是谁"}]  }'
```

### 3. 启动测评流程
#### 3.1 启动uniext镜像
进⼊k100服务器后，需要启动测评代码的docker镜像，具体命令如下所⽰。当前服务器上的uniext的docker镜像已经处于挂载状态，可直接通过【docker exec -it uniext bash】进⼊环境。
``` bash
docker run -id --network=host --name=uniext --privileged --device=/dev/kfd --device=/dev/dri --device=/dev/mkfd --ipc=host --shm-size=256G --group-add video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined -u root --ulimit stack=-1:-1 --ulimit memlock=-1:-1 -v /opt/hyhal:/opt/hyhal:ro -v /data:/data uni-ext:v1.0-v250530 /bin/bash
```

#### 3.2 启动判决书抽取脚本
本脚本⽤于调⽤基于 vLLM 部署的事故认定书抽取服务，并完成输⼊预处理与输出后处理。预处理负责将带抽取的数据封装为规范化的模型提⽰词（prompt）；后处理则结合正则规则进⾏结果校正与 JSON 解析，实现结构化输出的稳定产出。  
具体操作为：进⼊`cd /data/code-workspace/rds-extract-v1/eval/`⽬录，编辑`start_rds_extract.sh`⽂件，将其中的`EVAL_JSON、SHCEMA、OUTPUT_JSON、BASE_URL`修改为前序步骤中的地址。随后执⾏`bash start_rds_extract.sh`启动抽取服务，日志在`./logs`目录下，抽取结果在`./output`目录下。

完整脚本如下：
``` bash
#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# author: lrq
# purpose: Run RDS extract evaluation
# usage: bash run_extract.sh

set -euo pipefail

######################################
# 参数（支持环境变量覆盖）
######################################

PYTHON=${PYTHON:-python3}
SCRIPT_PATH=${SCRIPT_PATH:-rds_extract.py}

EVAL_JSON=${EVAL_JSON:-/data/code-workspace/rds-extract-v1/datasets/eval/eval_unisound/eval_.json}
SCHEMA=${SCHEMA:-/data/code-workspace/rds-extract-v1/schemas/sample_schema.json}
OUTPUT_JSON=${OUTPUT_JSON:-/data/code-workspace/rds-extract-v1/eval/output/rds_eval_output.json}

BASE_URL=${BASE_URL:-http://127.0.0.1:12055/v1}
MODEL_NAME=${MODEL_NAME:-rds-3b}

MAX_SAMPLES=${MAX_SAMPLES:-""}        # 为空表示 None
MAX_CONCURRENCY=${MAX_CONCURRENCY:-4}
MAX_TOKENS=${MAX_TOKENS:-8192}

######################################
# 日志
######################################

LOG_DIR=${LOG_DIR:-./logs}
mkdir -p "${LOG_DIR}"

TS=$(date +"%Y%m%d-%H%M%S")
LOGFILE="${LOG_DIR}/extract_${TS}.log"

######################################
# 参数校验
######################################

[[ -f "${SCRIPT_PATH}" ]] || { echo "[ERR] Script not found: ${SCRIPT_PATH}"; exit 1; }
[[ -f "${EVAL_JSON}" ]] || { echo "[ERR] eval_json not found: ${EVAL_JSON}"; exit 1; }
[[ -f "${SCHEMA}" ]] || { echo "[ERR] schema not found: ${SCHEMA}"; exit 1; }

######################################
# 组装命令
######################################

CMD=(
  ${PYTHON} ${SCRIPT_PATH}
  --eval_json "${EVAL_JSON}"
  --schema "${SCHEMA}"
  --output_json "${OUTPUT_JSON}"
  --base_url "${BASE_URL}"
  --model_name "${MODEL_NAME}"
  --max_concurrency "${MAX_CONCURRENCY}"
  --max_tokens "${MAX_TOKENS}"
)

# max_samples 只有在不为空时才加
if [[ -n "${MAX_SAMPLES}" ]]; then
  CMD+=( --max_samples "${MAX_SAMPLES}" )
fi

######################################
# 启动方式（默认后台）
######################################

RUN_BG=${RUN_BG:-1}

echo "==== Launch RDS Extract ===="
echo "CMD: ${CMD[*]}"
echo "LOGFILE: ${LOGFILE}"
echo "==========================="

if [[ "${RUN_BG}" == "1" ]]; then
  nohup "${CMD[@]}" > "${LOGFILE}" 2>&1 &
  PID=$!
  echo "[OK] Extract task started in background. PID=${PID}"
  echo "[LOG] tail -f ${LOGFILE}"
else
  "${CMD[@]}" 2>&1 | tee -a "${LOGFILE}"
fi

echo "==== Done ===="
```

**下面针对脚本中的参数进行说明：**
1. **运行环境与脚本配置:**
- PYTHON：（默认：python3）执行脚本的python解释器命令。
- SCRIPT_PATH：（默认：rds_extract.py）执行评估任务的核心python脚本文件路径。

2. **数据文件路径配置:**
- EVAL_JSON：（默认：/data/code-workspace/rds-extract-v1/datasets/eval/eval_unisound/eval_.json）评估任务使用的测试数据集文件路径，json格式。
- SCHEMA：（默认：/data/code-workspace/rds-extract-v1/schemas/sample_schema.json）数据提取任务对应的schema结构化描述文件路径。
- OUTPUT_JSON：（默认：/data/code-workspace/rds-extract-v1/eval/output/rds_eval_output.json）评估任务完成后，结果输出的json文件路径。

3. **模型服务对接配置:**
- BASE_URL：（默认：http://127.0.0.1:12055/v1）模型推理服务的基础请求地址，对接大模型的api服务地址。
- MODEL_NAME：（默认：rds-3b）调用的推理服务端的模型名称标识。

4. **任务运行控制配置:**
- MAX_SAMPLES：（默认：空）本次评估最多运行的样本数量，为空则表示评估数据集中的全部样本。
- MAX_CONCURRENCY：（默认：4）评估任务的最大并发数，同时发起的推理请求数量。
- MAX_TOKENS：（默认：8192）调用模型时设置的最大token长度限制。

5. **日志相关配置:**
- LOG_DIR：（默认：./logs）评估任务日志文件的存放目录。
- LOGFILE：（默认：${LOG_DIR}/extract_年月日-时分秒.log）评估任务的日志文件完整路径，按启动时间自动命名。

6. **运行方式配置:**
- RUN_BG：（默认：1）脚本运行方式，1为后台nohup运行，0为前台运行。


#### 3.3 启动测评脚本，进行测评
进⼊`cd /data/code-workspace/rds-extract-v1/eval/`⽬录，编辑`start_metrics_v2.sh`⽂件，将其中的`TEST_FILE、PREDICTIONS_FILE`修改为前序步骤中的地址。随后执⾏`bash start_metrics_v2.sh`启动抽取服务，日志在`./logs`目录下，抽取结果在`./output`目录下。

完整脚本如下：
``` bash
#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# author: lrq
# purpose: Run RDS extract metrics evaluation
# usage: bash run_metrics_v2.sh

set -euo pipefail

######################################
# 参数（支持环境变量覆盖）
######################################

PYTHON=${PYTHON:-python3}
SCRIPT_PATH=${SCRIPT_PATH:-metrics_v2.py}

TEST_FILE=${TEST_FILE:-/data/code-workspace/rds-extract-v1/datasets/eval/eval_unisound/eval_.json}
PREDICTIONS_FILE=${PREDICTIONS_FILE:-/data/code-workspace/rds-extract-v1/eval/output/rds_eval_output.json}

######################################
# 日志
######################################

LOG_DIR=${LOG_DIR:-./logs}
mkdir -p "${LOG_DIR}"

TS=$(date +"%Y%m%d-%H%M%S")
LOGFILE="${LOG_DIR}/metrics_${TS}.log"

######################################
# 参数校验
######################################

[[ -f "${SCRIPT_PATH}" ]] || { echo "[ERR] Script not found: ${SCRIPT_PATH}"; exit 1; }
[[ -f "${TEST_FILE}" ]] || { echo "[ERR] test_file not found: ${TEST_FILE}"; exit 1; }
[[ -f "${PREDICTIONS_FILE}" ]] || { echo "[ERR] predictions_file not found: ${PREDICTIONS_FILE}"; exit 1; }

######################################
# 组装命令
######################################

CMD=(
  ${PYTHON} ${SCRIPT_PATH}
  --test_file "${TEST_FILE}"
  --predictions_file "${PREDICTIONS_FILE}"
)

######################################
# 启动方式（默认后台）
######################################

RUN_BG=${RUN_BG:-1}

echo "==== Launch Metrics Evaluation ===="
echo "CMD: ${CMD[*]}"
echo "LOGFILE: ${LOGFILE}"
echo "==================================="

if [[ "${RUN_BG}" == "1" ]]; then
  nohup "${CMD[@]}" > "${LOGFILE}" 2>&1 &
  PID=$!
  echo "[OK] Metrics task started in background. PID=${PID}"
  echo "[LOG] tail -f ${LOGFILE}"
else
  "${CMD[@]}" 2>&1 | tee -a "${LOGFILE}"
fi

echo "==== Done ===="

```

**下面针对脚本中的参数进行说明：**
1. **运行环境与脚本配置:**
- PYTHON：（默认：python3）执行当前脚本的python解释器命令。
- SCRIPT_PATH：（默认：metrics_v2.py）执行指标评估计算的核心python脚本文件路径。

2. **评估数据文件路径配置:**
- TEST_FILE：（默认：/data/code-workspace/rds-extract-v1/datasets/eval/eval_unisound/eval_.json）评估用的测试集标准答案文件路径，json格式。
- PREDICTIONS_FILE：（默认：/data/code-workspace/rds-extract-v1/eval/output/rds_eval_output.json）模型推理生成的预测结果文件路径，json格式。

3. **日志相关配置:**
- LOG_DIR：（默认：./logs）指标评估任务日志文件的存放目录。
- LOGFILE：（默认：${LOG_DIR}/metrics_年月日-时分秒.log）指标评估任务的日志文件完整路径，按启动时间自动命名，避免日志覆盖。

4. **运行方式配置:**
- RUN_BG：（默认：1）脚本运行方式，1为后台nohup运行，0为前台运行。



## 三. 模型性能对⽐报告
模型：Qwen2.5-VL-3B-Instruct
### 1. 整体精度对⽐
| 类别 | A100 平台  | K100 平台复现 | 插值 | 变化说明 |
|------|-------|-----------|------|---|
| 关键信息F1 | 0.9399 | 0.9511 | +0.0112 |  |
| 当事人及责任划分F1 | 0.9461 | 0.9446 | -0.0015 |   |
| **整体** | **0.9430** | **0.9479** | **+0.0039** | 整体精度持平  |

### 2. 各字段精度对比
| 字段名 | A100 平台 | K100 平台复现 |
|--------|-----------|-----------|
| 事故时间 | 1.0000 | 1.0000 |
| 交警大队 | 0.9565 | 1.0000 |
| 事故发生经过 | 0.9130 | 0.9565 |
| 事故地点.地点 | 1.0000 | 1.0000 |
| 事故地点.道路或村庄 | 0.8261 | 0.8261 |
| 事故地点.是否交叉口 | 0.9130 | 0.9565 |
| 当事人及责任划分.当事人 | 0.9457 | 0.9457 |
| 当事人及责任划分.性别 | 1.0000 | 1.0000 |
| 当事人及责任划分.身份证号 | 1.0000 | 1.0000 |
| 当事人及责任划分.交通工具 | 0.9442 | 0.9587 |
| 当事人及责任划分.承担责任 | 0.8406 | 0.8188 |


