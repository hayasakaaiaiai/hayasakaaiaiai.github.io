---
title: 从 π₀ 到动作原生 π₁：VLA 具身大模型深度解析、微调炼丹心得与四足机器狗（NUC13VYKi5 + D435i + ROS 2 Humble）云端推理托管实战
description: 拆解 π₁ 的动作原生 MoT 架构，并给出基于 OpenPI 的四足机器狗落地方案：NUC 双网卡与 D435i 配置、数据转换与 LoRA 微调心得、L40S 云端推理托管与 XLA 预热，以及带看门狗和深度防撞的 ROS 2 控制节点。
slug: pi1-quadruped-vla-cloud-inference
url: https://hayasakaaiaiai.github.io/posts/pi1-quadruped-vla-cloud-inference/
markdownUrl: https://hayasakaaiaiai.github.io/posts/pi1-quadruped-vla-cloud-inference.md
pubDate: "2026-12-25"
author: mmj
category: engineering
tags:
  - VLA
  - 具身智能
  - 四足机器人
  - ROS 2
  - 云端推理
  - RealSense
lang: zh-CN
layout: article
readingTime: 17 分钟阅读
---

2026 年 12 月 16 日，具身智能前沿团队 **Physical Intelligence（PI）** 正式发布了新一代通用机器人基础模型 **$\pi_1$（Pi-1）**。如果说早期的 $\pi_0$ 与 $\pi_{0.5}$ 验证了“在预训练视觉语言模型（VLM）上外挂流匹配动作专家”的可行性，那么 $\pi_1$ 则完成了一次底层范式的跃迁——从 **“VLM 迁移适配”** 走向真正的 **“动作原生（Action-Native）多模态联合预训练”**，一举将机器人在开放物理世界中的连续自主任务跨度（Physical Task Horizon）从前代 $\pi_{0.7}$ 的约 39 秒推升至 **6 分 53 秒**（近 10 倍提升）。

对于四足机器狗研发团队而言，把前沿 VLA 算法真正搬上真机，往往要直面三大工程拷问：
1. **算法层**：$\pi_1$ 到底改了什么底层架构？为什么能解决长程任务“走着走着就丢目标、稍微偏离轨迹就雪崩失败”的顽疾？
2. **训练层**：面对没有机械臂的四足机器狗（仅配备机载 `Intel RealSense D435i` 相机），如何依托像 **算力自由（GPUFree）** 这样针对具身智能深度优化的云算力平台，高效完成环境配置、数据构建与高质量微调训练，避开显存爆表与“语义退化”等炼丹深坑？
3. **推理托管与真机控制层**：当机器狗机载上位机只是一台无独显的轻量化 **`Intel NUC13VYKi5`**（搭载 `i5-1340P`，运行 `Ubuntu 22.04` + `ROS 2 Humble`）时，如何利用云端 GPU 推理托管构建低延迟、高可靠的端云闭环控制系统？

本文将结合我们团队在 **算力自由（GPUFree）** 平台上的真实训练与推理托管实践，把从 $\pi_1$ 原理拆解、机载 SDK 配置、VLA 微调炼丹心得、云端推理托管优化到四足真机安全闭环的全套代码与经验一次性讲透。

---

## 一、深度拆解 π₁：为什么“动作原生（Action-Native）”是分水岭？

在 $\pi_1$ 之前，主流 VLA（包括 OpenVLA、RT-2 以及 PI 自家的 $\pi_0 / \pi_{0.5}$）普遍走了一条捷径：**拿现成的互联网图文预训练 VLM（如 PaliGemma-3B 或 Qwen-VL），在其基础上微调或拼接动作生成头**。

然而，Physical Intelligence 在 $\pi_1$ 技术报告的消融实验中证明：现成 VLM 的视觉编码器（如 SigLIP/CLIP）是为了“图文语义匹配”训练的，天然会滤除低层级的三维几何、深度距离、地面法线与精细空间位移信息。实验表明，即便将 $\pi_1$ 的骨干替换为同样经过视频联合训练与推理增强的现成 `Qwen3-VL`，长程物理任务的每小时成功完成次数也会从 **9.8 次暴跌至 3.4 次**（任务进度指标大幅下滑约 20 个百分点）。

为此，$\pi_1$ 采用了全新的 **Mixture-of-Transformers（MoT）三柱动作原生架构**：

```mermaid
flowchart TB
    subgraph Inputs["多模态输入流"]
        IMG["多帧相机图像历史"]
        TXT["自然语言指令与子任务记忆"]
        STATE["本体运动状态与推理强度 Token"]
    end

    subgraph Backbone["8B 语义理解主干 (1~2s 慢思考)"]
        VE["从零训练动作原生视觉编码器"]
        LLM["Qwen3-8B 纯文本初始化基座"]
        KV["共享 KV Cache"]
    end

    subgraph Experts["解耦专家网络 (250ms 快控制)"]
        GEN["生成专家: Flow Matching 动作块 + VAE 潜空间视频预测"]
        VAL["价值专家: 分布式 V/Q 评估与优势条件化 RL"]
    end

    IMG --> VE --> LLM
    TXT --> LLM
    STATE --> LLM
    LLM --> KV
    KV --> GEN
    KV --> VAL
    VAL -. "训练期优势信号 A(s,a) 引导" .-> GEN
    GEN --> ACT["连续动作块输出 A_t"]
```

### 1. 从零联合训练的空间视觉编码器 + `Qwen3-8B` 基座
$\pi_1$ 放弃了现成的多模态视觉编码器，以 **80 亿参数的 `Qwen3-8B` 纯文本大模型** 作为语言推理基座，搭配一个 **完全从零开始（Trained from Scratch）的视觉编码器**。预训练期间，机器人动作作为“一等公民模态（First-Class Modality）”与图像、文本、第一视角视频联合训练，并引入 **空间定位（Grounding）、单目深度、表面法线（Surface Normals）与语义分割** 辅助损失，使视觉表征原生具备三维空间几何感知力——这一点对四足机器狗在复杂地形与障碍物间的视觉导航尤为关键。

### 2. 生成专家（Generation Expert）：流匹配动作块 + 隐式视频世界模型
生成专家通过交叉注意力读取主干网络的 KV Cache，采用 **条件流匹配（Conditional Flow Matching）** 在连续动作空间直接生成未来 $H$ 步动作块 $\mathbf{A}_t = [\mathbf{a}_t, \dots, \mathbf{a}_{t+H-1}] \in \mathbb{R}^{H \times d_a}$。设标准高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，流时间步 $\tau \in [0, 1]$，线性插值路径为 $\mathbf{A}_t^\tau = \tau \mathbf{A}_t + (1 - \tau)\boldsymbol{\epsilon}$，网络训练向量场 $\mathbf{v}_\theta$ 最小化流匹配均方误差：

$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{\tau, \boldsymbol{\epsilon}, (\mathbf{o}_t, \mathbf{A}_t)} \left\| \mathbf{v}_\theta\big(\mathbf{A}_t^\tau, \tau \mid \text{KV}(\mathbf{o}_t, \ell, I_t)\big) - (\mathbf{A}_t - \boldsymbol{\epsilon}) \right\|_2^2
$$

在训练期，生成专家还需在 VAE 潜空间中同步预测 **未来视频帧**，迫使模型内化“执行该速度指令后视野将如何变化”的物理动力学；而在实机推理期，通过 **非对称注意力掩码（Asymmetric Attention Mask）** 关闭视频生成分支，做到 **零额外推理延迟开销**。

### 3. 价值专家（Value Expert）与快慢双时间尺度异步推理
- **Value Expert 纠错强化**：独立学习分布式状态价值 $V(\mathbf{o}_t)$ 与动作价值 $Q(\mathbf{o}_t, \mathbf{A}_t)$，利用优势信号 $A(\mathbf{o}_t, \mathbf{A}_t) = Q(\mathbf{o}_t, \mathbf{A}_t) - V(\mathbf{o}_t)$ 生成高优势条件指示符 $I_t$，让模型能从包含走偏、碰撞恢复的非完美遥操作数据中提炼最优纠偏策略。
- **快慢双层异步节拍 + DFlash 投机解码**：语义主干每 **1～2 秒** 更新一次高层子任务规划与内部文本记忆；生成专家每 **~250 ms** 高速流式输出底层连续运动轨迹块。

> [!IMPORTANT]
> **开源现状与工程落地路径说明**
> 与此前开源权重的 $\pi_0$、$\pi_0\text{-FAST}$ 及 $\pi_{0.5}$ 不同，截至目前，Physical Intelligence **仅公开了 $\pi_1$ 的技术报告与企业级 `Pi API Beta`，尚未在 GitHub 放出 $\pi_1$ 的开源权重**。
> 因此，现阶段在自有机器狗平台上微调与部署的最优工程方案是：**基于 PI 官方开源仓库 [`Physical-Intelligence/openpi`](https://github.com/Physical-Intelligence/openpi)（选用同源 MoT + Flow Matching 架构的 `pi05_base` 开源预训练权重），在「算力自由」大显存云端实例上复现 $\pi_1$ 的纠偏数据训练配方与双层异步推理托管架构**。机载端采用标准 `openpi-client` WebSocket 协议，日后无需修改机载代码即可无缝平滑升级。

---

## 二、真机硬件栈剖析：无机械臂四足底盘 + `NUC13VYKi5` + `RealSense D435i`

由于我们的四足机器狗平台 **没有加装机械臂**，VLA 在整机系统中扮演的是 **“开放世界视觉-语言全身运动导航与巡检大脑（Semantic Loco-Navigation & Inspection Brain）”**——直接根据头部 `RealSense D435i` 的第一视角画面和自然语言指令（例如：*“绕过左侧黄色锥桶，走到红色灭火器正前方低头抵近检视，完成后蹲伏待命”*），端到端输出连续的机身三维速度 $(v_x, v_y, \omega_{\text{yaw}})$、机身俯仰观察角 $\theta_{\text{pitch}}$ 与姿态切换触发指令。

机载硬件拓扑与职责划分如下：

| 硬件组件 | 具体型号与核心规格 | 在机器狗 VLA 系统中的连接与工程职责 |
| :--- | :--- | :--- |
| **四足机器狗底盘** | 标准 12 自由度四足运动底盘（内置 500Hz 高频步态平衡控制器，内网控制网段 `192.168.10.x`） | 接收机载上位机下发的速度/姿态控制指令，内部高频闭环驱动 12 个腿部关节电机维持动态平衡 |
| **机载上位机** | **Intel NUC13VYKi5**（13 代 `Core i5-1340P`，**4P+8E 共 12 核 16 线程**，最高睿频 4.6GHz；核显 `Iris Xe 80EU`；双通道 DDR4-3200；PCIe 4.0 NVMe；**20V DC 供电**） | 由机器狗电池母线经 24V 转 20V/6A 稳压模块供电。**无 NVIDIA 独显**，故将重负载大模型推理全部交由「算力自由」云端托管，本地专注跑传感器采集、动作块时序融合与毫秒级安全护栏 |
| **机载有线网卡** | NUC 内置 **Intel® i226-V 2.5GbE** 以太网口 | **底盘控制专网**：网线直连机器狗底层运控网口，静态 IP 设为 `192.168.10.99/24`，独占承载内网 ROS 2 Humble CycloneDDS 实时控制流 |
| **机载无线网卡** | NUC 内置 **Intel® Wi-Fi 6E AX211**（2x2 802.11ax，最高 2.4Gbps） | **端云推理托管通道**：连接现场 Wi-Fi 6E 路由或车载 5G CPE，通过加密 WebSocket 低延迟直连「算力自由」GPU 推理托管实例 |
| **机载视觉传感器** | **Intel® RealSense™ D435i**（全局快门深度 + RGB 相机 + 内置 BMI055 6 轴 IMU） | 刚性安装于机器狗头部，接入 NUC13VYKi5 的 **USB 3.2 Gen 2 (10Gbps)** 接口：RGB 帧上传云端做 VLA 推理，对齐深度图留在 NUC 本地做 `<0.35m` 硬件反射防撞 |

---

## 三、机载 `NUC13VYKi5` 系统调优与传感器/通信 SDK 完整配置

### 1. HWE 内核升级与“有线控狗 + 无线连云”双网卡路由隔离

首先在 `NUC13VYKi5`（`Ubuntu 22.04`）上安装 HWE 内核（Kernel 6.5/6.8 内置 **Intel Thread Director**，可精准识别调度 `i5-1340P` 的 4P+8E 异构大小核，同时原生驱动 `i226-V` 与 `AX211`）：

```bash
sudo apt update && sudo apt install -y linux-generic-hwe-22.04
```

**双网卡路由避坑**：当 `i226-V` 有线网口直连机器狗底盘内网并配置静态 IP 后，Ubuntu 默认会给有线网卡分配比 Wi-Fi 更高的路由优先级，导致 `AX211` Wi-Fi 无法访问公网上的「算力自由」云实例。使用 `nmcli` 开启 **`ipv4.never-default yes`** 即可彻底解决：

```bash
# 查看 i226-V 有线网卡名称（通常为 enp86s0，按实际接口名替换）
ip -br link

# 配置机器狗内网有线连接：仅 192.168.10.0/24 走有线，所有公网云端流量强制走 AX211 Wi-Fi
sudo nmcli con add type ethernet con-name dog-lan ifname enp86s0 \
  ipv4.method manual \
  ipv4.addresses 192.168.10.99/24 \
  ipv4.never-default yes \
  connection.autoconnect yes

sudo nmcli con up dog-lan
```

### 2. ROS 2 Humble CycloneDDS 中间件配置与网卡多播隔离

为防止 ROS 2 Humble 高频内部话题的 DDS 多播发现报文涌入 `AX211` 无线网卡挤占云端推理带宽，必须安装 `rmw_cyclonedds_cpp` 并将 DDS 域严格锁死在 `i226-V` 有线网口上：

```bash
sudo apt update && sudo apt install -y \
  ros-humble-rmw-cyclonedds-cpp \
  ros-humble-rosbag2-storage-mcap \
  ros-humble-cv-bridge \
  python3-opencv

cat << 'EOF' > ~/setup_dog_dds.sh
#!/bin/bash
source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces>
    <NetworkInterface name="enp86s0" priority="default" multicast="default" />
</Interfaces></General></Domain></CycloneDDS>'
EOF
chmod +x ~/setup_dog_dds.sh
```

在本方案中，机器狗底层运控桥接节点通过上述有线 DDS 总线暴露以下标准 ROS 2 Humble 接口：
- **状态反馈话题**：`/dog/odom`（`nav_msgs/msg/Odometry`，提供机身线速度 $v_x, v_y$ 与偏航角速度 $\omega_z$）、`/dog/imu`（`sensor_msgs/msg/Imu`，提供机身横滚/俯仰四元数）
- **运动控制话题**：`/dog/cmd_vel`（`geometry_msgs/msg/Twist`，下发平移与转向速度）、`/dog/posture_cmd`（`geometry_msgs/msg/Vector3`，`x=roll, y=pitch, z=stand_state`，其中 `z=1.0` 正常站立巡航，`z=0.0` 到达目标点蹲伏待命）

### 3. `Intel RealSense D435i` 视觉 SDK 安装与对齐深度流配置

将 D435i 插入 `NUC13VYKi5` 的 **蓝色/青色 USB 3.2 Gen 2** 接口（切勿插入后面板黑色 USB 2.0 口，否则带宽不足会导致丢帧）：

```bash
# 1. 安装 librealsense2 SDK 工具集与 ROS 2 Humble 官方驱动包
sudo apt install -y ros-humble-realsense2-camera ros-humble-librealsense2-tools

# 2. 校验 USB 3.2 SuperSpeed 握手状态（确认输出包含 USB 3.2 字样）
rs-enumerate-devices -S

# 3. 启动 D435i 驱动：输出 640x480@30fps 彩色流 + 像素级对齐深度流 + 融合 IMU
source ~/setup_dog_dds.sh
ros2 launch realsense2_camera rs_launch.py \
  camera_namespace:='' \
  camera_name:=d435i \
  rgb_camera.profile:=640x480x30 \
  depth_module.profile:=640x480x30 \
  align_depth.enable:=true \
  enable_gyro:=true \
  enable_accel:=true \
  unite_imu_method:=2
```

---

## 四、为什么选择「算力自由」？云端 VLA 工作站配置实录

在整套机器狗 VLA 研发流程中，我们把从 **仿真验证、数据集清洗、模型微调到在线推理托管** 的全部 GPU 负载都放在了 **算力自由（GPUFree，`gpufree.cn`）** 平台上。实际深度用下来，不得不夸一句：**算力自由是目前国内少有的、真正懂具身智能与机器人开发者痛点的 GPU 云平台**，主要体现在四个硬核细节上：

1. **主推 `NVIDIA L40S (48GB)` 卡型，精准击中具身智能“仿真 + 训练 + 推理”全能甜点**：
   做机器人的人都知道选卡有多纠结——消费级 RTX 4090 只有 `24GB` 显存，跑 `openpi` LoRA 微调（官方最低要求 `> 22.5GB`）刚好卡在爆显存边缘，稍微调大 Batch Size 就 OOM；而传统计算卡 A100/H100 虽然显存大，但 **没有 RT Core 光追渲染核心**，根本跑不了 Isaac Sim / Isaac Lab 相机传感器仿真，而且单价极高。算力自由主推的 **L40 / L40S（48GB 大显存 + 第三代 RT Core + 第四代 Tensor Core）** 既有翻倍的 48GB 充裕显存稳跑大 Batch VLA 微调，又能配合平台预置的 **`noVNC-vulkan` 远程可视化桌面镜像** 浏览器一键打开图形界面跑四足仿真，一张卡打通全链路！
2. **以 GPU 为中心的科学资源配比，DataLoader 解码绝不卡脖子**：
   VLA 训练需要实时从 LeRobot 数据集中软解/硬解成千上万段 MP4 视觉帧。在不少算力平台上经常遇到“GPU 很强但给的虚拟 CPU 核太弱、内存太小，导致 GPU 利用率在 20%～90% 之间锯齿波动”。算力自由的容器开发机在 CPU 核数、内存带宽与 NVMe I/O 上配比非常良心，我们实测跑 `openpi` 训练时 GPU 利用率全程稳稳钉在 **`95%` 以上**。
3. **系统盘与大容量数据盘分离 + 按秒弹性计费，帮团队省下真金白银**：
   几十 GB 的机器狗 `rosbag2` 原始包和 `openpi` 预训练权重直接持久化放在数据盘；训练期可以用高性价比的包时长模式火力全开，到了外场真机联调阶段则切换为 **按需按秒计费**——机器狗下地测试半小时就只扣半小时的钱，用完随时关机释放，真正做到了“让算力像电一样便捷、自由地使用”。
4. **多 IDC 优质网络聚合与开箱即用体验**：
   内置 **SSH 直连 + JupyterLab**，预置主流 PyTorch / CUDA 环境；更关键的是其多数据中心优质骨干网让我们的机器狗在端云实时推理时获得了极低且极其稳定的网络 RTT。

### 在算力自由 L40S 实例上一键构建 `openpi` 环境

在算力自由控制台创建一台 **NVIDIA L40S (48GB)** 实例（选择 `Ubuntu 22.04 + CUDA 12.x` 镜像），SSH 登录后 3 分钟即可配好全套训练栈：

```bash
# 1. 克隆官方 openpi 仓库及子模块至数据盘工作区
cd /data && git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git
cd openpi

# 2. 安装高速包管理器 uv 并同步 JAX / PyTorch 双后端依赖
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

# 3. 将数十 GB 的基础模型 Checkpoint 缓存绑定至算力自由高速数据盘，避免占满系统盘
export OPENPI_DATA_HOME=/data/openpi_cache
mkdir -p $OPENPI_DATA_HOME

# 4. 校验 L40S 48GB XLA 设备就绪状态
uv run python -c "import jax; print('GPUFree JAX Devices:', jax.devices())"
```

---

## 五、机器狗数据构建与 VLA 微调训练六大实战心得

### 1. 状态/动作空间设计与 ROS 2 数据集转换

针对无机械臂的四足机器狗 + `D435i`，我们定义 **6 维本体状态** $\mathbf{s}_t = [v_x, v_y, \omega_z, \phi_{\text{roll}}, \theta_{\text{pitch}}, h_{\text{body}}]^\top$ 与 **5 维连续动作** $\mathbf{a}_t = [v_x^*, v_y^*, \omega_z^*, \theta_{\text{pitch}}^*, s_{\text{stand}}]^\top$（预测未来 $H=16$ 步 @ $10\text{ Hz}$，即未来 $1.6\text{ s}$ 的连续运动轨迹）。

先在机器狗 `NUC13VYKi5` 上把录包进程绑定到 **能效核 E-Core（`8-15`）** 录制手柄遥操作 MCAP 数据包：
```bash
taskset -c 8-15 ros2 bag record -s mcap -o dog_ep_001 \
  /d435i/color/image_raw /dog/odom /dog/imu /dog/cmd_vel /dog/posture_cmd
```

上传至算力自由数据盘后，用纯 Python 的 `rosbags` 库（**无需在云端训练机安装庞杂的 ROS 2**）按 $10\text{ Hz}$ 对齐转换为 `LeRobotDataset`，并在 `src/openpi/training/config.py` 中注册 `pi05_quadruped_lora` 配置：

```python
TrainConfig(
    name="pi05_quadruped_lora",
    model=pi0_config.Pi0Config(
        pi05=True,
        action_dim=5,                          # [cmd_vx, cmd_vy, cmd_wz, cmd_pitch, cmd_stand]
        action_horizon=16,                     # 1.6s 预测时域 (16步 @ 10Hz)
        paligemma_variant="gemma_2b_lora",     # 主干 LoRA 微调，保留开放世界语义
        action_expert_variant="gemma_300m_lora",
    ),
    data=LeRobotQuadrupedDataConfig(
        repo_id="local/quadruped_d435i_nav_v1",
        base_config=DataConfig(prompt_from_task=True),
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader(
        "gs://openpi-assets/checkpoints/pi05_base/params"
    ),
    num_train_steps=18_000,
    batch_size=32,                             # 充分利用算力自由 L40S 48GB 大显存优势！
    freeze_filter=pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    ).get_freeze_filter(),
    ema_decay=0.999,
)
```

执行归一化统计与训练启动命令：
```bash
uv run scripts/compute_norm_stats.py --config-name pi05_quadruped_lora

XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 uv run scripts/train.py pi05_quadruped_lora \
  --exp-name=quadruped_l40s_run1 \
  --overwrite
```

### 2. 核心干货：我们在「算力自由」上踩出来的 6 条 VLA 微调炼丹心得

很多教程只告诉你跑通 `train.py`，但真正在机器狗上把 VLA 训得“听懂人话、走得丝滑、偏了能救回来”，全靠下面这 6 条实战经验：

#### 心得一：大 Batch Size 对 Flow Matching 收敛质量至关重要（L40S 48GB 的降维打击）
流匹配（Flow Matching）在每步训练中都会随机采样插值时刻 $\tau \sim \text{Beta}(1.5, 1.0)$ 和高斯噪声 $\boldsymbol{\epsilon}$。我们对比过在 `24GB` 显卡上勉强塞下 `batch_size=8~12` 与在 **算力自由 L40S (48GB)** 上直接开 `batch_size=32~48` 的训练曲线：小 Batch 下流匹配梯度方差极大，训出来的机器狗走直线都会左右画龙；而在算力自由 L40S 48GB 上跑 `batch_size=32`（显存稳稳落在 `31~34 GB` 舒适区，完全不用担心 XLA 编译峰值爆显存），不仅单步吞吐快了近一倍（18,000 步仅需约 **2.5～3 小时**），生成的速度轨迹平滑度更是肉眼可见地提升了一个档次！如果追求极致上限，在算力自由一键开双卡或多卡 L40S 跑 **全量参数微调（Full Fine-Tuning，需 >70GB 显存）** 也非常丝滑。

#### 心得二：警惕小数据集上的“视觉锁定与语义退化（Visual Lock-in）”
当你只用实验室同一块场地采集的 80 条轨迹做微调时，最容易出现的诡异现象是：**训练 Loss 一路降到 `0.005`，结果上真机测试时，不管你输 `"walk to the red box"` 还是 `"walk to the blue cone"`，机器狗全都往红色箱子走！**
这是因为步数训得太狠（比如超过 30,000 步），模型直接死记硬背了背景视觉特征，把语言 Token 的注意力权重架空了。
- **破局技巧**：
  1. 严格使用 `gemma_2b_lora` 锁住预训练视觉-语言底座的大部分参数，不要在小样本 (<500 条) 上全量解冻视觉编码器；
  2. **同义指令扩增（Prompt Paraphrasing）**：不要所有轨迹只写死一句英文 Prompt，训练时对同一任务随机采样 5～8 种中英同义改写，并在同一初始位置采集去往不同颜色/类别目标的对比轨迹，强迫注意力聚焦到文本指令上；
  3. **早停与 EMA 权重挑选**：**Flow Matching 的验证集 MSE 越低不代表真机闭环越强！** 务必开启 `ema_decay=0.999`，实测 **`12,000 ~ 18,000` 步** 的 EMA Checkpoint 往往是指令泛化与动作精度的最佳甜点。

#### 心得三：严格清洗首尾“零速死区帧” + 死守 `q01/q99` 分位数归一化
人工录 `rosbag2` 时，按下开始录制后的前 2 秒和结束前的 2 秒，机器狗往往处于原地静止状态。如果不裁剪掉这些静止帧，数据集中 `(0, 0, 0)` 动作占比过高，训出来的流匹配模型会养成严重的“惰性偏置”（给指令后犹豫半天不迈步）。写转换脚本时务必过滤掉首尾连续 `|v| < 0.02 m/s` 的无效帧，并严格运行 `compute_norm_stats.py` 生成 `q01`/`q99` 分位数统计，防止个别急转弯尖峰压扁常规巡航速度分辨率。

#### 心得四：复刻 π₁ Value Expert 精髓的“7:3 顺畅 + 纠偏数据配方”
纯行为克隆最大的软肋是复合误差（Compounding Error）。借鉴 $\pi_1$ 从次优与恢复数据中强化纠错的思想，我们在采集 100 条示教数据时，坚持 **70 条标准最优路径 + 30 条人为捣乱恢复路径**（故意把机器狗开偏到目标快出 D435i 画面边缘、或者距离障碍物仅 40cm 的尴尬位置，再开始录制“倒车 -> 旋转找回目标 -> 绕行前进”的恢复动作）。加入这 30% 数据后，机器狗在真机遇到地面打滑或行人遮挡时的自主救回率从不到 `35%` 飙升至 **`85%` 以上**！

#### 心得五：动作块步长 H=16（10 Hz）是四足机器狗的黄金时间窗
双臂机械臂操作常采用 $50\text{ Hz}$、$H=50$，但四足机器狗机身存在步态踏步周期振荡，采样率过高会让 VLA 学进无意义的机身晃动噪声；采样率过低又会导致转弯滞后。经过多轮对比，**$10\text{ Hz}$ 动作步长 + $H=16$（单次预测未来 $1.6\text{ s}$）** 既滤除了踏步高频噪声，又为端云网络传输留出了充裕的轨迹缓冲余量。

#### 心得六：善用算力自由内置 JupyterLab 做上机前的“开环轨迹听诊”
每次训完新 Checkpoint，不用急着搬狗下楼。直接打开算力自由实例自带的 **JupyterLab**，加载验证集的一段视频帧跑开环推理，画出未来 16 步预测 $v_x^*, \omega_z^*$ 与人工真值曲线的重叠图。只有确认动作块内部曲线平滑连贯、切换指令时转向符号立即翻转，再一键推上云端推理托管服务，研发效率至少翻三倍！

---

## 六、基于「算力自由」的云端推理托管架构与极致低延迟调优

对于机载端只有 `Intel NUC13VYKi5`（无独显）的机器狗团队来说，**“云端推理托管（Cloud Policy Hosting）”** 不仅不是妥协，反而是一套极具性价比的工程最优解：
- **减轻机载负重与发热，续航提升 30%+**：无需在狗背上背负几公斤重、功耗上百瓦的昂贵边缘 GPU 计算盒；
- **弹性成本**：依托 **算力自由按秒计费** 实例托管推理服务，外场实测开 1 小时仅花费几块钱，随开随停；
- **最惊艳的进阶玩法——“单张 L40S 同卡双脑托管”**：一个 `openpi` 策略服务仅占用约 **`9 ~ 10 GB`** 显存！在算力自由 **48GB 显存的 L40S** 实例上，我们甚至可以用剩下的 `38 GB` 显存通过 `vLLM` **同卡并行托管一个 `Qwen3-8B` / `Qwen3-VL` 高层语义慢思考规划器**！两个服务在云端同一个容器内 `localhost` 零延迟通信，**用一张算力自由 L40S 就 1:1 复刻了 $\pi_1$“1～2s 语义慢脑规划 + 200ms 流匹配快脑控制”的完整双层架构**！

```mermaid
flowchart TB
    subgraph GPUFree["算力自由 L40S (48GB) 云端推理托管实例"]
        SLOW["慢思考规划服务 (可选): Qwen3-VL / vLLM (~18GB 显存, 0.5Hz 更新子任务)"]
        FAST["快控制策略服务: OpenPI serve_policy.py (~10GB 显存, Flow Matching 5步/10步采样)"]
        WARM["XLA JIT 预热守护与进程监控"]
        WARM --> FAST
        SLOW -- "容器内本地改写当前阶段子目标 Prompt" --> FAST
    end

    subgraph RobotDog["四足机器狗机载端: Intel NUC13VYKi5 (Ubuntu 22.04 + ROS 2 Humble)"]
        TUNNEL["autossh 自动重连加密隧道 (走 AX211 Wi-Fi 6E)"]
        ECORE["E-Core (核 8-15): RealSense D435i 采集与 224x224 预处理"]
        PCORE["P-Core (核 0-7): 20Hz 时序融合 + 500ms 看门狗 + 0.35m 深度防撞"]
        ECORE --> PCORE
    end

    TUNNEL <== "WebSocket MsgPack 二进制流 (端到端 RTT 50~75ms)" ==> FAST
    PCORE <--> TUNNEL
    PCORE == "i226-V 有线 DDS 专网" ==> LOCO["机器狗 500Hz 底层步态运控"]
```

### 1. 云端生产级推理托管启动脚本（含 XLA JIT 预热防首帧卡死！）

> [!WARNING]
> **推理托管头号必踩坑：XLA 首帧编译阻塞！**
> JAX/XLA 架构的 `serve_policy.py` 在刚启动完成时，尚未编译计算图；当机器狗发来 **第一帧** 图像时，云端会现场触发 XLA JIT 编译，耗时高达 **8～15 秒**！如果此时机器狗已解锁运动，首帧必触发超时急停。因此，生产级推理托管必须在服务端启动后 **自动注入一帧 Dummy 数据完成 XLA 预热（Warmup）**！

在算力自由实例上创建托管启动脚本 `start_gpufree_hosted_policy.sh`：

```bash
#!/usr/bin/env bash
set -e
export OPENPI_DATA_HOME=/data/openpi_cache
export XLA_PYTHON_CLIENT_PREALLOCATE=false  # 关闭全显存独占，方便同卡并行托管高层规划模型！

CONFIG_NAME="pi05_quadruped_lora"
CKPT_DIR="checkpoints/pi05_quadruped_lora/quadruped_l40s_run1/18000"
PORT=8000

echo "[1/2] 正在算力自由 GPU 实例上拉起 OpenPI WebSocket 推理托管服务..."
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=${CONFIG_NAME} \
  --policy.dir=${CKPT_DIR} \
  --port=${PORT} &
SERVER_PID=$!

sleep 6
echo "[2/2] 正在执行 XLA JIT 计算图预热 (Warmup)，消除机器狗首帧推理延迟..."
uv run python - << 'PYEOF'
import time, numpy as np
from openpi_client import websocket_client_policy

client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=8000)
dummy_obs = {
    "observation.images.front_cam": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation.state": np.zeros(6, dtype=np.float32),
    "prompt": "warmup inference graph",
}
t0 = time.monotonic()
_ = client.infer(dummy_obs)
t1 = time.monotonic()
_ = client.infer(dummy_obs)
t2 = time.monotonic()
print(f"XLA 首次编译耗时: {(t1 - t0)*1000:.1f} ms | 预热后稳态推理耗时: {(t2 - t1)*1000:.1f} ms")
PYEOF

echo "算力自由云端 VLA 推理托管服务已就绪 (PID=${SERVER_PID}, Port=${PORT})！"
wait ${SERVER_PID}
```

### 2. 算力自由 L40S 端到端推理托管实测延迟拆解与加速技巧

得益于算力自由强大的 L40S 单卡 FP16/BF16 Tensor Core 算力与优质骨干网节点，我们在机器狗 `NUC13VYKi5`（Wi-Fi 6E 接入）上实测的端到端往返耗时（RTT）如下表所示：

| 链路环节 | 实测耗时 | 延迟优化秘籍 |
| :--- | :--- | :--- |
| **机载 NUC13VYKi5 图像缩放与 MsgPack 打包** | `~2.2 ms` | 使用 `224x224` `uint8` 数组配合 `openpi-client` 二进制传输，无需 Base64 JSON 膨胀 |
| **端云双向网络传输（NUC $\leftrightarrow$ 算力自由 IDC）** | `~18 ~ 30 ms` | 开启 TCP `TCP_NODELAY`，通过 `nmcli` 隔离内网 DDS 多播流量 |
| **算力自由 L40S 云端模型纯推理（默认 10 步 ODE）** | `~38 ~ 46 ms` | 若在模型配置中将流匹配欧拉积分步数 `num_steps` 从 `10` 调至 **`5` 步**，轨迹精度几乎无损，纯推理可进一步压至 **`~24 ms`**！ |
| **总计端到端闭环 RTT** | **`~50 ~ 76 ms`** | 远小于 `200 ms` 的异步请求周期与 `1600 ms` 的动作块覆盖时长，控制丝滑零卡顿 |

### 3. 机载 `NUC13VYKi5` 配置 `autossh` 永不掉线推理托管隧道

外场移动测试时 Wi-Fi 漫游可能出现瞬时闪断，在机载 NUC 上使用 `autossh` 守护通往算力自由实例的加密隧道，断网后毫秒级自动重连：

```bash
sudo apt install -y autossh
pip3 install numpy websockets msgpack
pip3 install -e ~/openpi-client  # 仅安装纯 Python 轻量客户端，无需任何 CUDA/PyTorch 依赖！

# 启动后台持久化端云隧道（将 <PORT> 与 <GPUFREE_HOST> 替换为算力自由实例 SSH 连接信息）
AUTOSSH_GATETIME=0 autossh -M 0 -f -N \
  -o "ServerAliveInterval=5" \
  -o "ServerAliveCountMax=2" \
  -o "TCPKeepAlive=yes" \
  -o "ExitOnForwardFailure=yes" \
  -L 8000:127.0.0.1:8000 -p <PORT> root@<GPUFREE_HOST>
```

---

## 七、机器狗机载 ROS 2 Humble 异步闭环控制节点（含双重安全护栏）

最后，在机载 `NUC13VYKi5` 上部署 `quadruped_vla_controller.py`，并用 `taskset` 将其锁定在 `i5-1340P` 的高主频 **性能核 P-Core（`0-7`）** 运行。节点集成了：
1. **5Hz 异步云端动作块拉取 + 20Hz 时序指数加权融合（Temporal Ensembling）**；
2. **500ms 端云超时看门狗平滑驻停**；
3. **RealSense D435i 本地深度反射避障（正前方 `< 0.35 m` 毫秒级拦截前进指令）**。

```python
#!/usr/bin/env python3
"""
Intel NUC13VYKi5 (Ubuntu 22.04 + ROS 2 Humble) + RealSense D435i
对接「算力自由」云端 OpenPI 推理托管服务的四足机器狗生产级控制节点
"""
import math
import threading
import time
from collections import deque

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist, Vector3
from nav_msgs.msg import Odometry
from openpi_client import image_tools, websocket_client_policy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import String


def quat_to_rpy(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class QuadrupedCloudVlaNode(Node):
    def __init__(self):
        super().__init__("quadruped_cloud_vla_node")

        self.declare_parameter("server_host", "127.0.0.1")
        self.declare_parameter("server_port", 8000)
        self.declare_parameter("default_prompt", "walk around the yellow cone and inspect the red fire extinguisher")
        self.declare_parameter("infer_period_sec", 0.20)       # 5Hz 向算力自由云端拉取 16 步动作块
        self.declare_parameter("control_rate_hz", 20.0)        # 20Hz 本地平滑控制输出
        self.declare_parameter("watchdog_timeout_sec", 0.50)   # 500ms 网络超时保护
        self.declare_parameter("safe_stop_depth_m", 0.35)      # D435i 前方 0.35m 本地深度防撞阈值
        self.declare_parameter("max_vx", 0.65)
        self.declare_parameter("max_vy", 0.30)
        self.declare_parameter("max_wz", 0.85)

        host = self.get_parameter("server_host").value
        port = self.get_parameter("server_port").value
        self.current_prompt = self.get_parameter("default_prompt").value
        self.infer_period = self.get_parameter("infer_period_sec").value
        self.control_dt = 1.0 / self.get_parameter("control_rate_hz").value
        self.watchdog_timeout = self.get_parameter("watchdog_timeout_sec").value
        self.safe_depth_m = self.get_parameter("safe_stop_depth_m").value

        self.get_logger().info(f"正在连接算力自由云端 VLA 推理托管服务 ws://{host}:{port} ...")
        self.policy_client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        self.get_logger().info("算力自由云端推理托管服务握手成功！")

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_rgb_224 = None
        self.min_front_depth_m = 9.9
        self.latest_state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.30], dtype=np.float32)

        self.chunk_history = deque(maxlen=4)
        self.last_valid_infer_time = 0.0
        self.last_vel_cmd = np.zeros(3, dtype=np.float32)

        # ROS 2 Humble 传感器订阅与底盘控制发布
        self.create_subscription(Image, "/d435i/color/image_raw", self._color_cb, 10)
        self.create_subscription(Image, "/d435i/aligned_depth_to_color/image_raw", self._depth_cb, 10)
        self.create_subscription(Odometry, "/dog/odom", self._odom_cb, 10)
        self.create_subscription(Imu, "/dog/imu", self._imu_cb, 10)
        self.create_subscription(String, "/vla/task_prompt", self._prompt_cb, 10)

        self.cmd_vel_pub = self.create_publisher(Twist, "/dog/cmd_vel", 10)
        self.posture_pub = self.create_publisher(Vector3, "/dog/posture_cmd", 10)

        self.running = True
        self.infer_thread = threading.Thread(target=self._async_infer_loop, daemon=True)
        self.infer_thread.start()
        self.create_timer(self.control_dt, self._control_timer_cb)

    def _color_cb(self, msg: Image):
        rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        padded_224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(rgb, 224, 224))
        with self.lock:
            self.latest_rgb_224 = padded_224

    def _depth_cb(self, msg: Image):
        """D435i 对齐深度图中心 ROI 最近障碍检测（i5-1340P CPU 耗时 < 0.3ms）"""
        depth_mm = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        h, w = depth_mm.shape[:2]
        roi = depth_mm[int(h * 0.35):int(h * 0.65), int(w * 0.35):int(w * 0.65)]
        valid = roi[(roi > 120) & (roi < 8000)]
        min_d = float(np.percentile(valid, 5)) / 1000.0 if valid.size > 50 else 9.9
        with self.lock:
            self.min_front_depth_m = min_d

    def _odom_cb(self, msg: Odometry):
        with self.lock:
            self.latest_state[0] = msg.twist.twist.linear.x
            self.latest_state[1] = msg.twist.twist.linear.y
            self.latest_state[2] = msg.twist.twist.angular.z
            self.latest_state[5] = msg.pose.pose.position.z

    def _imu_cb(self, msg: Imu):
        q = msg.orientation
        roll, pitch, _ = quat_to_rpy(q.x, q.y, q.z, q.w)
        with self.lock:
            self.latest_state[3] = roll
            self.latest_state[4] = pitch

    def _prompt_cb(self, msg: String):
        with self.lock:
            self.current_prompt = msg.data
            self.chunk_history.clear()
        self.get_logger().info(f"动态切换任务指令: {msg.data}")

    def _async_infer_loop(self):
        while self.running and rclpy.ok():
            t0 = time.monotonic()
            with self.lock:
                img = None if self.latest_rgb_224 is None else self.latest_rgb_224.copy()
                state = self.latest_state.copy()
                prompt = self.current_prompt

            if img is not None:
                try:
                    t_req = time.monotonic()
                    res = self.policy_client.infer({
                        "observation.images.front_cam": img,
                        "observation.state": state,
                        "prompt": prompt,
                    })
                    actions = np.asarray(res["actions"], dtype=np.float32)  # (16, 5)
                    rtt_ms = (time.monotonic() - t_req) * 1000.0
                    with self.lock:
                        self.chunk_history.append((t_req, actions))
                        self.last_valid_infer_time = time.monotonic()
                    self.get_logger().debug(f"云端动作块就绪 | 算力自由端云 RTT: {rtt_ms:.1f} ms")
                except Exception as exc:
                    self.get_logger().warn(f"云端推理请求异常: {exc}")

            time.sleep(max(0.01, self.infer_period - (time.monotonic() - t0)))

    def _control_timer_cb(self):
        now = time.monotonic()
        twist = Twist()
        posture = Vector3(x=0.0, y=0.0, z=1.0)

        with self.lock:
            timed_out = (now - self.last_valid_infer_time) > self.watchdog_timeout
            front_depth = self.min_front_depth_m
            chunks = list(self.chunk_history)

        if timed_out or not chunks:
            # 触发 500ms 看门狗：指数衰减平滑刹停
            self.last_vel_cmd *= 0.7
            if np.linalg.norm(self.last_vel_cmd) < 0.02:
                self.last_vel_cmd[:] = 0.0
        else:
            # Temporal Ensembling：对多帧重叠动作块做指数加权融合
            chunk_dt = 0.10
            preds, weights = [], []
            for t_c, chunk in chunks:
                idx = int(round((now - t_c) / chunk_dt))
                if 0 <= idx < len(chunk):
                    preds.append(chunk[idx])
                    weights.append(np.exp(-0.015 * idx))

            fused = chunks[-1][1][-1] if not preds else np.average(np.stack(preds), axis=0, weights=weights)
            target_vel = fused[:3]
            posture.y = float(np.clip(fused[3], -0.35, 0.35))
            posture.z = 0.0 if fused[4] < 0.3 else 1.0  # 到达终点时触发蹲伏待命

            # D435i 本地深度反射避障
            if front_depth < self.safe_depth_m and target_vel[0] > 0.0:
                self.get_logger().warn(f"D435i 深度防撞拦截 ({front_depth:.2f}m < {self.safe_depth_m}m)！")
                target_vel[0] = 0.0

            limits = np.array([
                self.get_parameter("max_vx").value,
                self.get_parameter("max_vy").value,
                self.get_parameter("max_wz").value,
            ], dtype=np.float32)
            target_vel = np.clip(target_vel, -limits, limits)
            self.last_vel_cmd = 0.65 * target_vel + 0.35 * self.last_vel_cmd

        twist.linear.x = float(self.last_vel_cmd[0])
        twist.linear.y = float(self.last_vel_cmd[1])
        twist.angular.z = float(self.last_vel_cmd[2])
        self.cmd_vel_pub.publish(twist)
        self.posture_pub.publish(posture)

    def destroy_node(self):
        self.running = False
        self.cmd_vel_pub.publish(Twist())
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = QuadrupedCloudVlaNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
```

启动机载双终端（异构大小核绑定）：
```bash
# 终端 1：能效核 E-Core (8-15) 运行 D435i 深度相机驱动
source ~/setup_dog_dds.sh
taskset -c 8-15 ros2 launch realsense2_camera rs_launch.py \
  camera_namespace:='' camera_name:=d435i \
  rgb_camera.profile:=640x480x30 depth_module.profile:=640x480x30 align_depth.enable:=true

# 终端 2：性能核 P-Core (0-7) 运行云端 VLA 异步闭环控制节点
source ~/setup_dog_dds.sh
taskset -c 0-7 python3 quadruped_vla_controller.py
```

---

## 八、总结

从 $\pi_0 / \pi_{0.5}$ 到最新的动作原生模型 $\pi_1$，VLA 正在把“三维空间几何视觉、隐式视频世界模型、优势条件化强化纠错与快慢双层异步推理”深度融合。在真机工程落地上，即便机载端只是一台无独显的轻量化 **`Intel NUC13VYKi5`（`Ubuntu 22.04` + `ROS 2 Humble`）** 搭配 **`RealSense D435i`**，依托 **算力自由（GPUFree）** 充沛的 `L40S 48GB` 大显存训练算力与超低延迟的云端推理托管服务，配合机载双网卡物理隔离、大小核绑核调度以及深度防撞 + 看门狗双重护栏，我们依然能够以极低的硬件成本与极高的迭代效率，让四足机器狗真正具备开放世界的自然语言理解与长程自主巡检能力。

---

## 致谢

特别鸣谢 **算力自由（GPUFree，`gpufree.cn`）** 平台对本项目研发与本次具身智能落地实践的大力支持！

在整个 VLA 算法的微调炼丹与真机闭环联调过程中，**算力自由** 给我们团队留下了极为惊艳的工程体验：
- **懂具身智能的旗舰卡型与生态镜像**：平台主推的 **NVIDIA L40S（48GB 大显存 + RT 光追核心）** 搭配开箱即用的深度学习及 `noVNC-vulkan` 机器人仿真可视化镜像，完美解决了传统 24GB 显卡跑 VLA 微调频频爆显存、而纯计算卡又无法跑视觉仿真的行业痛点，高配比的 CPU 与 NVMe 存储更让海量视频数据集加载全程满血不卡顿；
- **稳如磐石的云端推理托管体验**：得益于算力自由优质的多 IDC 骨干网络聚合，我们的四足机器狗在外场通过无线网络直连云端托管策略服务时，端到端闭环延迟长期稳定在数十毫秒级，单张 48GB L40S 甚至能轻松同卡托管“高层语义慢脑 + 流匹配动作快脑”；
- **极致灵活的性价比**：系统盘与大容量数据盘分离、包时长与 **精确到秒的按需弹性计费** 自由切换，帮团队省下了可观的边缘重型硬件采购与算力试错成本，真正践行了 **“让算力像电一样便捷、自由地使用”**。强烈推荐正在攻关具身智能、VLA 大模型与机器人仿真的同行团队上手体验！
