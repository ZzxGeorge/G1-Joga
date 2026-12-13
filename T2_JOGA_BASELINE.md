# T2 JOGA 基线

本文说明统一工程中的 T2 配置。G1 配置见 [G1_JOGA_BASELINE.md](G1_JOGA_BASELINE.md)。

**当前训练主线为 T2 dribble。分阶段探索训练、奖励与完整命令见
[T2_DRIBBLE_TRAINING.md](T2_DRIBBLE_TRAINING.md)。默认从 walk 开始，按表现手动切换 chase、carry、turn、full。**

本仓库保存 T2 和 G1 足球开发版本，当前主要使用个人仓库
`https://github.com/ZzxGeorge/G1-Joga` 的 `main`。
通过任务名选择机器人，不再按机器人拆分 Git 分支。

## 当前状态

- 用户已确认当前 T2 版本经过验证，可以正常运行；未提供逐任务成绩或 checkpoint 清单。
- 已注册盘带、传球、射门、接球四个任务；采用公共足球基础环境和每个任务独立的 env/cfg。
- 足球任务使用 31 个受控关节和普通 PPO，不需要 AMP 动作数据集。
- PAM 数据格式、离线训练/评估脚本和环境接口已实现；尚未采集真实配对数据，没有已拟合的 T2 硬件 PAM。默认使用 `dr` 感知模式。
- 不包含 WB-UAN。稳定盘带时同脚连续触球奖励仍处于讨论阶段，尚未实现。
- 当前工程同时包含 G1 和 T2，共用足球基础环境；本说明中的参数及运行结论仅对应 T2。

实现详情和实验记录见 [JOGA_PROGRESS.md](JOGA_PROGRESS.md)，PAM 使用说明见 [PAM_GUIDE.md](PAM_GUIDE.md)。

## 运行环境与安装

用户已验证的云端环境为 Isaac Lab **2.3.2**、Isaac Sim **5.1.0**、Python **3.11**，GPU 为 NVIDIA L40。
仓库内的 RSL-RL 版本为 **2.3.1**，安装时使用本地源码版本。
以下命令在已有 Isaac Lab 的 conda 环境中执行：

```bash
conda activate isaaclab
git clone --single-branch --branch main https://github.com/ZzxGeorge/G1-Joga.git t2-joga
cd t2-joga
python -m pip install -e . -e ./rsl_rl
export OMNI_KIT_ALLOW_ROOT=1  # root 容器需要
```

## 训练与播放

本地 TensorBoard 日志：

```bash
python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage walk --max_iterations 4000 --perception_mode dr \
  --num_envs 4096 --seed 42 --headless --logger tensorboard
```

使用 W&B 时，先通过 `wandb login` 配置本人凭据。按需设置 `WANDB_ENTITY`，不要将 API key 写进代码或提交到 Git。

```bash
python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage walk --max_iterations 4000 --perception_mode dr \
  --num_envs 4096 --seed 42 --headless --logger wandb \
  --log_project_name t2_soccer --run_name l40_dr_seed42
```

其他已注册任务为 `t2_soccer_pass`、`t2_soccer_shoot`、`t2_soccer_receive`。
代码中注册了任务，不表示每项都已有训练收敛或真机验证结果。

有图形界面时，播放默认日志目录中的最新 checkpoint：

```bash
python legged_lab/scripts/play.py --task t2_soccer_dribble --dribble_stage walk --num_envs 1
```

本分支不包含 checkpoint，需要自行训练或另行提供 `logs/t2_soccer_dribble_<stage>/` 中的模型文件。

## 主要代码入口

| 内容 | 位置 |
| --- | --- |
| 公共足球配置、环境 | `legged_lab/envs/booster/soccer_base_cfg.py`、`soccer_base_env.py` |
| 四个技能的独立环境、配置 | `legged_lab/envs/booster/t2_{dribble,pass,shoot,receive}_{env,cfg}.py` |
| 奖励与事件计算 | `legged_lab/mdp/soccer.py`、`legged_lab/mdp/t2_dribble.py` |
| 足球场景与接触过滤 | `legged_lab/utils/env_utils/soccer_scene.py` |
| T2 模型、执行器 | `legged_lab/assets/booster_t2/` |
| PAM | `legged_lab/perception/`、`legged_lab/scripts/*pam*.py` |
| PPO runner | `rsl_rl/rsl_rl/runners/soccer_on_policy_runner.py` |

基础环境通过配置绑定机器人关节、刚体和感知参数；当前不再推进 G1 训练。

## 快照范围

包含当前代码、训练配置、机器人模型、测试及进度说明，保留原文件中的上游版权说明。
不包含本地 Git 历史、训练日志、checkpoint、缓存、AMP 数据集、论文 PDF 或尚未接入的 `unitree_ros/`。
T2 运行模型位于 `legged_lab/assets/booster_t2/`，根目录的重复导入目录 `booster_T2/` 已移除。
`t2_kick_cfg.py` 和 `t2_kick_env.py` 保留为相机参考资料；足球运行入口使用 `legged_lab/` 下的实现。
