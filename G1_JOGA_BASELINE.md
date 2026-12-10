# G1 JOGA 开发基线

目标分支：[`zzx/g1-JOGA`](https://github.com/Soccer-BFM/Soccer-BFM/tree/zzx/g1-JOGA)。
使用用户指定的 **`g1_29dof_rev_1_0`**，不是 G1+，也没有添加论文中的定制两自由度颈部。
本分支基于现有足球框架搭建，从独立根提交开始，不继承 T2 或远端其他分支的历史。

## 已实现与验证范围

- 29 维动作；每帧观测 `14 + 3 × 29 = 101`，三帧历史 Actor **303** 维，Critic **324** 维。
- `g1_soccer_dribble`、`g1_soccer_pass`、`g1_soccer_shoot`、`g1_soccer_receive`
  四个独立 env/cfg，沿用已有 Joga 奖励计算、命令和课程。
- G1 独立执行器参数、默认姿态、骨盆/躯干/脚部映射、终止碰撞及接触过滤。
- 无颈部时使用真实零维颈部状态，接球的颈部惩罚权重为零；不查找 T2 头部关节。
- 训练、播放、smoke 和 W&B 接口均已支持 G1；日志默认项目为 `g1_soccer`。
- 已完成本地 CPU/静态检查，**尚未在 Isaac Sim/云端 GPU 上运行 G1 smoke 或 PPO 训练**。
  T2 的既有运行结论不代表 G1 已通过运行验收；本分支没有预训练策略。

公共足球环境目前继续位于 `legged_lab/envs/booster/soccer_base_env.py`，
通过配置读取机器人差异；保留该路径以兼容已有 T2 代码。
G1 的任务文件位于 `legged_lab/envs/unitree/g1_*_{env,cfg}.py`，
机器人共用配置位于 `legged_lab/envs/unitree/g1_soccer_cfg.py`。
没有实现 WB-UAN，也没有加入讨论中的同脚连续触球奖励。

## 安装和启动

在已经安装 Isaac Lab **2.3.2** / Isaac Sim **5.1.0** 的 conda 环境中：

```bash
conda activate isaaclab
git clone --single-branch --branch zzx/g1-JOGA https://github.com/Soccer-BFM/Soccer-BFM.git g1-joga
cd g1-joga
python -m pip install -e . -e ./rsl_rl
export OMNI_KIT_ALLOW_ROOT=1  # root 容器需要
```

首次云端运行先验证模型导入、接触矩阵和观测：

```bash
python legged_lab/scripts/smoke_soccer.py --task g1_soccer_dribble --num_envs 16 --steps 100 --headless
```

盘带训练：

```bash
python legged_lab/scripts/train.py --task g1_soccer_dribble --perception_mode dr \
  --num_envs 4096 --seed 42 --headless --logger tensorboard
```

使用 W&B 时先 `wandb login`，将末尾日志选项替换为：

```bash
--logger wandb --log_project_name g1_soccer --run_name g1_rev1_dr_seed42
```

有训练 checkpoint 和图形界面后播放：

```bash
python legged_lab/scripts/play.py --task g1_soccer_dribble --num_envs 1
```

其余技能更换 `--task` 即可。模型和依赖 API 的首次兼容性测试仍需在云端执行。

## 模型及仿真假设

模型直接随分支提供，无需访问 Nucleus 或另外克隆 Unitree 仓库。
原模型逐字节保留，足球训练副本仅将双脚的四点支撑碰撞体替换成足部网格凸包；
详见 [资产说明](legged_lab/assets/unitree_g1/README.md)。
执行器力矩/速度上限来自所选 URDF，PD 增益及 armature 是尚未辨识的仿真起点。
默认根高度 0.80 m，初始姿态的静态正运动学计算给出脚底约 2.17 cm 的生成间隙。

相机相对于 `torso_link`，位置 `(0.0576235, 0.01753, 0.42987)` m 来自原 URDF 的 `d435_joint`。
姿态将该关节的安装旋转与约定的光学轴组合，使用 +Z 前方、+X 右、+Y 下。
URDF 不提供真实检测流内参：**90° × 60° FOV、50 Hz 和检测噪声/漏检概率均为仿真假设，
不是实测 D435 参数，也不是论文相机参数**。视觉延迟暂设零，不套用 T2 的 60±20 ms。
当前没有启用 RGB/深度渲染，使用几何 FOV 与模拟检测模型。
可用 `--perception_mode ideal` 去除随机检测误差；当前实现仍保留几何视野与遮挡门限。

## PAM 状态

保留现有 T2 PAM 工具，但 **G1 不接受 `--perception_mode pam` 或 T2 PAM checkpoint**，
会在创建仿真之前给出明确错误。
G1 缺少论文定制颈部，真实相机/检测器与配对数据也尚未提供；不能把 T2 的 17 维布局或权重当成 G1 已适配。
后续需确定 G1 的真实检测流、标定和上下文布局，再采集数据拟合独立 PAM。

完整进度及本地检查结果记录于 [JOGA_PROGRESS.md](JOGA_PROGRESS.md)。
