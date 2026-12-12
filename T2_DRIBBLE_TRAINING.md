# T2 dribble 分阶段训练

当前开发主线为 `t2_soccer_dribble`。以下课程与辅助奖励是针对探索困难添加的工程方案，
不是 JOGA 原始训练设置；尚未验证收敛，不包含 PAM、WB-UAN、脚面约束或同脚连续触球奖励。

## 配置管理

所有阶段集中在 `legged_lab/envs/booster/t2_dribble_cfg.py`：

- `T2DribbleRewardCfg`：完整盘带奖励和新增辅助项。
- `T2DribbleStageCfg`：每阶段可调字段及完整盘带的默认值。
- `T2DribbleCurriculumCfg.touch / straight / full`：三个阶段的差异配置。
- `T2DribbleEnvCfg.apply_training_stage()`：从完整基线重新应用阶段参数，避免阶段之间残留覆盖值。

| 阶段 | 初始球心 x / y（m） | 命令速度 / 初始朝向附近角度 | 地形与随机化 | 接近 / 首次触球 / 跌倒权重 |
| --- | --- | --- | --- | --- |
| `touch`（默认） | 0.4–0.55 / ±0.08 | 0.2–0.5 m/s / ±15° | 平地；关闭环境域随机化和本体观测噪声；无推扰 | 6 分/m / 2 分/次 / -5 分/次 |
| `straight` | 0.4–0.75 / ±0.10 | 0.3–1.0 m/s / ±30° | 平地；开启环境随机化、本体噪声；无推扰 | 1 分/m / 0.5 分/次 / -5 分/次 |
| `full` | 0.4–1.0 / 0 | 0–2.0 m/s / ±180° | 恢复原地形生成器、环境随机化、本体噪声和推扰 | 0 / 0 / -5 分/次 |

球位置是机器人初始朝向坐标系下的**球心位置**，不是脚球表面间隙。静态默认姿态的
31×31 网格检查显示 touch 的采样点均在 T2 几何视场内，与足部网格外包盒至少留有约 9 cm 间隙。
这不是动态接触验收。左右采样对称，不指定惯用脚。

三个阶段保持 31 个动作、321/342 维 actor/critic；相机安装、FOV、检测模型和 T2 电机参数不改。
`touch` 关闭环境 DR 后，沿用框架现有行为：DR 视觉延迟为零；几何 FOV、检测概率及角噪声仍由
当前 T2 感知模式控制。本体执行器配置里的随机指令延迟也仍保留。

## 新奖励

实现位于 `legged_lab/mdp/t2_dribble.py`，T2 专属事件/日志由 `t2_dribble_env.py` 管理：

1. **接近进展**：首次有效触球前，只有刷新本回合最小足球距离才奖励；来回移动不能反复得分。
   距离为脚链接原点到球心的三维距离代理，实际触球仍依靠足球接触传感器。
2. **首次有效触球**：真实足球接触力超过现有 5 N 阈值后，身体保持安全姿态、球接近地面 0.2 s
   才发一次奖金。安全姿态要求躯干倾角不超过 35°、根高度高于跌倒阈值 0.1 m，且没有触发跌倒。
   不要求持续贴球；持续压球或重复轻触不会重复发奖金。
3. **跌倒惩罚**：与环境的根高度/终止刚体接触判据一致，每次跌倒扣 5 分；超时、丢球不当作跌倒。

三个函数内部除以 `step_dt`，抵消
[Isaac Lab 2.3.2 RewardManager 的时间积分](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/managers/reward_manager.py)，
因此表内权重是每米/每事件的实际收益。
接近奖励仅在安全姿态下有效，首次触球奖金在跌倒时取消待确认；确认后再跌倒仍扣跌倒分。
`full` 恢复原表 V 的持续奖励权重，但保留新增跌倒惩罚，并非逐项完全相同的论文基线。

## 如何升级阶段

阶段**不自动跳转**。先训练 touch，根据 W&B 指标与播放确认表现，再新开 straight/full 运行。
每阶段日志分别为 `logs/t2_soccer_dribble_touch/`、`..._straight/`、`..._full/`。

重点看：

- `Dribble/first_touch_rate`：完成回合中，触球并通过稳定确认的比例。
- `Dribble/raw_foot_touch_rate`：有过超过阈值足球接触的比例；明显高于前项时重点检查触球后跌倒或球腾空。
- `Dribble/time_to_first_touch_success_s`：仅成功回合的首次有效接触耗时，不含后续 0.2 s 确认期。
- `Dribble/time_to_touch_capped_s`：失败回合按阶段最大回合时长计入，避免只看成功样本。
- `Dribble/fall_before_touch_rate`、`Dribble/fall_rate`：触球确认前跌倒比例、全部跌倒比例。
- `Dribble/initial_ball_in_fov_rate`：初始球位置在几何视场内的比例，不是带随机漏检后的检测成功率。

这些指标按已完成回合统计。建议先观察多个 rollout/检查点；例如触球率持续达到约 70%、
成功触球耗时约 3 s 以内，并且播放中可稳定触球，再考虑升级。这些是待验证的起步判据，
不是已验证的验收标准。straight 升级 full 还要观察持续带球、球速跟踪与跌倒率。

## 云端运行

在已安装本框架的 Isaac Lab conda 环境、仓库根目录执行，无新增 pip 依赖：

```bash
conda activate isaaclab
export OMNI_KIT_ALLOW_ROOT=1

# 可选的小规模真实仿真检查，无策略优化。
python legged_lab/scripts/smoke_soccer.py --task t2_soccer_dribble --dribble_stage touch --num_envs 16 --steps 100 --headless

# 第一阶段。3000 是本次训练预算，不是自动晋级阈值。
python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage touch \
  --num_envs 4096 --seed 42 --max_iterations 3000 --headless \
  --logger wandb --log_project_name t2_soccer --run_name touch_seed42
```

确认达到目标后，将下面的路径换成实际上一阶段 checkpoint：

```bash
python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage straight \
  --init_from "logs/t2_soccer_dribble_touch/替换为实际运行目录/model_3000.pt" \
  --num_envs 4096 --seed 42 --max_iterations 5000 --headless \
  --logger wandb --log_project_name t2_soccer --run_name straight_seed42

python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage full \
  --init_from "logs/t2_soccer_dribble_straight/替换为实际运行目录/model_5000.pt" \
  --num_envs 4096 --seed 42 --max_iterations 30000 --headless \
  --logger wandb --log_project_name t2_soccer --run_name full_seed42
```

上面的运行目录与 model 文件名都要替换成实际存在的路径。`--init_from` 加载 actor/critic、动作标准差和
观测归一化，保留新运行的优化器、从 0 开始新阶段的训练计时。它与 `--resume True` 互斥。
如果需要同一阶段继续训练，用 `--resume True --load_run <该阶段运行目录>`，不加 `--init_from`；
此时会恢复优化器和阶段内计时，`--max_iterations` 表示本次额外训练预算。
不同阶段修改了奖励与采样分布，不能将各阶段总奖励数值直接作为性能提升的依据。

播放需选择匹配阶段，避免使用错误的球位置/命令/地形，也可用 `--ball_velocity VX VY` 指定命令：

```bash
python legged_lab/scripts/play.py --task t2_soccer_dribble --dribble_stage touch --num_envs 1 --load_run "替换为实际运行目录"
```

有界面播放时默认在球底附近显示两组速度箭头：**绿色为指令速度，蓝色为球的实际水平速度**。
两者都使用世界坐标系的 XY 分量，长度共用标尺：默认 1 m/s 对应 0.5 m，最大长度 1.5 m；
低于 0.03 m/s 时隐藏对应箭头。绿色较粗，蓝色较细并略高，便于比较同方向时的长度。
实际速度取仿真球心线速度，不含自转或竖直分量，也不使用带噪声的策略观测。

箭头跟随球底高度，尾部略移到球外侧，避免被球体遮挡；支持多环境、reset 和命令重采样。
箭头只用于播放显示，没有碰撞或质量；无界面运行时不创建，不改变训练奖励或观测。
使用 `--ball_arrow_scale 1.0` 可以放大箭头，用 `--hide_ball_velocity_arrows` 关闭。
若希望比较固定的世界系 +X 方向球速，可在上述 play 命令末尾追加 `--ball_velocity 0.5 0`。

旧 T2 dribble checkpoint 按 `full` 阶段处理，旧日志需另加 `--experiment_name t2_soccer_dribble`；
新 checkpoint 存有机器人和阶段标识，直接恢复时阶段不匹配会明确报错，跨阶段用 `--init_from`。

## 本地上传与服务器拉取

本次只准备代码和命令，由用户提交、推送和启动训练。两个远端保持同一提交：

```powershell
# 本地 PowerShell，D:\实习文件\cph_t2_gait，当前分支 zzx/JOGA。
git add -A
git commit -m "Add staged T2 dribble exploration training"
git push origin HEAD:main
git push joga HEAD:zzx/JOGA
```

服务器使用个人仓库 `ZzxGeorge/G1-Joga` 的 main 时：

```bash
cd /root/gpufree-data/cph_t2_gait
git pull --ff-only origin main
```

服务器使用团队仓库 `Soccer-BFM/JOGA_reproduction` 的 zzx/JOGA 时，使用
`git pull --ff-only origin zzx/JOGA`（前提是云端 origin 指向团队仓库，且当前分支就是 zzx/JOGA）。
不要将本地的远端别名 joga 直接套用到新克隆的服务器仓库；新克隆通常只有 origin。
