# T2 走跑 AMP 与近球探索实验记录

2026-12-13 · `t2_soccer_dribble` · 基线提交 `599d492`

用户反馈纯 PPO 的 walk 会向前跳以匹配速度。V1 检查走跑专家能否引导左右交替迈步，V1.1 检查降低近球约束后能否兼顾自然追球和连续触球。两者共用一个走跑判别器。当前已完成代码和本地离线检查，尚无该版本的云端训练、播放或收敛结果。

## 1. 选模式与日志

| 参数 | 作用 | 默认实验目录（位于 logs 下） |
| --- | --- | --- |
| 不传或 `--dribble_amp off` | 保留原有 PPO | `t2_soccer_dribble_<stage>` |
| `--dribble_amp fixed` | 全程固定风格权重，作为对照 | `t2_soccer_dribble_<stage>_amp_fixed` |
| `--dribble_amp masked` | walk 全权重，后续按球距调节 | `t2_soccer_dribble_<stage>_amp_masked` |

**推荐从头跑一次 masked walk。** 在 walk 中，fixed 和 masked 的计算相同。做追球对照时，两组从同一份 walk 模型初始化即可。训练者手动决定何时进入 `walk → chase → carry → turn → full` 的下一阶段。原有 touch、straight、legacy_full 继续用 off。显式传入 `--experiment_name` 会覆盖上述目录。

## 2. 云端运行

在项目根目录用 Bash 执行。Git 已允许跟踪 `motion_amp_expert_t2/` 和 `motphys_t2/`，数据文件提交并推送后可随仓库同步。训练前确认云端默认目录下有 83 列走跑 TXT。目录不同可在 smoke 和 train 命令中增加 `--amp_motion_dir /实际路径/motion_amp_expert_t2`。播放不读取 TXT。

### 检查环境和数据

```bash
conda activate isaaclab
export OMNI_KIT_ALLOW_ROOT=1
find legged_lab/envs/booster/datasets/motion_amp_expert_t2 -maxdepth 1 -name '*.txt' | wc -l
for stage in walk chase; do
  python legged_lab/scripts/smoke_soccer.py --task t2_soccer_dribble \
    --dribble_stage "$stage" --dribble_amp masked --num_envs 16 --steps 100 --headless || break
done
```

本地完整目录有 132 个 TXT。检查启动时打印的选中文件和有效帧对数。smoke 只检查专家读取、64 维仿真特征、同回合帧对和前向输出，不执行优化器或写 checkpoint。随机初始化的判别器尚未更新，实际风格扣分为零。近球为主时负样本比例可能很低。

### V1 从头学步

```bash
python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage walk \
  --dribble_amp masked --num_envs 4096 --seed 42 --max_iterations 4000 --headless \
  --logger wandb --log_project_name t2_soccer --run_name walk_amp_seed42
```

4000 轮为第一轮观察预算，不能据此判定步态已通过。walk 的速度课程、方向课程、回合长度、足球遮罩和现有奖励权重均保留。若计划与纯 PPO 同条件比较，将模式换为 off，保持其他参数与观察窗口一致。

### 播放与同阶段恢复

把下列变量换成实际目录名和模型文件名。walk 可用 `--ball_velocity` 指定机器人世界系水平目标速度。建议先看 0.4、0.8、1.2 m/s，再观察斜向行走和停止。

```bash
RUN='实际walk运行目录名'
MODEL='model_实际编号.pt'
python legged_lab/scripts/play.py --task t2_soccer_dribble --dribble_stage walk \
  --dribble_amp masked --load_run "$RUN" --checkpoint "$MODEL" --num_envs 1 --ball_velocity 0.8 0
```

需要继续同一实验时执行下列命令。此处预算为追加训练轮数。

```bash
python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage walk \
  --dribble_amp masked --resume True --load_run "$RUN" --checkpoint "$MODEL" \
  --num_envs 4096 --seed 42 --max_iterations 1000 --headless --logger wandb --log_project_name t2_soccer
```

### V1.1 迁移到追球和控球

```bash
python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage chase \
  --dribble_amp masked --init_from "logs/t2_soccer_dribble_walk_amp_masked/$RUN/$MODEL" \
  --num_envs 4096 --seed 42 --max_iterations 3000 --headless \
  --logger wandb --log_project_name t2_soccer --run_name chase_masked_seed42
```

做 fixed 对照时只更换目标模式与运行名，保留同一个来源文件。后续 carry、turn、full 依次修改目标阶段、来源路径和运行名。候选模型需同时通过步态和足球行为验收。

| 操作 | 状态处理 |
| --- | --- |
| 同阶段 `--resume True` | 校验机器人、任务、阶段、AMP 模式和所选专家文件内容摘要。恢复策略、价值网络、动作标准差、观测归一化、PPO 优化器、课程时钟、判别器及其优化器、AMP 特征尺度和更新计数 |
| AMP 到 AMP 的 `--init_from` | 继承网络与两类归一化、判别器和其已更新次数。新建两个优化器，阶段计时从零开始，允许更换目标模式和阶段专家集 |
| PPO 与 AMP 之间的 `--init_from` | 只迁移原足球策略、价值网络和观测统计。首次启用 AMP 时重新初始化判别器 |
| 播放或导出 | 通过模式选择目录，只使用策略及观测归一化，不创建判别器 |

两种训练加载方式互斥。恢复会重置仿真和动作历史，不跨 checkpoint 拼帧。专家摘要包含文件名与原始内容，目录可移动，修改换行符也可能改变摘要。旧版无 AMP 元数据的足球模型按 off 处理。旧 `t2_walk` 的 23 动作策略没有接入。

## 3. 数据与特征

配置集中在 [T2LocomotionAmpCfg](legged_lab/envs/booster/t2_dribble_cfg.py)。[足球基础环境](legged_lab/envs/booster/soccer_base_env.py) 在自动重置前采集当前运动帧。Actor 仍为 321 维，Critic 为 342 维，策略控制 31 关节，50 Hz。球距、触球真值和 AMP 分数均不进入 Actor。

| 单帧顺序 | 维度 | 来源 |
| --- | ---: | --- |
| 关节角 | 23 | 左右臂、腰、左右腿，排除头 2 维和腕 6 维 |
| 左脚、右脚、左手、右手 | 12 | 相对根部，转入根坐标系 |
| 根线速度、角速度 | 6 | 机体系 |
| 关节速度 | 23 | 同关节角顺序 |

每条 TXT 轨迹的 `Frames[:, 7:71]` 对应上述 64 维，按时间拼接两帧为 128 维。文件应有至少两行、每行 83 个有限值、`FrameDuration=0.02` 秒。先构造相邻帧对，再要求两帧都通过筛选。不会跨文件或越过被排除的中间帧。

- walk 选择 `*walk_forward*.txt` 和 `stand*.txt`。从 chase 开始使用包含 walk、run 的文件以及 turn、stand 开头的文件。
- 实测水平速度范围分别为 0.15–1.35 和 0.15–2.5 m/s。允许机体系 Z 轴角速度绝对值大于 0.25 rad/s 的低速转向帧。站立文件只保留低于 0.15 m/s 的相邻帧对，单独采样约 5%。各池内部按帧对均匀抽样。
- 从运动池估计单帧均值和标准差，两帧共用尺度。关节角、末端位置、根速度和关节速度的标准差下限分别为 0.05、0.03、0.1 和 0.4。标准化后裁剪到 ±5。AMP 尺度独立于策略归一化，跨阶段沿用已保存的尺度。
- 本地按 T2 XML 做正向运动学抽查，足端与踝 roll 链接原点吻合。专家手端相对肘 yaw 链接的偏移约为 `(-0.00092228, ±0.212, 0)` m，左正右负。采用该偏移避免沿用旧步态环境 0.26 m 的系统误差。

新放入的 `motphys_t2` 有 406 个 32 列 CSV，含 73 段 dribble、24 段 adjust。V1/V1.1 未使用它们。后续接足球判别器前需确认原始帧率、关节映射、坐标系和速度计算。其 7、8 列为头部，不能直接用旧脚本的 `7:30` 切片提取身体关节。

## 4. 风格奖励和负样本

[SoccerAMP](rsl_rl/rsl_rl/algorithms/soccer_amp.py) 复用本仓库的 WassersteinDiscriminator 与带梯度惩罚的有界目标。网络隐藏层为 512、256，独立 Adam 学习率 0.0001，梯度惩罚系数 10。现有 PPO 每轮收集 24 步，整轮使用同一判别器。PPO 更新后再进行 4 次判别器更新，每次最多取 2048 对策略样本和等量专家样本。

设 d 为机器人根部与球心的水平距离，D 为判别器输出。训练时的计算为

```text
u = clamp((d - 0.6) / (1.5 - 0.6), 0, 1)
m = 0.1 + 0.9 * (3*u² - 2*u³)
S = (1 + tanh(0.4 * D)) / 2
r_style = -2.0 * step_dt * m * (1 - S)
r_PPO = r_task + r_style
```

walk 和 fixed 的实际奖励权重恒为 1。其他阶段 masked 的 m 在 0.6 m 内为 0.1，1.05 m 处为 0.55，1.5 m 外为 1。足部触球时强制降到 0.1。仅在训练 Runner 合并一次风格项，原 RewardManager 的任务奖励和事件奖金保持原尺度。

每步扣分上限远球为 0.04，近球 masked 为 0.004。自然动作的风格分接近 1 时扣分接近零。首次成功更新判别器之前、每回合首个控制步均不扣分。终止帧可计分，下一帧与上一回合断开。

fixed 和 masked 使用相同的负样本筛选，方便单独比较奖励权重。在带球阶段要求连续两帧的距离权重都严格大于 0.5，排除终止步、足部接触及最后一次接触后的 0.2 s。walk 无球距过滤。仅使用本轮合格负样本，每卡不足 256 对时跳过本轮判别器更新，PPO 继续。小规模测试若长期跳过，不可将随机判别器视为有效运动先验。

## 5. 观察曲线与验收

| 曲线 | 含义与判断 |
| --- | --- |
| `AMP/task_reward`、`AMP/style_reward` | 每控制步原任务奖励和实际风格扣分的均值。按同一采集窗口计算，不能直接与按回合汇总的 Train 曲线相加 |
| `AMP/mask_mean` | PPO 实际使用的平均权重。walk、fixed 应为 1 |
| `AMP/style_score` | 所有同回合有效帧对的归一化分数。首次学习前的值无行为解释力 |
| `AMP/far_ball_style_score`、`AMP/near_ball_style_score` | 按距离权重是否大于 0.5 分组，触球归入近球。walk 或无对应样本时省略 |
| `AMP/valid_sample_rate`、`AMP/update_skipped` | 合格负样本占全部环境步的比例，跳过判别器更新为 1 |
| `AMP/expert_score`、`AMP/policy_score` | 判别器更新批次中的专家和策略平均分。策略分只含筛选过的样本 |
| `AMP/discriminator_loss`、`AMP/gradient_penalty` | 含梯度惩罚的判别器总损失及惩罚分量。跳过更新时没有这组训练指标 |
| `Locomotion/flight_rate` | 双脚同时无地面接触的控制帧比例。高速跑步允许腾空 |
| `Locomotion/vertical_velocity_rms` | 每回合根部世界系垂直速度的均方根，单位 m/s |
| `Locomotion/synchronous_landing_rate` | 至少一脚新落地的帧中，双脚同帧新落地的比例。无落地事件的回合不参与均值 |

**walk** 在相同速度命令下看侧面播放，联合比较同步落地、腾空、垂直起伏、步频、速度误差、滑移和跌倒率。若腾空下降但步频和前进速度也下降，先排查站立或拖脚。

**chase** 比较远球接近速度、首次有效触球率与首触后位移。若近球停住，核对风格扣分、触球率和静止比例。距离加权的负惩罚仍可能诱导策略停在近球区域。

**carry / turn / full** 重点观察二次和三次触球率、共同推进距离、控球时间、丢球恢复与远球追赶步态。不要用跨阶段总奖励或不同判别器的绝对分数决定晋级。

## 6. 实验台账

| 日期 | 范围 | 结果 |
| --- | --- | --- |
| 2026-12-13 | 纯 PPO 用户反馈 | 观察到向前跳，暂无对应落地事件数据，尚不能判定跳跃类型 |
| 2026-12-13 | 本地 walk 专家 | 58 个文件，20,702 个运动帧对，6,304 个站立帧对 |
| 2026-12-13 | 本地后续阶段专家 | 130 个文件，46,522 个运动帧对，6,304 个站立帧对 |
| 2026-12-13 | CPU 离线验证 | 真实专家加合成策略帧的前向、梯度与奖励范围检查通过。单元测试覆盖 mask、重置、触球冷却、样本不足、模型恢复与阶段交接 |
| 待运行 | L40 masked walk | 记录 seed、环境数、run、checkpoint、步态曲线、播放和每轮耗时 |
| 待运行 | L40 fixed / masked chase | 同源 walk 模型比较远球步态和近球触球行为 |
| 待运行 | carry → turn → full | 记录连续触球、共同位移、丢球恢复与步态保持情况 |

本地未运行 Isaac Lab、PhysX、PPO 训练或真实 viewport。原训练流程与其他曲线见 [训练说明](T2_DRIBBLE_TRAINING.md) 和 [奖励速查](T2_DRIBBLE_REWARDS_AND_METRICS.md)。
