# T2 走跑 AMP 与近球探索实验记录

后续训练对照、阶段交接与结果统一记入 [T2 盘带训练清单与实验日志](T2_DRIBBLE_PIPELINE.md)。本文保留 AMP 实现、命令及专项诊断。

2026-12-13 · `t2_soccer_dribble` · 基线提交 `599d492`

用户反馈纯 PPO 的 walk 会向前跳以匹配速度。V1 检查走跑专家能否引导左右交替迈步，V1.1 检查降低近球约束后能否兼顾自然追球和连续触球。两者共用一个走跑判别器。2026-12-14 用户反馈 masked walk 约 1 万轮后步态仍不自然，详见文末诊断。尚未取得对应曲线或回放。

## 1. 选模式与日志

| 参数 | 作用 | 默认实验目录（位于 logs 下） |
| --- | --- | --- |
| 不传 | walk 默认 masked，其他阶段默认 off | 同对应模式 |
| `--dribble_amp off` | 关闭 AMP 与 RSI，walk 仍用新版任务奖励 | `t2_soccer_dribble_<stage>` |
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

### V2 从头学步

```bash
python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage walk \
  --dribble_amp masked --num_envs 4096 --seed 42 --max_iterations 4000 --headless \
  --logger wandb --log_project_name t2_soccer --run_name walk_v2_seed42
```

4000 轮为观察预算。walk 无迭代课程，采用旧 T2 的 20 s 回合、五组命令、步态奖励及 PPO 超参数。保留足球 Runner、三帧历史、31 个动作和经验归一化。镜像损失按足球观测及 31 个关节重新映射，不加载旧里程计。新版建议从头验证，V1 walk 不支持直接续训 V2。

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

- walk 加载目录内全部 TXT，按 MotionWeight 选择文件，再在片段内取连续两帧。默认目录有 132 个文件、87,846 个可用帧对。预采样 200,000 个索引供判别器和参考状态初始化（RSI）复用。选择参考状态的概率固定为 80%，只映射身体 23 关节，保留环境初始 XY、yaw 和默认头腕，采用专家高度、倾斜与速度。播放不读专家文件。
- chase 起使用 walk、run 及以 turn、stand 开头的文件，实测水平速度筛选范围为 0.15–2.5 m/s。允许机体系 Z 轴角速度绝对值大于 0.25 rad/s 的低速转向帧。站立文件只保留低于 0.15 m/s 的相邻帧对，单独采样约 5%。各池内部按帧对均匀抽样。
- 从运动池估计单帧均值和标准差，两帧共用尺度。关节角、末端位置、根速度和关节速度的标准差下限分别为 0.05、0.03、0.1 和 0.4。标准化后裁剪到 ±5。AMP 尺度独立于策略归一化，跨阶段沿用已保存的尺度。
- 本地按 T2 XML 做正向运动学抽查，足端与踝 roll 链接原点吻合。专家手端相对肘 yaw 链接的偏移约为 `(-0.00092228, ±0.212, 0)` m，左正右负。采用该偏移避免沿用旧步态环境 0.26 m 的系统误差。

### motphys_t2 与 23 关节接口

`motphys_t2` 有 406 个 32 列 CSV，含 73 段 dribble、24 段 adjust。V1/V1.1 继续只用走跑专家。保留原始 25 个关节，方便后续单独研究头部动作。转换和两个 CSV 播放器统一使用 [t2_motion_csv.py](legged_lab/scripts/dataset/t2_motion_csv.py)，按列数自动识别，切片均为 Python 零起点、左闭右开。

| 字段 | 原始 32 列 | 兼容 30 列 |
| --- | --- | --- |
| 根位置与四元数 xyzw | `0:7` | `0:7` |
| 头部 yaw、pitch | `7:9` | 省略 |
| 左臂、右臂 | `9:13`、`13:17` | `7:11`、`11:15` |
| 腰 | `17:20` | `15:18` |
| 左腿、右腿 | `20:26`、`26:32` | `18:24`、`24:30` |

仓库的两个 23 关节播放器可自动识别 30、32、38 列 CSV，并提取身体关节。可选的 `--with_head` 限定输入为含头部的 32 或 38 列。仅 MuJoCo 的 qpos 将四元数转成 wxyz。需要给旧工具提供 30 列文件时，在仓库根目录运行下列命令。

```bash
python legged_lab/scripts/dataset/t2_motion_csv.py
```

默认输出到 `outputs/motphys_t2_23dof/`，保留原文件名和数值文本。该目录被 Git 忽略，其他机器可用同一命令生成。转换器 `csv_to_txt.py` 通过 `--path` 接受单个 CSV 或目录，默认写到 `outputs/t2_amp_txt/`。原始帧率尚未确认，转换器现有的 0.02 s 步长仅为既有设置，接入足球判别器前需要验证时间尺度、坐标系与速度计算。

### 在 31 关节 URDF 查看器里播放

加载 `legged_lab/assets/booster_t2/T2_v1p2_31dof.urdf` 后，建议导入 `outputs/motphys_t2_31dof_fixed/` 中的 CSV。按顺序运行以下两条命令，第一条导出原位姿版，第二条另存坐标校正版。

```bash
python legged_lab/scripts/dataset/t2_motion_csv.py --urdf31
python legged_lab/scripts/dataset/t2_motion_axes.py
```

每行 38 列，无表头。前 7 列为根位置和 xyzw 四元数，随后按 URDF 的 31 个运动关节排列，角度单位为弧度。左右腕各 3 个关节在原始数据中缺失，分别在零起点的 `13:16`、`20:23` 补零。头部、双臂、腰和双腿均保留采集值。未改时间顺序和帧率。

原位姿版 `outputs/motphys_t2_31dof/` 保留了源数据中的世界轴异常。校正脚本筛选躯干局部上轴在世界 Y 上的平均投影 < −0.85、世界 Z 跨度 > 1 m 且 Y 跨度 < 0.35 m 的片段。当前 406 个文件中命中 26 个，明细见 `outputs/motphys_t2_31dof_fixed_report.csv`。其余文件直接复制，包括 4 个 `run_to_sidestep_stop_*`。

对命中的动作，绕世界 X 轴转 −90°，平移变为 `(x, z − 首帧 z, −y)`，四元数左乘同一旋转并保持相邻帧符号连续。原始 −Y 缺少绝对地面高度，脚本通过 URDF 正向运动学计算双脚可视网格的最低点，以 21 帧滑窗中位数估计地面，遇到穿地时额外抬高根部。短时腾空可以保留。这里的高度仅供可视化，不能保证恢复真实接触时序，未用于 AMP 训练。

校验样例为 `catch_run_L30_run_R150.csv`。从零计数的第 83 帧，左右手腕均为 0°，右膝约 46.3°、右踝 pitch 约 30.2°、roll 约 14.2°。普通盘带可选 `dribble_normal_loop_normal_03.csv`。上述目录位于 Git 忽略的 outputs，导出不会切换走跑 AMP 的数据源。

## 4. 风格奖励和负样本

[SoccerAMP](rsl_rl/rsl_rl/algorithms/soccer_amp.py) 使用带梯度惩罚的 WassersteinDiscriminator。每轮收集 24 步，独立 Adam 学习率 0.0001，梯度惩罚系数 10，每次最多取 2048 对策略样本和等量专家样本。

**walk** 使用 1024、512、256 隐藏层，每轮更新 5 × 4 = 20 次。令 `S = (1 + tanh(0.4 D)) / 2`，有效控制步送入 PPO 的奖励为 `0.7 × r_task + 0.24 × S`，风格项不再乘 dt。首次判别器更新前和没有同回合前帧时只用原任务奖励。fixed 和 masked 在 walk 相同。

**带球阶段** 独立新建时隐藏层为 512、256，每轮更新 4 次。用新 walk 的 AMP checkpoint 初始化时沿用来源判别器宽度及统计，后续 resume 同样恢复。反向迁移到新版 walk 且尺寸不兼容时，`--init_from` 会重新初始化判别器和风格特征尺度。以下扣分公式仅用于带球阶段。

设 d 为机器人根部与球心的水平距离，D 为判别器输出。训练时的计算为

```text
u = clamp((d - 0.6) / (1.5 - 0.6), 0, 1)
m = 0.1 + 0.9 * (3*u² - 2*u³)
S = (1 + tanh(0.4 * D)) / 2
r_style = -2.0 * step_dt * m * (1 - S)
r_PPO = r_task + r_style
```

walk 和 fixed 的实际奖励权重恒为 1。其他阶段 masked 的 m 在 0.6 m 内为 0.1，1.05 m 处为 0.55，1.5 m 外为 1。足部触球时强制降到 0.1。仅在训练 Runner 合并一次风格项，原 RewardManager 的任务奖励和事件奖金保持原尺度。

带球阶段每步扣分上限远球为 0.04，近球 masked 为 0.004。自然动作的风格分接近 1 时扣分接近零。首次成功更新判别器之前、每回合首个控制步均不扣分。终止帧可计分，下一帧与上一回合断开。

fixed 和 masked 使用相同的负样本筛选，方便单独比较奖励权重。在带球阶段要求连续两帧的距离权重都严格大于 0.5，排除终止步、足部接触及最后一次接触后的 0.2 s。walk 无球距过滤。仅使用本轮合格负样本，每卡不足 256 对时跳过本轮判别器更新，PPO 继续。小规模测试若长期跳过，不可将随机判别器视为有效运动先验。

## 5. 观察曲线与验收

| 曲线 | 含义与判断 |
| --- | --- |
| `AMP/task_reward`、`AMP/style_reward` | 每步送入 PPO 的两部分均值。walk 有效帧的任务项已乘 0.7，风格项为正。带球阶段任务项原样保留，风格项为负。两项之和对应 PPO 接收的奖励 |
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
| 2026-12-14 | masked walk，用户反馈 | 约 1 万轮仍未学出自然步态。尚缺该次运行的配置快照、指标与回放 |
| 待运行 | L40 fixed / masked chase | 同源 walk 模型比较远球步态和近球触球行为 |
| 待运行 | carry → turn → full | 记录连续触球、共同位移、丢球恢复与步态保持情况 |

本地未运行 Isaac Lab、PhysX、PPO 训练或真实 viewport。原训练流程与其他曲线见 [训练说明](T2_DRIBBLE_TRAINING.md) 和 [奖励速查](T2_DRIBBLE_REWARDS_AND_METRICS.md)。

## 7. 2026-12-14 步态诊断

以下为旧 V1 的历史诊断，描述改版前的样本、奖励与初始化。当前 V2 以本文前六节为准。

### 本地数据复核

- 检查默认目录的 132 个 TXT、87,978 帧，每帧 83 个有限数值，帧间隔 0.02 s。按 T2 URDF 对全部帧复算双踝和双手位置，与 TXT 的四个末端相比，最大三维误差约 0.16 mm。用相邻位置和姿态复算机体系速度，未发现明显换轴或错列。
- 实际调用 walk 读取器得到 58 个文件、20,702 个运动帧对和 6,304 个站立帧对。运动帧对的后一帧中，约 37.1% 的机体系 Z 轴角速度绝对值超过 0.5 rad/s。包含转向动作，不能将文件名中的 forward 理解成纯直行。
- 运动帧对满足后帧关节速度约等于两帧关节角差除以 0.02 s，均方根误差 0.00133 rad/s。策略侧使用 PhysX 关节速度。建议从实际 rollout 比较这项残差分布，并对照两侧采用相同差分的判别器特征。尚未确认判别器依赖这种差异。

### 代码对照与待验证设计

- walk 的 masked 权重恒为 1。令 S 为映射到 [0,1] 的判别器分数，T 为每控制步的任务奖励。当前有效步为 `T - 0.04 × (1 - S)`。旧 t2_walk 每步为 `0.7 × T + 0.24 × S`。对于相同分差，旧版风格项变化幅度是当前的 6 倍。两边的任务奖励、终止收益和专家分布不同，不能按该倍数直接换算最优权重。
- 旧环境按每批重置数量的 80% 向下取整，从参考动作中初始化。足球环境从默认站姿和零速度开始。建议先对照匹配命令的参考状态初始化，保留静止起步测试。随后单独对照风格强度和低速步态约束。未实施。
- walk 的 command 直接决定机器人速度目标，chase 主奖励跟踪由球位置和球速构造的目标，carry 又要求球速跟踪 command。建议将局部运动参考与球速意图分开，策略侧只使用可部署的观测。该迁移问题不能解释 walk 自身的失败。
