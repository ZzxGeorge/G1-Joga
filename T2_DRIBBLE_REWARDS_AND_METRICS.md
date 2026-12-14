# T2 盘带奖励与训练曲线速查

walk 默认使用正向 AMP 风格奖励。带球阶段可选走跑 AMP，在 Runner 中叠加单步风格扣分。见 [AMP 实验记录](T2_DRIBBLE_AMP.md#5-观察曲线与验收)。

适用范围为 2026-12-13 五阶段提交 `91cf57c` 中的 `t2_soccer_dribble`，以及可选的旧版对照。下文按代码定义解释曲线，示例数字用于演算。实际运行的参数以该次日志中的 `params/env.yaml` 和 `params/agent.yaml` 为准。

[按阶段看图](#按阶段看图) · [计分和统计口径](#计分和统计口径) · [全部权重](#全部权重) · [奖励公式](#奖励公式) · [行为指标](#行为指标) · [训练和优化曲线](#训练和优化曲线) · [常见现象](#常见现象) · [代码索引](#代码索引)

## 按阶段看图

| 阶段 | 优先回答的问题 | 建议同屏对照的曲线 |
| --- | --- | --- |
| `walk` | 机器人是在连续迈步，还是原地晃动或滑行？ | `Locomotion/velocity_error`、`forward_speed`、`standstill_rate`、`step_frequency`、`stride_length`、`foot_slip`、`fall_rate`，本行均属 Locomotion |
| `chase` | 足球还没滚远时是否就会主动跟进？ | `Dribble/chase_speed`、`Dribble/post_touch_displacement`、`Dribble/post_touch_window_rate`、`Chase/radial_speed_1_2m` |
| `carry` | 第一脚后能否再触球并一起向目标移动？ | `Dribble/second_touch_rate`、`Dribble/third_touch_rate`、`Dribble/controlled_distance`、`Dribble/controlled_time_rate` |
| `turn` | 角度放宽后能否重新控球？ | `Curriculum/heading_deg`、`Dribble/recovery_time`、`Dribble/lost_ball_rate`、`Dribble/velocity_error` |
| `full` | 速度、方向、扰动同时变化时能否持续盘带？ | `Dribble/controlled_distance`、`Dribble/velocity_error`、`Dribble/lost_ball_rate`、`Dribble/fall_rate`、`Train/mean_episode_length` |

**针对旧 full 约 7k 轮时“只踢一脚”的现象**，先看有效首触率与二次触球率之间的落差，再看首触后 1 秒位移和按球距分组的朝球速度。只有远距离组速度高时，才有证据支持“主要在接近丢球边界时才移动”的推测。旧日志无法事后补出当时没有记录的字段。

## 计分和统计口径

### 一次动作如何计分

每个策略步 `Δt = 0.005 × 4 = 0.02 s`。每秒 50 步。表中的权重已经包含正负号。

- **连续项**每步得分为 `权重 × 原始值 × 0.02`。walk 三轴完全匹配时，每项单步得 0.06 分，三项合计 0.18 分，之后再做 AMP 融合。
- **事件项** `valid_step`、`alternating_steps`、`first_valid_touch`、`repeat_touch`、`fall` 在函数内先除以 Δt，一次事件直接按权重计分。新版 walk 保留步频诊断，取消落脚奖金。
- **进展项** `approach_progress` 也抵消 Δt，按米计分。chase 中刷新最小距离 5 cm 得 `2 × 0.05 = 0.10` 分。
- `foot_swing_height`、`soft_landing` 只在落地帧有值，仍按连续项乘 Δt。不要把它们的权重当作单次扣分。
- 负权重项在图上通常小于等于 0。往 0 靠近表示累计扣分减少，也可能是回合更短或脚根本没动。

### 为什么奖励曲线和行为曲线对不上

| 曲线 | 一个数据点如何形成 | 影响解读的因素 |
| --- | --- | --- |
| `Episode_Reward/<奖励名>` | 每次重置先取这一批结束回合的该项累计得分均值，除以**阶段最大回合秒数**，再对本轮各次重置的结果等权平均 | 已乘权重。提前跌倒也使用完整时限作分母。禁用项可能保留为零线 |
| `Locomotion/*`、`Dribble/*`、`Chase/*` | 先在每个已完成回合内计算，再拼接本轮有该指标的回合取均值 | 长短回合等权。条件指标缺样本会省略。没有点和数值为 0 含义不同 |
| `Episode/fall_rate` | 先计算每次重置批次内的跌倒比例，再对各批次等权平均 | 批次大小不同会与按回合计的 `Locomotion/fall_rate` 有差异 |
| `Train/mean_reward`、`Train/mean_episode_length` | 最近最多 100 个已结束回合的滑动平均 | 和本轮各分项使用的样本窗口、分母都不同，无法直接把奖励曲线相加还原 |

举例，carry 最长 15 s。如果这一步重置的 10 个回合中 2 个跌倒，这批 `Episode_Reward/fall` 为 `−5 × 2 / 10 / 15 ≈ −0.0667`。如果只有这批，`Dribble/fall_rate` 为 0.2。同理，carry 每回合都拿到一次首触奖金时，`Episode_Reward/first_valid_touch` 也只有 `0.3 / 15 = 0.02`。

最大时长依次为 walk 20 s、chase 12 s、carry 15 s、turn 18 s、full 20 s。旧 touch、straight、legacy_full 分别为 8、15、20 s。训练启动时首批环境随机化回合计时，首批短回合会影响累计距离和长度。

分项计分和重置分母依据 [Isaac Lab 2.3.2 RewardManager 源码](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/managers/reward_manager.py#L93-L145)。本仓库的 [OnPolicyRunner](rsl_rl/rsl_rl/runners/on_policy_runner.py) 负责下一层聚合。

## 全部权重

### walk V2

沿用 [T2RewardCfg](legged_lab/envs/booster/t2_walk_cfg.py#L47) 的 21 项权重。以下名称对应 `Episode_Reward/` 后缀。总任务分进入 Runner 后再按 [AMP 融合公式](T2_DRIBBLE_AMP.md#4-风格奖励和负样本) 计分。

| 奖励项 | 权重 | 原始值与用途 |
|---|---:|---|
| `track_lin_vel_x_exp`、`track_lin_vel_y_exp`、`track_ang_vel_z_exp` | 各 3 | 三轴分别取 exp(−误差² / 0.5²)。机体系水平速度、世界系角速度以 0.1 新值滤波 |
| `lin_vel_z_l2`、`ang_vel_xy_l2` | −1、−0.05 | 机体系垂直速度平方、横滚俯仰角速度平方和 |
| `energy`、`torque` | −1e−8、−1e−6 | 关节功率向量范数、力矩平方和 |
| `dof_vel_l2`、`dof_acc_l2` | −1e−5、−1e−7 | 关节速度、加速度平方和 |
| `action_rate_l2` | −0.1 | 足球环境中相邻两步 31 维动作差的平方和 |
| `undesired_contacts` | −1 | 指定非足部链接在接触历史内净接触力超过 1 N 的数量 |
| `body_orientation_l2`、`waist_pitch_roll_deviation` | −3、−5 | 躯干重力水平投影平方和、腰部 pitch 和 roll 偏离默认值的平方和 |
| `termination_penalty` | −1000 | 非超时终止，按 0.02 s 积分后 −20 分，不再叠加旧 walk 的 −5 分 |
| `feet_slide`、`feet_too_near` | −0.25、−2 | 接触脚水平速率之和、双踝三维距离低于 0.2 m 的差值 |
| `feet_stumble`、`dof_pos_limits` | −2、−20 | 足部水平受力超过竖直受力绝对值的 5 倍、关节超限量 |
| `feet_y_distance` | −8 | 横向目标绝对值低于 0.1 时，机体系左右脚横向间距偏离 0.2 m 的绝对值 |
| `joint_vel_when_no_move_command` | −0.1 | 三维命令模长 <0.1 时关节速度平方和，封顶 0.5 |
| `still_when_move_command` | −2 | 三维命令模长 ≥0.1 时的水平速度误差，加 0.5 倍转向速度误差，水平速度低于 0.08 时再加 0.5 |

### 足球阶段和历史 walk

下表 walk V1 列只用于解读旧日志。其余列来自 [阶段配置](legged_lab/envs/booster/t2_dribble_cfg.py)。**· 表示权重为零**。旧日志中的 full 对应 legacy_full。

| 奖励项 | walk V1 | chase | carry | turn | full | touch | straight | legacy_full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `robot_velocity_tracking` | 4 | · | · | · | · | · | · | · |
| `robot_forward` | 1.5 | · | · | · | · | · | · | · |
| `heading_alignment` | 0.5 | · | · | · | · | · | · | · |
| `standstill` | -1 | · | · | · | · | · | · | · |
| `valid_step` | 0.1 | 0.08 | 0.04 | · | · | · | · | · |
| `alternating_steps` | 0.06 | 0.05 | 0.03 | · | · | · | · | · |
| `chase_velocity` | · | 3 | 1.5 | 0.8 | 0.4 | · | · | · |
| `control_zone` | · | 1 | 1 | 1 | 1 | · | · | · |
| `controlled_velocity` | · | · | 3 | 3 | 3 | · | · | · |
| `joint_progress` | · | · | 3 | 3 | 3 | · | · | · |
| `loose_ball` | · | · | -0.6 | -0.6 | -0.5 | · | · | · |
| `ball_velocity_along_command` | · | · | 1 | 1 | 1 | 0.2 | 1.5 | 1.5 |
| `face_ball` | · | 0.5 | 0.3 | 0.4 | 0.5 | 0.1 | 0.5 | 1 |
| `approach_progress` | · | 2 | · | · | · | 6 | 1 | · |
| `first_valid_touch` | · | 1 | 0.3 | · | · | 2 | 0.5 | · |
| `repeat_touch` | · | · | 0.5 | 0.3 | 0.2 | · | · | · |
| `fall` | -5 | -5 | -5 | -5 | -5 | -5 | -5 | -5 |
| `upright` | 0.8 | 0.7 | 0.5 | 0.6 | 0.7 | 0.5 | 1 | 1 |
| `pose` | 0.2 | 0.2 | 0.2 | 0.3 | 0.4 | 0.1 | 0.25 | 1 |
| `foot_clearance` | · | · | -0.3 | -0.6 | -1 | -0.5 | -1 | -2 |
| `foot_swing_height` | · | · | -0.05 | -0.1 | -0.15 | -0.1 | -0.25 | -0.25 |
| `foot_slip` | -0.15 | -0.15 | -0.15 | -0.15 | -0.15 | -0.1 | -0.1 | -0.1 |
| `soft_landing` | -1e-5 | -1e-5 | -1e-5 | -1e-5 | -1e-5 | -1e-5 | -1e-5 | -1e-5 |
| `feet_too_close` | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 |
| `joint_position_limits` | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 |
| `self_collisions` | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 |
| `action_rate` | -0.02 | -0.02 | -0.025 | -0.04 | -0.05 | -0.025 | -0.05 | -0.1 |
| `torso_angular_velocity` | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 |
| `angular_momentum` | · | · | -0.003 | -0.006 | -0.01 | -0.02 | -0.02 | -0.02 |
| `ball_in_zone` | · | · | · | · | · | 0.1 | 0.5 | 1.5 |
| `ball_velocity_match` | · | · | · | · | · | 0.2 | 2 | 2 |

## 奖励公式

下文给出乘权重前的量。事件项直接写触发条件和实际计分单位。所有距离单位为 m，速度为 m/s，角度进入三角函数时用弧度。

| 记号 | 在代码中的含义 |
| --- | --- |
| `c, s, u` | 世界系 XY 速度命令、模长和方向。`s = norm(c)`，`u = c / max(s, 1e-6)`。walk 指定机器人速度，其余阶段指定球速。运动指令标志 `M = 1[s > 0.05]` |
| `v, b` | 仿真中的机器人根部、球心水平线速度，均为世界系。奖励可用真值，策略不直接获得这些真值 |
| `x, y, d, e` | 球相对根部在机器人朝向系的前向、横向坐标，`d = sqrt(x²+y²)`。e 是世界系从根部水平指向球的单位向量，分母下限 1e-6 |
| `1[条件]`、`pos(z)` | 条件成立为 1，否则 0。`pos(z) = max(z,0)`。点积 `v·u` 表示沿命令方向的有符号速度 |
| `安全` | 躯干倾角 ≤35°，根部相对环境原点高度 >0.6 m，且没有跌倒。倾角本身不终止回合 |
| `近地` | 球心相对环境原点高度 <0.11+0.04=0.15 m。采用地形块原点高度近似局部地面 |
| `接地`、`落地` | 足部经过地形过滤的力模长 >1 N 为接地。上一策略步未接地、本步接地为落地。左右脚分别判断 |

### 行走与落脚

| 奖励 | 原始值或触发条件 | 作用与读图提示 |
| --- | --- | --- |
| `robot_velocity_tracking` | `exp(−norm(v−c)² / 0.4²)` | 同时匹配机器人速度大小和方向。零命令时奖励停稳 |
| `robot_forward` | `M × min(pos(v·u), s) / max(s,0.3)` | 只奖正向速度，超过目标不再增加。横向误差由跟踪项处理 |
| `heading_alignment` | `M × pos((cos(yaw),sin(yaw))·u)` | 鼓励身体正面朝向命令。站着朝向正确也能得分 |
| `standstill` | `M × 1[norm(v) < 0.08]` | 运动命令下低速扣分。按每帧判断，没有额外的等待时间 |
| `valid_step` | 每次符合下述判定的落脚计 1 次 | 鼓励身体和摆动脚一起前进。每个策略步最多计一次 |
| `alternating_steps` | 当前有效落脚与上一次有效落脚为不同侧 | 在有效落脚基础上另加一次奖励。第一步无交替奖，普通无效落地不更新上一次有效侧 |

**有效落脚的全部条件**包括安全、有运动指令、该脚此前曾支撑、本帧单侧新落地且另一脚仍着地。腾空时长在 0.09–0.65 s 之间，摆动峰值高度 ≥0.025 m。相对该脚最后的支撑位置，脚和根部在目标方向的投影位移分别至少 0.06 m 和 0.03 m。chase 用朝球方向 e，其余阶段用命令方向 u。该判据会排除原地踏步和双脚同时落地。

### 追球、控制距离与共同前进

先区分三个容易混淆的量。

- **速度放宽量** `a = 0.12 × pos(s−0.9)`。速度不超过 0.9 m/s 时 a 为 0。
- **距离权重** `G = exp(−(pos(d−0.60−a) / 0.40)²)`。仅看水平距离。在低速命令下，距离 0.6、1.0、1.4 m 时分别约为 1、0.368、0.018。
- **矩形控球区**前向 `0.35 ≤ x ≤ 0.65+a`，横向 `abs(y) ≤ 0.25`。记 `dx = pos(0.35−x) + pos(x−0.65−a)`，`dy = pos(abs(y)−0.25)`。统计中的“受控”需要同时位于矩形内且球近地。

| 奖励 | 原始值 | 作用与读图提示 |
| --- | --- | --- |
| `chase_velocity` | `exp(−norm(v−v追)² / 0.4²)`，追赶目标见下 | 让机器人在球离开时跟进。跟随错误方向的球也可能得分，要对照球速误差 |
| `control_zone` | `exp(−(dx²+dy²) / 0.4²)` | 矩形内得满分，边界外平滑衰减。该项不要求球近地或有移动 |
| `controlled_velocity` | `G × exp(−norm(b−c)² / 0.45²)` | 奖励近距离球速匹配。球滚远后即使速度准确，得分也会衰减。零命令时鼓励把球留在近处并停住 |
| `joint_progress` | `G × min(q,s) / max(s,0.3)`，q 见下 | 只有人球同时向指令方向前进才有收益。这里的 joint 表示共同运动，与关节角无关 |
| `loose_ball` | `clip(d−1.0−a, 0, 2)` | 随球距扩大逐渐扣分，超过上限后不再加重。和丢球终止单独计算 |
| `ball_velocity_along_command` | 当 `s > 0.1` 且 `d < 0.4+0.25s` 时取 `clip(b·u,0,2.5)/2.5`，否则为 0 | 鼓励近距离向前推球。独立于 G，只看球的正向投影，未要求人也前进 |
| `face_ball` | `exp(−2 × (1−x/max(d,1e-6)))` | 正前方最大，侧面约 0.135，正后方约 0.018。判断根部朝向，不保证相机看到球 |

**追赶目标**先求 `k = 1.2 × pos(d−0.45)`。仅 chase 阶段再取 `k = max(k, pos(min(s,0.35)−norm(b)))`，避免在近处静止球前提前停下。将 `b + k × e` 的模长限制到 1.2 m/s 得到 `v追`。例如球在正前方 0.5 m、静止、命令 0.6 m/s 时，chase 的追赶目标为 0.35 m/s，carry 为 0.06 m/s。

**共同前进速度 q** 先对 v 和 b 分别做指数平滑，回合开始置零，每步采用 `新值 = 旧值 + (1−exp(−0.02/0.25)) × (当前值−旧值)`。安全、近地且 M 为 1 时，`q = pos(min(平滑v·u, 平滑b·u))`，其余为零。球已滚走而机器人停住时，滤波残余会衰减，不会长期得分。该项不强制发生触球，初始滚动球也可能产生收益。

### 接近、触球与跌倒

| 奖励 | 计算和限制 | 含义 |
| --- | --- | --- |
| `approach_progress` | 取两脚链接原点到球心的最小三维距离 D。安全且此前首触未确认、未处于待确认期间，按 `pos(历史最小D−当前D)` 计米 | 只奖励新纪录。历史最小值每步都会更新，即使当步因姿态不安全没拿分。D 是几何代理，不能代替实际足球接触 |
| `first_valid_touch` | 一回合最多一次。首次满足起触条件且通过稳定确认时发奖 | 记录成功接触的起点，奖金在确认帧结算。权重为零的带球阶段仍统计首触 |
| `repeat_touch` | 每次独立的后续触球满足位移、时间、距离条件并通过确认时发奖 | 不指定脚面或左右脚。只数合格的再次触球，持续压球不会逐帧得分 |
| `fall` | 根部相对高度 <0.5 m，或 trunk、head_pitch_link 任一刚体的历史净接触力模长 >1 N | 满足任一条件即终止并扣 5 分。接触不限地面。仅丢球或超时无跌倒扣分，同时满足跌倒仍扣分 |

**首触判定**使用球对左右足部的过滤接触力。历史窗口内任一脚力模长 >5 N，且上一策略帧合并接触标志为假，才产生新起触。要求起触时安全、近地，并再保持这两个条件 0.2 s（10 个策略步）。无需持续贴球。未通过时需要新的接触起点。首触不终止回合。

**再次触球**在已有有效首触后，要求合并接触标志连续为假至少 0.08 s，距上次有效起触至少 0.25 s，当前有运动命令且 G ≥0.5。与上次有效起触位置相比，根部和球心沿**当前**指令方向的净位移分别 ≥0.12 和 ≥0.10 m。再次起触也要安全、近地并保持 0.2 s。命令改变会影响投影，相邻两次接触未完全分离时换脚也不会重复计数。

**丢球终止**在 chase、carry、turn、full 分别为 d >4、2.5、3、5.5 m。walk 关闭，三个旧阶段均为 d >5.5 m。没有独立的单次丢球扣分。

### 姿态、足部与运动约束

以下 12 项均按连续项计分。脚高 h 取脚链接原点世界高度，减环境原点高度，再减 0.04 m。脚速 f 取该链接世界系 XY 速度模长。求和按左右脚或全部对应关节执行。

| 奖励 | 原始值 | 作用与读图提示 |
| --- | --- | --- |
| `upright` | `exp(−(gx²+gy²)/0.2)`，g 为躯干坐标系的重力单位向量 | 鼓励躯干保持直立。与 35° 触球门限分开计算 |
| `pose` | `exp(−mean((关节角相对默认值的偏差/σ)²))`，31 个关节取均值。M 为 1 时 σ=0.6 rad，否则 0.3 rad | 约束偏离默认姿态的程度。高分也可能来自长时间站立 |
| `foot_clearance` | `M × Σ(abs(h−0.10) × f)` | 水平移动越快，偏离 10 cm 的代价越大。脚不动时为零，不单独驱动抬脚 |
| `foot_swing_height` | `M × Σ(落地标志 × (本次摆动峰高/0.10−1)²)` | 落地时衡量之前的摆脚峰值，过高过低都扣分 |
| `foot_slip` | `M × Σ(接地标志 × f²)` | 抑制支撑脚滑动，对快速滑移更敏感。与下方同名行为指标的平方及筛选条件不同 |
| `soft_landing` | `M × Σ(落地标志 × norm(脚地接触力))` | 降低落脚冲击。取落地帧力模长，未对整个支撑期积分冲量 |
| `feet_too_close` | `1−exp(−200 × pos(0.10−双脚水平距离)²)` | 脚链接原点水平间距小于 10 cm 才扣分 |
| `joint_position_limits` | `Σ(pos(软下限−关节角)+pos(关节角−软上限))` | 惩罚超出软限位的角度总量。曲线负值由超限幅度和持续时间共同决定 |
| `self_collisions` | 每个自碰撞传感器在历史窗口内任一过滤力模长 >10 N 记 1，求和 | 惩罚受监测的自接触。按传感器计数，一对刚体可能影响多个传感器 |
| `action_rate` | `Σ(本步动作−上步动作)²` | 抑制 31 维裁剪后动作的突变。没有再除以时间，也没有乘关节目标缩放 0.25 |
| `torso_angular_velocity` | `躯干局部角速度x² + y²` | 限制躯干滚转和俯仰晃动，未直接处罚绕局部 z 轴转向 |
| `angular_momentum` | `norm(L)²`，L 为全身绕整体质心的角动量，含各刚体质心相对运动和自身转动 | 大幅摆臂、扭身可能加重扣分。比较实际分项，单看小权重无法判断影响 |

### 只在旧课程使用的两项

| 奖励 | 原始值 | 解读 |
| --- | --- | --- |
| `ball_in_zone` | `exp(−((x−0.2)²+y²))` | 最佳点在正前方 0.2 m。新课程改用容许区间 `control_zone` |
| `ball_velocity_match` | `exp(−norm(b−c)²)` | 不随人球距离衰减。例如命令 0.5 m/s、静止球，原始值约 0.779，旧 full 加权后约 1.558 分/s。新课程的 `controlled_velocity` 加入距离权重并改变误差尺度 |

## 行为指标

下表使用可直接搜索的完整字段名。比例取值 0–1。除特别说明，均先按回合计算，再对本轮完成且有相应样本的回合等权平均。以下曲线是诊断量，不再作为额外奖励加入总分。

### 行走能力

| 字段 | 计算口径和单位 | 怎样看 |
| --- | --- | --- |
| `Locomotion/robot_speed` | 所有帧的平均 `norm(v)`，m/s | 包含横向、后退和零指令。要与正向投影一起看 |
| `Locomotion/forward_speed` | 仅 M 为 1 的帧，平均 `v·u`，m/s | 负数代表反向。chase 仍按命令方向投影，朝球方向另看 chase_speed |
| `Locomotion/standstill_rate` | M 为 1 的帧中，根部速度 <0.08 m/s 的比例 | 下降说明静止减少。侧滑或摇晃也能使它下降 |
| `Locomotion/velocity_error` | 仅 walk。全回合平均 `norm(v−c)`，m/s | 越小越贴合指令，含方向误差和零命令 |
| `Locomotion/yaw_rate_error` | walk 每帧世界系 yaw 角速度绝对误差的回合均值，rad/s | 越小越接近转向指令 |
| `Locomotion/tracking_termination_rate` | walk 双脚持续支撑或航向偏差超限触发重置的回合比例 | 结合跌倒率和命令类别定位失败，可同时触发 |
| `Locomotion/step_frequency` | 有效落脚总数 ÷ 实际观测秒数，步/s | 左右脚合计，包含站立时间。脚尖挪动或双脚同时落地可能不计数 |
| `Locomotion/stride_length` | 有效落脚中，同一只脚从上次支撑位置到新落点的前进投影均值，m | 无有效步则省略。和左右脚之间的间距不同 |
| `Locomotion/double_support_rate` | 双脚同时接地的帧数 ÷ 全部帧数 | 接近 1 且步频很低时检查站立或拖脚。极低时也要检查跳跃、跌倒 |
| `Locomotion/foot_slip` | 每帧左右支撑脚的水平速率之和，再对全回合取均值，m/s | 没有平方，也不筛选运动命令。脚不接地贡献 0。结合支撑率看 |
| `Locomotion/fall_rate` | 跌倒回合数 ÷ 已完成回合数 | 全阶段通用。比按重置批次统计的 `Episode/fall_rate` 更适合比较策略 |

### 触球与感知

walk 屏蔽球观测，不输出 Dribble 和 Chase 两组指标。其余阶段即使某项奖金为零，仍可观测对应行为。

| 字段 | 计算口径和单位 | 怎样看 |
| --- | --- | --- |
| `Dribble/initial_ball_in_fov_rate` | 回合初始化时球位于相机几何视场内的回合比例 | 不含随机漏检、视觉延迟或后续跟踪情况。高值不能证明全程看得见 |
| `Dribble/raw_foot_touch_rate` | 曾发生足部与球接触力越过 5 N 阈值的回合比例 | 不要求稳定确认。显著高于有效首触率时检查触球后姿态、球高和提前结束 |
| `Dribble/first_touch_rate` | 至少完成一次稳定确认的回合比例 | 能完成第一脚的基本指标。单独看无法证明会跟球 |
| `Dribble/second_touch_rate` | 有效触球数 ≥2 的回合数 ÷ 全部完成回合数 | 分母包括没有首触的回合。若想估计首触后再触球的比例，同批次用二触率除以非零的首触率 |
| `Dribble/third_touch_rate` | 有效触球数 ≥3 的回合比例 | 和二触率一起判断持续性。应满足三触率 ≤ 二触率 ≤ 首触率 ≤ 原始触球率 |
| `Dribble/valid_touch_count` | 每回合有效触球次数的平均值，次/回合 | 包含首触及符合进展条件的后续触球。并非接触帧数 |
| `Dribble/time_to_first_touch_success_s` | 仅成功回合，从重置到最终通过确认的首触起点所用秒数 | 不包含后续 0.2 s 确认。成功样本减少时该均值可能反而变好 |
| `Dribble/time_to_touch_capped_s` | 成功取首触起点耗时，失败统一取阶段最大回合时长，再平均，s | 提前跌倒仍按时长上限。若成功率为 p、成功平均耗时为 t，则同一批样本为 `p×t+(1−p)×时长上限` |
| `Dribble/time_between_touches` | 有至少两次有效触球的回合内，相邻有效起触时刻差的均值，s | 先按回合求平均。间隔短且共同距离很小，可能只有小幅反复拨球 |
| `Dribble/fall_before_touch_rate` | 跌倒且尚未确认首触的回合比例 | 已碰球但还在等待确认时跌倒也计入。分母为全部完成回合 |
| `Dribble/fall_rate` | 跌倒回合比例 | 与同一阶段的 `Locomotion/fall_rate` 使用同一判据和样本 |
| `Dribble/lost_ball_rate` | 结束时 d 严格超过阶段丢球阈值的回合比例 | 跌倒、丢球和超时可同帧发生，不能用 1 减各比例推算成功率 |

### 控球、跟进与追赶

| 字段 | 计算口径和单位 | 怎样看 |
| --- | --- | --- |
| `Dribble/ball_distance` | 全回合平均根部到球心的水平距离 d，m | 与足部到球心的三维接近距离不同。极小也可能把球夹在脚间 |
| `Dribble/velocity_error` | 全回合平均 `norm(b−c)`，m/s，含零命令及远球 | 越小越好。没有距离衰减，可能出现球速准确而机器人追不上的情况 |
| `Dribble/controlled_time_rate` | 位于矩形控球区且球近地的帧数 ÷ 全部帧数 | 静止也可满足，因此需要同时看共同距离 |
| `Dribble/controlled_distance` | 回合内累加 `1[受控] × q × 0.02`，m | 与 `joint_progress` 共用 q，但不乘 G、不按命令速度封顶或归一化。是累计正向距离，不能当作起终点净位移 |
| `Dribble/chase_speed` | 仅 d >1 m 时平均 `v·e`，m/s | 正值表示朝球移动。球可能跑得更快，人球间距仍在增大 |
| `Dribble/recovery_time` | 从 d >1 m 开始，直到首次回到矩形控球区且球近地的时长，s。按回合平均成功恢复事件 | 初始远球也可触发计时。未恢复的片段被排除，需与丢球率联看 |
| `Dribble/post_touch_window_rate` | 确认首触并从起触时刻起收满 1 s 数据的回合比例。50 Hz 下含起点共需 51 帧 | 分母为全部完成回合。覆盖率太低时，下面两条曲线只代表少量成功样本 |
| `Dribble/post_touch_robot_speed` | 仅完整窗口，平均根部水平速率，m/s | 不区分前后方向。大幅摇晃也会增大速率 |
| `Dribble/post_touch_displacement` | 仅完整窗口，根部在起触点到约 1 s 后的水平净位移模长，m | 不区分朝向。速度高而净位移低时检查往返、原地调整和失稳 |

**分球距的追球曲线**均取对应距离区间内的平均 `v·e`，单位为 m/s。区间左闭右开。回合从未进入该区间就不参与该组均值，各组样本不同。

| 字段 | d 的范围 | 主要用途 |
| --- | --- | --- |
| `Chase/radial_speed_0_0.5m` | [0, 0.5) | 近球时是否仍向球冲撞，减速或让位可能合理 |
| `Chase/radial_speed_0.5_1m` | [0.5, 1) | 触球后是否及时跟进 |
| `Chase/radial_speed_1_2m` | [1, 2) | 常规追赶是否已经启动 |
| `Chase/radial_speed_2_3m` | [2, 3) | 对照 carry 的 2.5 m 终止线，注意采样范围被截断 |
| `Chase/radial_speed_3_4m` | [3, 4) | 较远距离追球，仅部分阶段有足够样本 |
| `Chase/radial_speed_4_5.5m` | [4, 5.5) | full 中核查是否只在接近终止距离时开始移动 |

## 训练和优化曲线

W&B 默认横轴是 PPO 迭代号。每个环境每轮采集 24 步，约 0.48 s 仿真时间。单进程 4096 环境每轮采集 98,304 个样本。W&B 页面若开启平滑，先看原始点再判断课程切换处的变化。

### 训练进度与课程

| 字段 | 含义 |
| --- | --- |
| `Train/mean_reward` | 近 100 个完成回合的未折扣累计总分均值。分数上升时，先区分回合延长和单位时间表现改善 |
| `Train/mean_episode_length` | 同一窗口的平均策略步数。乘 0.02 得秒。walk、chase、carry、turn、full 的满回合分别为 1000、600、750、900、1000 步 |
| `Train/mean_reward/time`、`Train/mean_episode_length/time` | TensorBoard 等支持时间横轴的日志额外记录，横轴为累计采集与学习时间。当前 W&B 路径跳过这两条 |
| `Curriculum/iteration` | 环境训练步数整除 24 的阶段内迭代计数。重置单个回合不会清零。跨阶段初始化从 0 开始，同阶段恢复则接续 |
| `Curriculum/dribble_stage` | 新版编码 0 walk、1 chase、2 carry、3 turn、4 full、5 touch、6 straight、7 legacy_full。旧三阶段历史日志的 0/1/2 分别表示 touch/straight/full |
| `Curriculum/speed_limit` | turn 的速度上限 1.2 m/s。新版 walk 无迭代课程，不输出此项 |
| `Curriculum/heading_deg` | turn 在 1500、3000 轮由 30° 扩至 60°、90°。生效需等下次采样 |
| `Episode/fall_rate` | 通用环境按重置批次汇总的跌倒率，分母差异见前文 |
| `Episode/receive_success` | 足球基础环境的通用成功字段。盘带没有成功终止，正常情况下恒为 0，不能用于评估盘带 |

### PPO、探索与归一化

以下为本地普通 PPO 配置，默认每轮 5 个 epoch、每个 4 个小批量。损失项报告小批量均值。优化目标为 `surrogate + value_function − 0.01 × entropy`。训练表现还需看行为曲线。

| 字段 | 计算方式和用途 |
| --- | --- |
| `Loss/value_function` | Critic 预测回报的平方误差。使用相对旧价值裁剪 ±0.2 的预测，与未裁剪预测分别计算平方误差，取较大者再平均。奖励尺度变化会改变损失量级 |
| `Loss/surrogate` | PPO 策略损失。令 r 为新旧动作概率密度比、A 为优势，取 `mean(max(−A×r, −A×clip(r,0.8,1.2)))`。可为负，接近 0 也可能只是更新幅度小 |
| `Loss/entropy` | 策略高斯分布各动作维微分熵之和再平均。越大通常探索越强。数值可为负，需对照动作标准差与步态 |
| `Loss/learning_rate` | KL 自适应学习率。目标 0.01，均值 >0.02 时除以 1.5，处于 (0,0.005) 时乘 1.5，范围 1e−5 至 1e−2。当前未单独记录 KL 曲线 |
| `Policy/mean_noise_std` | 全部 31 个动作维的策略采样标准差均值。单位为动作空间尺度，非关节实测误差或相机噪声 |
| `Policy/leg_noise_std` | 髋和膝动作的平均标准差，不含踝。可观察迈步探索是否过早减少 |
| `Policy/ankle_noise_std` | 踝关节动作标准差，结合滑步和落脚稳定性看 |
| `Policy/arm_noise_std` | 肩、肘、腕动作标准差。结合躯干晃动与角动量看 |
| `Policy/waist_noise_std` | 腰关节动作标准差。头颈仅计入全身均值，没有单独分组 |
| `Policy/normalization_samples` | Actor 归一化器的有效样本计数，含启动第一帧。跨阶段 `--init_from` 继承最多 100 万历史样本权重，同阶段恢复保留计数。新版不再于 1 亿样本冻结。此值不反映各维均值、方差是否合适 |

### 采集和学习开销

| 字段 | 含义 |
| --- | --- |
| `Perf/total_fps` | `24 × 每进程环境数 × 进程数 / (采集秒数 + 学习秒数)` 取整。表示整个训练的环境步吞吐，不是单环境控制频率或画面帧率 |
| `Perf/collection time` | 一轮采集用时，秒。包括策略推理、环境步进、奖励及采样记录。注意字段中间是空格 |
| `Perf/learning_time` | 一轮学习用时，秒。包括回报计算和 PPO 参数更新。保存模型和日志的额外耗时不在上述吞吐分母内 |

## 常见现象

| 看到的组合 | 先核对什么 |
| --- | --- |
| 平均回报涨，步频、正向速度仍低 | 看回合是否变长，`upright`、`pose` 是否主导，运动命令下静止比例是否下降 |
| 速度有了，步态仍不自然 | 把有效步频、同脚前移量、双支撑比例、滑移速度与播放放在一起。步频只计满足门限的落脚 |
| 原始接触率高，有效首触率低 | 检查接触后的 10 个控制步。重点看身体倾角、根高、跌倒、球腾空和提前重置 |
| 首触率高，二触率低 | 先看完整跟进窗口覆盖率与位移，再看分距离朝球速度。若人球已经前进，检查分离时长、起触间隔及前进投影门限 |
| 受控时间高，共同距离低 | 排查近球站立、零命令占比和追赶方向。矩形内静止能提高占时，却不会形成共同前进 |
| 成功恢复耗时下降，丢球率升高 | 可能只剩容易恢复的样本。未重新控球的片段不进入恢复耗时 |
| 新阶段开头曲线突变 | 核查来源 checkpoint、当前命令范围、归一化计数、动作标准差以及奖励权重。分阶段独立判读，不用跨阶段总分排序 |

## 代码索引

| 要核对的内容 | 对应五阶段版本文件 |
| --- | --- |
| 31 项权重、阶段覆盖、门限 | [t2_dribble_cfg.py](legged_lab/envs/booster/t2_dribble_cfg.py)、[soccer_base_cfg.py](legged_lab/envs/booster/soccer_base_cfg.py) |
| 落脚判定、旧版球速和正则化 | [soccer.py](legged_lab/mdp/soccer.py) |
| 新版奖励与行为曲线 | [t2_dribble.py](legged_lab/mdp/t2_dribble.py) 中的 `advance_dribble_exploration`、`motion_targets`、`DribbleMotion` |
| 接触、几何、回合终止与统计 | [soccer_base_env.py](legged_lab/envs/booster/soccer_base_env.py)、[t2_dribble_env.py](legged_lab/envs/booster/t2_dribble_env.py) |
| PPO 损失与日志汇总 | [ppo.py](rsl_rl/rsl_rl/algorithms/ppo.py)、[on_policy_runner.py](rsl_rl/rsl_rl/runners/on_policy_runner.py)、[soccer_on_policy_runner.py](rsl_rl/rsl_rl/runners/soccer_on_policy_runner.py) |
| 训练、播放及实验结果 | [训练说明](T2_DRIBBLE_TRAINING.md)、[实验台账](JOGA_PROGRESS.md) |

如果工作区仍在旧版代码，部分相对链接会缺失。可用 `git show 91cf57c:legged_lab/mdp/t2_dribble.py` 只读查看对应版本，其他文件同理。
