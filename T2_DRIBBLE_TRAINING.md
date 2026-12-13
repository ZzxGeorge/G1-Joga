# T2 盘带训练与验收

可选的 V1 走跑 AMP 与 V1.1 近球降权已接入。启用方式、数据要求、跨阶段继承和实验对照见 [T2_DRIBBLE_AMP.md](T2_DRIBBLE_AMP.md)。本文命令未指定 `--dribble_amp` 时沿用纯 PPO。

唯一任务为 `t2_soccer_dribble`。默认阶段已改为 **walk**，使用足球的 31 维动作、Actor 321 / Critic 342、3 帧历史、50 Hz、普通 PPO。无需加载旧 23 维步态模型。四次跨阶段切换均由人决定。这里的五阶段课程、奖励和验收参考值是 T2 工程设计，云端效果待验证。实验历史见 [JOGA_PROGRESS.md](JOGA_PROGRESS.md)。

## 云端起步

在个人仓库 main 对应的新代码目录运行。下列 Bash 命令由训练者执行。先检查环境，再单独启动第一阶段。

```bash
conda activate isaaclab
export OMNI_KIT_ALLOW_ROOT=1
python legged_lab/scripts/smoke_soccer.py --task t2_soccer_dribble --dribble_stage walk --num_envs 16 --steps 200 --headless
```

```bash
python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage walk \
  --num_envs 4096 --seed 42 --max_iterations 4000 --headless \
  --logger wandb --log_project_name t2_soccer --run_name walk_seed42
```

每阶段日志在 `logs/t2_soccer_dribble_<stage>/`。先从播放和指标确认能迈步，再迁移。模型编号以实际文件名为准，最后一次保存的编号可能比训练预算小 1。

```bash
python legged_lab/scripts/play.py --task t2_soccer_dribble --dribble_stage walk \
  --num_envs 1 --load_run "替换为实际步态运行目录名" --ball_velocity 0.6 0

python legged_lab/scripts/train.py --task t2_soccer_dribble --dribble_stage chase \
  --init_from "logs/t2_soccer_dribble_walk/替换为实际目录/model_实际编号.pt" \
  --num_envs 4096 --seed 42 --max_iterations 3000 --headless \
  --logger wandb --log_project_name t2_soccer --run_name chase_seed42
```

后续沿用第二条命令，依次替换阶段、来源文件、运行名、预算。无需自动串联或强制晋级。

| 目标阶段 | 初始化来源 | 参考预算（轮） | 升级前重点检查 |
| --- | --- | ---: | --- |
| walk | 从头 | 3000–6000 | 0.5–0.8 m/s 时能连续走约 5 m，有交替支撑且少滑步。速度误差 <0.2 m/s、跌倒率 <10% 可作初筛 |
| chase | walk | 2000–4000 | 主动靠近 1.5–2 m 外的球，能跟上 0.5 m/s 滚球，第一脚之后继续走 |
| carry | chase | 4000–8000 | 第二、三次有效触球率与共同移动距离提升，跌倒和丢球受控 |
| turn | carry | 4000–8000 | 放宽到 ±90° 后仍会重新接近、调整位置并带球转向 |
| full | turn | 10000 起 | 看不同命令速度与转向角下的误差、控球时间、丢球及跌倒率 |

各阶段总奖励不可横向比较。建议固定种子、命令和播放条件，比较多个检查点。播放默认关闭环境随机化与观测噪声，训练中的扰动鲁棒性需另看训练统计。

## 阶段参数

入口为 `legged_lab/envs/booster/t2_dribble_cfg.py` 的 `T2DribbleCurriculumCfg` 和 `apply_training_stage()`。命令按采样时的机器人 yaw 加偏角生成，保持世界系 XY 方向直到下次采样。新课程先按当前命令计分，再为下一帧重采样。

| 阶段 | 速度 m/s，方向半角 | 零命令，重采样 | 球心初始化 | 回合，丢球距离 |
| --- | --- | --- | --- | --- |
| walk | 0.3–0.8，10°，1500 轮起上限 1.2、30° | 5%，5–8 s | 球在后方 3 m，屏蔽 Actor 和 Critic 的球信息 | 12 s，关闭丢球终止 |
| chase | 0.4–0.8，10° | 0，8–12 s | 35% 静止远球 0.8–2 m，40% 滚球 0.7–1.5 m，25% 静止近球 0.4–0.7 m，横向 ±0.2 m | 12 s，4 m |
| carry | 0.4–0.9，10° | 0，8–12 s | 0.4–0.85 m，横向 ±0.1 m，30% 滚球 | 15 s，2.5 m |
| turn | 0.3–1.2，30°，1500/3000 轮起 60°/90° | 5%，5–8 s | 0.4–0.9 m，横向 ±0.15 m，20% 滚球 | 18 s，3 m |
| full | 0–2，180° | 10%，沿用 0/10000/14000/18000 轮周期课程 | 0.4–1 m，横向 0，静止 | 20 s，5.5 m |

- walk 指令代表机器人水平速度，其余阶段代表期望球速。滚动初速为初始朝向前方 0.2–0.7 m/s，基础环境同步设置自转。初始滚动不计作触球。
- walk、chase 为平地，环境 DR、本体观测噪声及推扰关闭。carry 开启观测噪声，turn 开启环境 DR，仍为平地且无推扰。full 恢复地形和推扰。执行器内部延迟保留。
- 当前 T2 的 dr 视觉分支中，角噪声和随机检测受 `observation_noise` 控制，视觉延迟受 `domain_randomization` 控制。关闭观测噪声后仍有几何视场和遮挡判定。PAM 需真实拟合模型。
- 任一阶段根部相对高度 <0.5 m 或 trunk / head_pitch_link 历史净接触力模长 >1 N 均判跌倒，每次 -5 分。仅丢球或到时不扣跌倒分，首次触球不结束回合。

## 奖励与防止原地得分

共同落脚事件在 `legged_lab/mdp/soccer.py`，任务奖励与回合累计在 `legged_lab/mdp/t2_dribble.py`，采样、终止和日志接入在 `t2_dribble_env.py`。连续项按秒积分，下面的事件分值已抵消 RewardManager 的 step_dt。

- walk 速度跟踪 4，沿命令前进 1.5，朝向 0.5，有命令但速度低于 0.08 m/s 时 -1。落脚要求曾有真实支撑、另一脚着地、腾空 0.09–0.65 s、摆高 ≥2.5 cm、摆脚向前 ≥6 cm 且根部向前 ≥3 cm。每步 0.10 分，交替另加 0.06 分。无固定步频。
- chase 跟随目标为球速加朝球方向的追赶量，超过 0.45 m 的距离误差乘 1.2，上限 1.2 m/s。为避免停在近球前，chase 对慢球补足最多 0.35 m/s 的接近速度。追球权重 3，合理控球区 1，首次接近 2 分/m，首次有效触球 1 分。
- carry、turn、full 取消旧的无距离限制球速匹配。受控球速与人球共同前进权重各 3，追球权重依次 1.5、0.8、0.4。球距超过 0.6 m 后按高斯函数衰减，误差尺度 0.4 m，高速命令适当放宽。球速匹配误差尺度 0.45 m/s。共同前进取两者沿命令的平滑速度较小值，按目标速度封顶，要求安全、球近地和非零命令。平滑时间常数 0.25 s。超过约 1 m 开始累计脱离控制的代价。
- 首次触球沿用足部接触力 >5 N 与 0.2 s 稳定确认，躯干倾角 ≤35°，根高 >0.6 m，未跌倒且球近地。首次接近只按脚链接原点到球心的历史最小距离进展计分。carry 首触 0.3 分，turn、full 无首触奖金。
- 再次触球要求脱离 ≥0.08 s、起点相隔 ≥0.25 s、人与球沿当前命令分别前进 ≥0.12/0.10 m、距离权重 ≥0.5，再通过稳定确认。carry、turn、full 依次每次 0.5、0.3、0.2 分，不限惯用脚。

## 诊断指标

按完成回合统计，条件指标缺少有效样本时省略。初次启动训练会随机化首批回合剩余时长，首批短回合不宜用作验收。

| W&B 分组 | 重点字段与解释 |
| --- | --- |
| Locomotion | `robot_speed`、`forward_speed`、`standstill_rate`、`step_frequency`、`stride_length`（同脚摆动前进量）、`double_support_rate`、`foot_slip`、`fall_rate`。walk 另有 `velocity_error` |
| Dribble | `first_touch_rate`、`raw_foot_touch_rate`、`second_touch_rate`、`third_touch_rate`、`valid_touch_count`、`time_between_touches`。后续触球采用上面的进展条件 |
| Dribble | `controlled_time_rate`、`controlled_distance`（控球区内人球共同沿命令的累计距离）、`ball_distance`、`velocity_error`、`lost_ball_rate`、`fall_rate`。基础控球区为前向 0.35–0.65 m、横向 ±0.25 m 且球近地 |
| Dribble | `time_to_first_touch_success_s` 取成功接触起点，`time_to_touch_capped_s` 将未成功回合按时长上限计入。另有 `fall_before_touch_rate`、`initial_ball_in_fov_rate` |
| Dribble | `post_touch_robot_speed`、`post_touch_displacement` 取首触起点后完整 1 s，配合 `post_touch_window_rate` 检查覆盖率。`chase_speed` 统计距离 >1 m 时的朝球速度，`recovery_time` 统计成功回到控球区的耗时 |
| Chase | `radial_speed_*` 分别统计 0–0.5、0.5–1、1–2、2–3、3–4、4–5.5 m 的朝球速度，正值表示机器人朝球移动。部分阶段在远距离前已终止 |
| Policy | `leg_noise_std`、`ankle_noise_std`、`arm_noise_std`、`waist_noise_std`、`normalization_samples`。先观察探索尺度，不自动重置动作标准差 |

## 继承、恢复和兼容

- `--init_from 路径` 用于新阶段，继承 Actor、Critic、动作标准差及两套观测均值和方差。旧样本有效计数上限为 100 万，优化器和阶段时间重置。T2 盘带训练不再于 1 亿样本冻结。三帧中的命令、yaw、球信息标准差下限分别为 0.35、0.5、0.5，Critic 额外球状态下限为 0.5。第一步也归一化。播放使用 checkpoint 已保存的统计量。
- 同阶段在训练命令上加 `--resume True --load_run "运行目录名"`，恢复优化器、统计计数、阶段时间。`--max_iterations` 表示额外预算。两种加载方式互斥，不自动选择上个阶段。
- 旧 `touch`、`straight` 仍可显式指定。旧三阶段的 full 模型播放可继续用 `--dribble_stage full`。要按原奖励续训，用 `--dribble_stage legacy_full --experiment_name t2_soccer_dribble_full --resume True --load_run "旧目录名"`。分阶段以前的日志将实验名换为 `t2_soccer_dribble`。新 full 不能直接续训旧 full，迁移到新目标用 `--init_from`。保留旧 7k 模型作为对照，可另从它初始化 chase，主线从 walk 开始。
- 有界面播放默认绿箭头表示命令、蓝箭头表示仿真实际世界系 XY 速度。walk 在机器人脚下显示根部速度，其余阶段在球底显示球速。默认 1 m/s 对应 0.5 m，上限 1.5 m，低于 0.03 m/s 隐藏。支持 `--ball_velocity VX VY`、`--ball_arrow_scale` 和 `--hide_ball_velocity_arrows`。

## 可选物理检查

```bash
python legged_lab/scripts/smoke_soccer.py --task t2_soccer_dribble --roll_test --headless
```

独立创建四个平地环境，在偏离机器人的位置给球 0.3、0.5、1.0、2.0 m/s 初速及对应自转，打印 1、2、3、5 s 后的水平速度与水平位移。没有策略优化和回合重置。先检查实际衰减，再决定是否需要调整球物理。
