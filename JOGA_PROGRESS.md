# Joga 复现实验记录

## 范围与当前状态

- 更新日期：2026-12-14（Asia/Shanghai）。当前主要关注个人仓库 `ZzxGeorge/G1-Joga` 的 `main`。
- **当前唯一训练主线：Booster T2 盘带任务 `t2_soccer_dribble`，使用现有 Isaac Lab / PhysX + 本地 RSL-RL 仓库。**
- **不再开展 G1 机器人相关训练；已有 G1 模型、代码及历史实验记录保留，不主动继续 G1 训练或适配工作。后续讨论、排查、修改及训练/播放命令默认针对 T2 dribble。**
- 论文平台：Unitree G1 + 自制两自由度颈部，mjlab / MuJoCo。
- 当前阶段：四种足球技能的 DR 基线配置及 PAM 数据处理、离线拟合与环境接口已实现。WB-UAN、DSC 未接入。
- **训练入口**。后续按 [T2 盘带训练清单与实验日志](T2_DRIBBLE_PIPELINE.md) 逐项推进。当前 P1 walk V2 已通过本地回归，等待云端 smoke 与训练。这里记录关键决策和阶段结果。
- **最终控制目标（设计）**。外部 command 始终表示足球的世界系 XY 目标速度。远球可见就主动追球。零指令下先将球收进身体前方的 zone，再使人和球停稳，球滚出后重新追控。非零指令下快速调整站位，尽量正对球并沿目标方向控速盘带。
- T2 dribble 当前默认从 `walk` 学步，之后手动切换 `chase → carry → turn → full`。旧三阶段作为对照保留。现有 walk 仍将 command 用作机器人速度。详见 [训练说明](T2_DRIBBLE_TRAINING.md) 和 [奖励与曲线速查](T2_DRIBBLE_REWARDS_AND_METRICS.md)。
- **状态：T2 框架已由用户在云端安装并成功运行训练。PAM 尚无真实 T2 配对数据、完整图像内参或实机拟合模型；尚不能声称已复现论文性能。具体实验结果以各日期记录为准。**
- 原有 `t1_walk` / `t2_walk` AMP 步态任务保留。用户已有的 T2 中文注释保留。
- 2026-12-13 用户反馈纯 PPO walk 会向前跳。足球任务已接入可选单走跑 AMP 和近球动态 mask，新版 walk 默认 masked，其余阶段默认 off。2026-12-14 用户反馈 masked walk 约 1 万轮后步态仍不自然。最新运行命令、曲线与台账见 [T2_DRIBBLE_AMP.md](T2_DRIBBLE_AMP.md)。

## 论文与阅读记录

- 本地来源：[joga.pdf](joga.pdf)，共 13 页。
- 标题：Joga: Learning Agile Humanoid Soccer Skills with Active Vision。
- SHA256：`89ef92fd4e3bb939b574813f4c7716e005ea67c0afb51c5438edc891d994659c`。
- 已阅读全部正文、附录；已渲染核对第 9、11、12、13 页，特别是公式 (9)-(10) 和表 IV-VIII。
- 官方项目页：https://joga.csail.mit.edu/

### 方法与完整训练流程

1. 先在随机化仿真中用 PPO 训练运动/运球策略，部署并采集真实检测、MoCap 和本体状态。
2. PAM 用配对检测与 MoCap 数据，学习边界框中心和 log-size 残差的异方差高斯分布，以及可见概率；不是直接回归一个确定的 3D 球位置。上下文包含相机系真值球位置、机体角速度、颈部/腰部速度、重力投影及机体系球位置。训练损失为可见帧上的 Gaussian NLL + visibility BCE。
3. 冻结 PAM，采样检测误差后经针孔模型反投影，训练四个独立足球策略；保留 FOV gate 和感知延迟。丢失时保持最后一次球位置，并更新 visibility flag。
4. WB-UAN 从真实关节和指令的短轨迹中学习全身关节目标残差，使用接触一致的重放初始化，通过 PPO 拟合轨迹。冻结 WB-UAN 后额外微调运球策略。本项目当前不实施这一阶段。
5. DSC 固定运球策略，采集运动中的机器人-球状态库；从该分布初始化并微调传球、射门策略，实现直接切换。当前还没有运球状态库，因此本轮不构建 DSC。
6. 部署时只有技能策略、本体感知和真实球检测，PAM / WB-UAN 只在训练仿真中运行。

当前已完成步骤 1 的足球基线代码和步骤 2–3 的 PAM 代码链路，等待真实采集后拟合并验收。默认 DR 使用用户提供的 T2 kick 外参、几何 FOV、角噪声、检测概率和延迟模型；显式加载拟合 checkpoint 后切换到 PAM。参考外参不能当作新相机的已验证标定。

## 代码架构与阅读入口

按用户要求采用统一足球基础环境，再分别实现四个任务；各任务配置采用现有 `walk_cfg` 的写法。

```text
legged_lab/envs/booster/
├── soccer_base_env.py       SoccerBaseEnv：公共仿真、观测、动作、接触、reset/step
├── soccer_base_cfg.py       共享的机器人、球、感知、随机化和 PPO 配置
├── t2_dribble_env.py        T2DribbleEnv：运球命令与重采样课程
├── t2_dribble_cfg.py        运球奖励、命令、课程、环境配置、训练配置
├── t2_pass_env.py           T2PassEnv：传球命令、奖励课程与踢球后判定
├── t2_pass_cfg.py           传球奖励、命令、课程、环境配置、训练配置
├── t2_shoot_env.py          T2ShootEnv：射门命令、奖励课程与踢球后判定
├── t2_shoot_cfg.py          射门奖励、命令、课程、环境配置、训练配置
├── t2_receive_env.py        T2ReceiveEnv：来球生成与接球成功判定
└── t2_receive_cfg.py        接球奖励、命令、课程、环境配置、训练配置
```

四个任务环境都直接继承 `SoccerBaseEnv`，通过覆盖任务方法实现差异，基础环境不按 `skill` 字符串分发任务。任务名和启动命令保持不变，注册采用与步态任务相同的逐个显式注册。

建议先阅读 `t2_dribble_cfg.py` 中的 `RewardCfg → CommandsCfg → CurriculumCfg → EnvCfg → AgentCfg`，再阅读 `t2_dribble_env.py` 的任务方法，最后进入 `soccer_base_env.py` 看公共流程。

| 文件 | 用途 |
| --- | --- |
| `legged_lab/utils/env_utils/soccer_scene.py` | 足球基础场景构建，包含机器人、球、地形和传感器 |
| `legged_lab/terrains/terrain_generator_cfg.py` | `SOCCER_TERRAINS_CFG`：50% 平面 / 50% 厘米级起伏 |
| `legged_lab/utils/curriculum.py` | 通用分段课程查询，不保存任务参数 |
| `legged_lab/mdp/soccer.py` | 独立的奖励函数、球位置/可见性同步延迟与保持、触球和落地事件 |
| `legged_lab/mdp/soccer_perception.py` | T2 kick 的 +Z 前向 FOV、距离/遮挡检测概率、角度噪声和延迟采样 |
| `legged_lab/assets/booster_t2/soccer_actuator.py` | 附录 (9)-(10) 的有方向力矩-速度包络；使用 T2 电机参数 |
| `rsl_rl/rsl_rl/runners/soccer_on_policy_runner.py` | 普通 PPO 的薄扩展，保存和恢复课程时钟与技能标识 |
| `legged_lab/scripts/smoke_soccer.py` | 小规模真实仿真检查，不更新策略 |
| `tests/test_joga_soccer.py` | 直接检查各任务配置中的参数，并验证张量逻辑、继承与注册结构 |
| `tests/test_t2_soccer_camera.py` | 与根目录 T2 kick 配置比对，并测试 FOV、检测、噪声和延迟 |
| `legged_lab/perception/` | PAM 网络、损失、冻结采样、MoCap 处理、配对数据与离线训练 |
| `tests/test_soccer_pam.py` | PAM 数学、数据、合成拟合与基础环境观测入口测试 |
| `PAM_GUIDE.md` | PAM 阅读顺序、T2 坐标与参数、采集格式、拟合及接入命令 |

任务名：`t2_soccer_dribble`、`t2_soccer_pass`、`t2_soccer_shoot`、`t2_soccer_receive`。

奖励使用 `RewTerm(func=mdp.ball_in_zone, weight=1.5)` 这样的显式配置，由基础环境的 `RewardManager` 计算。日志采用 Isaac Lab 按最大回合时长归一化的约定。环境仍继承自定义 `VecEnv`，没有改成 `ManagerBasedRLEnv`。

### 表 IV / 附录 B 对齐

| 项目 | 当前设置 |
| --- | --- |
| 算法 | 普通 PPO；没有 AMP 判别器、动作专家数据、镜像损失或在线里程计训练 |
| 并行环境 | 16,384，可用 `--num_envs` 临时缩小 |
| Actor / Critic | MLP `[512, 256, 128]`，ELU |
| 观测归一化 | 开启，Actor 与 Critic 独立统计 |
| 初始动作标准差 | 1.0 |
| Rollout | 每环境 24 步，每轮 5 epochs × 4 mini-batches |
| 学习率 | 1e-3，KL adaptive |
| 熵系数 | 0.01 |
| gamma / GAE lambda | 0.99 / 0.95 |
| PPO clip / value coefficient | 0.2 / 1.0，clipped value loss |
| 梯度裁剪 | 1.0 |
| 仿真 / 控制频率 | 200 Hz / 50 Hz，dt=0.005，decimation=4 |
| 动作 | URDF 顺序的全部 31 个转动关节，包括头和手腕；数量从关节列表推导 |
| Actor 历史 | 3 帧；读取 `get_observations()` 不推进历史 |
| 参考动作初始化 | 无；不继承原步态环境的 AMP 初始化 |

动作是 `q_default + 0.25 * action`，随后限制关节目标和预测 PD 力矩包络；0.25 是 T2 适配参数，不是论文提供的动作比例。不能直接加载原 23 维步态 checkpoint。

Actor 单帧顺序：`torso_ang_vel(3), gravity(3), q-q0(31), dq-dq0(31), previous_action(31), world_ball_velocity_command(3), world_heading(1), camera_ball_xyz_visibility(4)`，共 107 维，三帧为 **321 维**。T2 根链接为 trunk，因此这里机体角速度与 torso 角速度一致。

2026-12-01 起，相机球坐标采用 T2 kick 的 **+Z 前方、X 用于水平角、Y 用于垂直角** 约定，不再采用此前的 +X 前向占位模型。维度不变，但相机位姿和球坐标语义发生变化，旧相机模型训练的策略需重新训练或明确适配。

Critic：同样的三帧干净历史 321 维，加当前特权信息：机体系线速度 3、脚高 2、脚地接触 2、腾空时间 2、脚地接触力 6、机体系真值球位置 3、球速度 3，共 **342 维**。Critic 球历史使用无噪声当前真值/FOV 标记；真值球位置、速度另行作为特权状态提供。

### 奖励与技能事件

- 表 V 的非空奖励项均在各任务的 `T2*RewardCfg` 中直接配置，每个奖励函数在 `mdp/soccer.py` 中独立实现，由 `RewardManager` 按控制步长 0.02 s 累积一次。
- 传球与射门共享奖励权重；只有球竖直速度惩罚系数不同：传球 0.2，射门 0。
- 触球使用球对指定机器人链接的过滤接触力，不用几何距离冒充真实触球。
- 自碰撞使用各碰撞链接对机器人链接的过滤接触；脚地接触与脚球接触分开。
- 维护首次触球、触球次数衰减、踢球后的奖励窗口、侧脚触球锁存、接球稳定计时、腾空峰值和首次落地事件。
- 接球命令恒为零；传球/射门踢出后继续保留站立奖励，不因球离开 5.5 m 就立即重置。
- 足球任务没有旧步态中的航向误差终止或“双脚持续着地 0.5 s”终止。

### 表 VII 课程

课程时钟 = 每个环境的累计控制步数 / 24 的整数部分，不依赖回合长度、并行环境数或物理子步数。checkpoint 保存精确控制步计数；恢复时重置球状态与命令以匹配恢复阶段。

| 技能 | 迭代节点与设置 |
| --- | --- |
| 运球命令重采样 | 0: 7 s；10k: [5,7] s；14k: [3,7] s；18k: [2,8] s |
| 传球/射门球区奖励权重 | 0: 1.5；400: 1.0；1200: 0.5 |
| 传球速度 m/s | 0: [1.5,2.5]；2k: [2,3]；4k: [2.5,4]；6k: [3,5] |
| 射门后续速度 m/s | 与传球前四阶段相同；8k: [3,6]；10k: [4,8]；12k: [5,10]；14k: [6,12] |
| 接球来球距离/角度/横向偏移/速度 | 按表 VII 的 0 / 8k / 14k / 20k 四阶段，最终 [1.8,5] m / ±45° / ±0.6 m / [2.6,5.5] m/s |
| 接球稳定时长 | 0 / 8k / 14k / 20k: 0.5 / 1 / 1.5 / 2 s |
| 侧脚阈值 | 0 / 5k / 10k / 15k: 0 / 0.35 / 0.55 / 0.7 |

## 必须保留的适配差异与未知参数

以下选择不属于论文报告值，不能把它们称为严格复现。共享值位于 `soccer_base_cfg.py` 中 Robot / Ball / Perception / Noise / DomainRand 配置类；任务专用值位于各自的 `t2_*_cfg.py` 中。

1. **机器人与颈部不同**：使用现有 T2 31DoF URDF、默认姿态、T2 PD 增益/armature/电机极限与执行器延迟；没有复制 G1 或自制 Dynamixel 颈部的动力学常数。仅移植了论文力矩-速度裁剪公式。
2. **T2 相机来源**：采用用户提供的根目录 `t2_kick_cfg.py:532--543` 配置；挂载 `head_pitch_link`，偏移 (0.08622,0,0.08288) m，安装四元数 [qw,qx,qy,qz]=(0.46229037,0,0.88672860,0)，FOV 105°×94°。世界位姿组合和 +Z 前向判断对照 `t2_kick_env.py:377--389`。这是已有 T2 kick 配置，不是本次重新测得的硬件标定；未启用真实 RGB/depth 相机或 YOLO。
3. **T2 感知模型**：按参考代码移植朝向系平面角噪声 ±0.05 rad，并将带噪位置转回三维相机系供 Joga 策略使用；不再叠加旧 0.12 m 位置噪声。无遮挡、FOV 内检测概率为 0.9，在机器人到球水平距离 7--8 m 之间降到 0.675，8 m 后保持该值，没有 8 m 硬截止。球在机器人朝向系 x<0 时使用身体遮挡近似，FOV 内概率变为 0.1，FOV 外为 0。不是物理遮挡射线检测。每回合采样约 60±20 ms 的延迟，按控制步长取整、截断 0--19 步；历史缓冲为 20 个控制步。`ideal` 或关闭观测噪声时使用干净 FOV/无遮挡标志，不做概率漏检和角噪声；关闭域随机化或使用 `ideal` 时延迟为零。
4. **本体噪声**：角速度 0.2、重力 0.05、关节位置 0.01、关节速度 0.5 的均匀噪声幅度借用 T2 配置；论文没有给出这些幅度。encoder bias 另按表 VI 的 ±0.015 rad 在启动时采样。
5. **奖励中的缺失定义**：pose 的 sigma_j(v) 论文未给明细，目前使用站立 0.3 / 运动 0.6 rad 的统一分段值；踢球奖励窗口 0.2 s；触球阈值 5 N；接球稳定条件采用球速 <0.5 m/s；地面判定容差 4 cm。第一触球与侧脚方向基于最近脚判定。
6. **训练预算/初始化/终止**：seed=42、max_iterations=30k、episode=20 s、动作比例=0.25、clip=10、desired_kl=0.01、躯干高度终止=0.5 m、丢球距离=5.5 m，均为适配选择。运球命令速度 [0,2] m/s、10% 静止、方向全圆；传/射命令相对初始朝向 ±90°，球前距 [0.35,0.65] m、侧偏 ±0.15 m；这些范围并未在附录完整给出。
7. **地形**：表 VI 的 50% 平面 / 50% [0,1] cm 噪声已配置；脚高/球地面判断目前按 terrain tile origin 估计，未接入逐脚地面射线，起伏区域有厘米级误差。
8. **接触模型不等价**：表 VIII 的 MuJoCo friction 三元组、solref、solimp 保存于下方参考表，没有伪装成 PhysX 参数。当前 PhysX 使用 min friction / max restitution，球回弹系数临时 0.65、angular damping 0.02；球地滑动摩擦 [0.5,0.9]、脚部材质摩擦 [0.3,1.2] 按回合随机化（64 桶离散化以限制材质数量）。未实现 MuJoCo 的每对接触阻尼/刚度随机化。脚球单独 0.3、球滚动/扭转摩擦，以及脚球凸包/七胶囊分离碰撞模型尚未移植。
9. **球物理**：半径 0.11 m、质量 0.43 kg、空心球惯量 (2/3)mr²=0.0034686667 kg·m² 已设置，但尚未通过 2 m 落球、坡面滚动、斜碰回弹三项 FIFA 校验。
10. **接触传感器成本**：每个碰撞链接单独建立 self-contact sensor，避免 PhysX 不支持的多源过滤；16,384 环境的显存与吞吐尚需实测，不应直接假设能达到原步态训练速度。

API 对照来源：[Isaac Lab 2.3.1 ContactSensor](https://isaac-sim.github.io/IsaacLab/v2.3.1/source/api/lab/isaaclab.sensors.html)、[ArticulationData](https://isaac-sim.github.io/IsaacLab/v2.3.1/source/api/lab/isaaclab.assets.html)、[随机化官方实现](https://github.com/isaac-sim/IsaacLab/blob/v2.3.1/source/isaaclab/isaaclab/envs/mdp/events.py)。

## 使用与验证

先在安装了本仓库依赖、Isaac Sim 5.1 / Isaac Lab 2.3.1 的 Python 环境中运行。当前编辑主机的默认 Python 未安装 Isaac Lab，以下仿真命令尚未实际执行。

```powershell
# 不启动仿真的 CPU 单元测试（需要 PyTorch）
python -m unittest discover -s tests -p "test_*soccer*.py" -v

# 先验证传感器、维度、数值有限性和重置
python legged_lab/scripts/smoke_soccer.py --task t2_soccer_dribble --headless --num_envs 16 --steps 100
python legged_lab/scripts/smoke_soccer.py --task t2_soccer_receive --headless --num_envs 16 --iteration 20000

# 短训练，检查 rollout / PPO / 日志 / checkpoint 链路
python legged_lab/scripts/train.py --task t2_soccer_dribble --headless --num_envs 64 --max_iterations 2

# 正式训练：省略 --num_envs 时采用论文的 16,384
python legged_lab/scripts/train.py --task t2_soccer_dribble --headless
python legged_lab/scripts/train.py --task t2_soccer_pass --headless
python legged_lab/scripts/train.py --task t2_soccer_shoot --headless
python legged_lab/scripts/train.py --task t2_soccer_receive --headless

# 播放并导出策略；足球播放不使用旧步态键盘控制器
python legged_lab/scripts/play.py --task t2_soccer_dribble --num_envs 1 --ball_velocity 1.0 0.0
```

默认日志：`logs/t2_soccer_<skill>/<timestamp>/`；保存 `params/env.yaml`、`params/agent.yaml`、PPO checkpoint、归一化参数、课程时钟。

### 本次验证结果

- Python 语法编译：通过。
- 新增/修改的训练 Python 文件已按仓库版本运行 Black / isort；Flake8 检查通过。
- `git diff --check`：通过。
- CPU 检查：原足球/相机 41 项、PAM 17 项、W&B 4 项、训练/smoke 退出逻辑 4 项、接触过滤/计时 6 项、真实 USD 路径发现 2 项，共 **74 项全部通过**。USD 路径测试使用临时 USD 25.5.1 绑定，不代表已完成 GPU PhysX rollout 验收。
- PAM 命令行合成数据验收通过：4 个独立片段共 384 帧、seed=42、8 个离线训练 epoch，另有 96 帧独立合成评估片段；完成配对、拟合、保存/加载、验证集复核与独立片段评估。产物仅放在忽略目录 `tmp/pam_cli_smoke/`，来源标为 `synthetic_test`，不是实机模型。
- 临时 PDF / PyTorch 工具安装于被忽略的 `tmp/`，未修改项目依赖或全局 Python 环境。
- Isaac Lab 场景创建、PhysX 过滤接触、GPU rollout、PPO 更新、checkpoint 恢复运行验收：**未执行**，需在仿真环境中完成。
- 正式实验：**0 次**；无训练收敛、技能成功率、实机结果可报告。
- 未运行完整 pre-commit 集合；其 `insert-license` hook 指向的根目录 `.github/LICENSE_HEADER.txt` 在当前仓库中不存在。未修改这项既有配置。

### 表 VIII 原始参数参考（MuJoCo，非 PhysX 配置）

| 接触 | 参数 | 标称值 | 随机化范围 |
| --- | --- | --- | --- |
| 球-地 | sliding / torsional / rolling friction | 0.75 / 0.05 / 0.02 | [0.5,0.9] / [0.01,0.6] / [0.014,0.028] |
| 球-地 | solref（time constant, damping） | (0.055,0.18) | [0.05,0.06] × [0.14,0.20] |
| 球-地 | solimp（dmin,dmax） | (0.85,0.95) | [0.8,0.9] × [0.9,0.98] |
| 脚-球 | sliding friction | 0.3 | 固定 |
| 脚-球 | damping ratio | 0.14 | [0.135,0.145] |
| 脚-地 | friction | 0.6 | [0.3,1.2] |
| 脚-地 | damping ratio | 1.0 | [0.9,1.1] |
| 脚-地 | time constant | 0.02 s | [0.02,0.03] s |

## 后续顺序

1. 在实际 Isaac Lab 机器执行 smoke 和 2-iteration 短训练，校正可能的平台 API/传感器问题。
2. 校准 T2 相机与球/脚/地面物理，确认新 31DoF 策略的默认姿态与 PD 参数适用。
3. 先建立四技能 DR 基线，固定 seeds 和评测条件，记录速度误差、方向误差、跌倒率、接球首次触球成功率。
4. 采集 PAM 所需的同步真实检测/MoCap/本体状态数据，使用已实现的离线链路拟合/验证 PAM，然后加载到四技能训练。
5. 有稳定运球策略后再考虑 DSC。WB-UAN 保持排除，直到用户明确启动该阶段。

## 实验台账

| 日期 | ID | 任务/配置 | seed | 环境数 | 训练迭代 | checkpoint | 评测 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-29 | setup-001 | 表 IV-VIII 提取、T2 足球 DR 配置及环境实现 | - | - | 0 | 无 | CPU tests 24/24 | 仿真验收待进行 |
| 2026-11-29 | refactor-001 | 统一足球基础环境 + 四个任务类；各任务采用 walk_cfg 风格配置及 RewTerm | - | - | 0 | 无 | CPU tests 27/27 | 仿真验收待进行 |
| 2026-12-01 | camera-001 | 按用户提供 T2 kick 文件修正外参、FOV、噪声、检测与视觉延迟 | - | - | 0 | 无 | CPU tests 41/41 | 仿真验收待进行 |
| 2026-12-01 | pam-001 | PAM 配对/拟合/评估与四技能共享观测入口；合成数据仅验证管线 | 42 | CPU | 足球 PPO 0 | 无实机拟合模型 | CPU tests 58/58 | 真实采集与仿真验收待进行 |

每次后续实验在此追加一行，至少记录代码版本/差异、命令、seed、环境数、课程阶段、日志路径、checkpoint、评测定义与结果，失败实验同样保留。

### refactor-001 变更说明

- 根据用户的阅读习惯，拆分统一足球基础环境和四个独立任务环境，并将每个任务的奖励、命令、课程、环境配置、训练配置放回同一个任务配置文件。
- 移除上一版 `joga_spec.py`、`t2_soccer_cfg.py`、`t2_soccer_env.py` 和配置工厂；不保留两套并行入口。
- 奖励公式改为独立函数，与各任务 `RewTerm` 一一对应；课程时钟保存/恢复继续使用现有 soccer runner。
- 训练参数、奖励权重、课程节点和任务启动命令沿用上一版。奖励日志改用 Isaac Lab RewardManager 的标准归一化约定。
- 未加入 PAM、WB-UAN，也未启动仿真或训练。

### 2026-11-30：检查根目录 booster_T2 的相机参数

- 检查了 `booster_T2/` 下的 URDF、两份 MuJoCo XML、机器人/执行器 Python 配置及文件清单。
- 未找到相机型号、图像分辨率、内参矩阵、畸变、FOV 或相机光学坐标系外参；三个模型均没有 `camera` 元素。
- XML 的 `sensor` 部分只有位置、姿态、线速度、角速度等 IMU 相关配置，没有相机配置。
- URDF 包含 `trunk → head_yaw_link → head_pitch_link` 的关节位姿，这只能描述头部运动学，不能给出 `head_pitch_link → camera optical frame` 的安装变换。
- 因此本次未据此替换足球任务的相机占位值；仍需实际 T2 相机的标定文件或驱动输出（如 ROS `camera_info`），以及相机相对机器人链接的安装变换。

### 2026-12-01：camera-001，接入用户提供的 T2 kick 感知配置

- 来源文件是根目录 `t2_kick_cfg.py`、`t2_kick_env.py`，保留为只读参考；没有搬入 kick 的奖励、AMP、动作或任务配置。
- `SoccerPerceptionCfg` 显式保存相对头部的位置与 wxyz 四元数，取代临时位置、单一下俯角、100°×90° FOV 和 8 m 硬量程。
- `_camera_ball()` 用 `q_world_camera = q_world_head * q_head_camera` 组合姿态；光学前向改为 +Z，FOV 半角为 52.5° / 47°。
- `_observe_ball()` 接入 50 Hz 视觉更新、距离/身体遮挡概率、角噪声和同步位置/可见性延迟。`extras["perception"]` 提供实际 `ball_delay_steps`、`ball_delay_ms`、FOV、遮挡、检测概率和更新标志。
- 参考 kick 的噪声输出是机器人朝向系二维位置；本实现沿用该噪声公式，再保持原高度并转换回相机系，保留 Joga 的 `(x,y,z,visible)` 四维输入，Actor/Critic 仍为 321/342 维。
- 丢失时保留 Joga 要求的最后有效位置，不采用参考 kick 的位置清零输出；reset 会清除历史，避免上一回合泄漏。
- 移除旧的固定 {0,1,2} 步启动延迟，改为每次 reset 采样 `round(N(60 ms,20 ms)/step_dt)`，截断为 0--19 步。默认 20 ms 控制周期下约为 3±1 步，最大 380 ms。
- PAM、WB-UAN 仍未接入。尚未执行 Isaac Lab 仿真、真实相机采集或正式训练；当前结论仅限代码与 CPU 验证。

### 2026-12-01：pam-001，按论文 II-A 与附录 D.4 接入 PAM

- 用户确认尚未采集配对数据。本次实现代码与数据接口，未伪造 T2 内参或提供冒充实机拟合的 checkpoint。
- 新增 `legged_lab/perception/`，按公式 (1)–(6) 实现理想框、四维残差高斯、可见性 Bernoulli、可见帧 NLL + 全帧 BCE、采样与宽度反投影。
- 上下文按 T2 的 2 颈 + 3 腰自由度固定为 17 维；相机坐标由论文 +X 前方适配为当前 T2 +Z 前方。检测图像内参和像素轴符号必须实际填写，模板缺值会报错。
- 配对器保留漏检帧，分别将检测与 MoCap/本体状态按同一时钟做最近邻匹配，误差不超过 8 ms；剔除几何 FOV 外样本。支持 80 ms marker 姿态平滑和真实 marker-to-optical/root 变换，也接受明确声明完成平滑的预处理真值。
- 训练/验证按独立采集片段划分，仅在训练片段拟合归一化；保存验证 NLL 最优模型、数据/标定 hash、数据来源及片段名单。独立评估默认拒绝与拟合/验证同名的序列。
- `SoccerBaseEnv._observe_ball()` 调用冻结 PAM，复用已有更新/延迟/漏检保持。PAM 不叠加 DR 角噪声、概率衰减或身体遮挡门控；不改变真值物理状态与奖励。Actor/Critic 仍为 321/342。
- `train.py`、`play.py`、`smoke_soccer.py` 增加 `--perception_mode` 和 `--pam_checkpoint`。默认仍为 DR；PAM 缺 checkpoint 或参数不一致会报错。play 关闭本体噪声/物理 DR 时仍保留 PAM 与默认视觉延迟。
- PAM 不进入 PPO optimizer 或 actor 导出；PPO checkpoint 的 infos 保存当前 PAM 文件与标定 hash。部署用真实检测，不运行 PAM。
- 网络宽度、dropout、学习率等是明确标注的工程初值；不能当作论文已公开超参数。完整配置、数据字段与命令见 [PAM_GUIDE.md](PAM_GUIDE.md)。
- 验证范围：CPU 单元测试、合成数据拟合/保存/加载/采样；**不是实机分布拟合或足球策略性能验证**。Isaac Lab rollout、PPO 和真实采集均待执行。
- 最终 CPU 回归 58/58，Black、isort（与 Black 同用 120 列）和 Flake8 检查通过。合成 CLI 复核日志为 `tmp/pam_cli_smoke/cli.log`，可用 `python tmp/check_pam_cli.py` 在当前临时测试依赖环境中重跑；没有更改全局依赖。

### 2026-12-06：准备云端安装与首轮 DR 验收（尚未执行）

- 用户提供环境：已有 `isaaclab` Conda 环境，Isaac Lab 2.3.2；单卡 NVIDIA L40，显存 46068 MiB，驱动 580.126.09。`nvidia-smi` 报告 CUDA 13.0，不据此替换现有 PyTorch/CUDA 运行库。
- 仓库原基准为 Isaac Lab 2.3.1 / Isaac Sim 5.1.0；2.3.2 的兼容性尚未在本项目实际验收。云端需先打印 Isaac Lab、Isaac Sim、PyTorch 版本和 CUDA 可用性。
- 安装计划：保留已有仿真/张量运行库版本，安装本仓库依赖，并以 editable 方式安装根包及仓库内修改过的 `rsl_rl/`；不能直接使用云环境中其他版本的 RSL-RL。
- 验收顺序：16 环境、100 步 `smoke_soccer.py` → 64 环境、2 次 PPO 更新 → 初始 4096 环境运球 DR 长训练。4096 是待云端确认的起步并行数，不是已测得吞吐/显存上限，也不同于论文的 16384。
- 当前没有硬件拟合 PAM；首轮显式 `--perception_mode dr`，不加载合成测试 checkpoint。训练用 TensorBoard 本地日志，不需要在线日志账号或 AMP 数据。
- 本条记录仅是用户计划和命令安排：**未连接云服务器、未安装云依赖、未运行 GPU rollout 或训练，没有新增实验结果。**

### 2026-12-06：补齐 W&B 足球训练日志接口

- 沿用现有 RSL-RL `WandbSummaryWriter` 与 `--logger wandb` 开关；根包增加 `wandb`、`tensorboard` 安装依赖。四技能共享默认项目 `t2_soccer`，可通过 `--log_project_name` 覆盖，默认 logger 仍为 TensorBoard。
- W&B 优先使用标准 `WANDB_ENTITY`，兼容旧 `WANDB_USERNAME`；run 名称使用本地日志目录的时间戳与 `--run_name`，W&B 文件放在该训练目录下。支持 SDK 的在线/离线环境变量，不将登录凭据写进配置文件。
- 继续记录奖励分项、平均回报/回合长度、PPO 损失、学习率、动作标准差、FPS、本体/环境/算法配置与策略 checkpoint，并保留本地 TensorBoard events。
- Writer 改为持有自己的 run；关闭操作幂等。训练正常退出、异常或 Ctrl+C 时显式刷新本地日志并结束 W&B run，区分 0/1/130 退出码，再清理仿真。
- CPU 新增 4 项日志检查，覆盖 CLI 项目覆盖、entity 优先级、退出状态、真实 W&B SDK 离线写入/配置/关闭和 TensorBoard 标量回读。测试 SDK：W&B 0.31.3、TensorBoard 2.22.0，仅安装于忽略目录 `tmp/wandb_runtime/`。
- Windows 离线测试需在删除临时目录前调用 SDK teardown，释放后台服务的日志文件句柄；已处理。没有登录 W&B 账号或上传测试日志，云端联网训练仍待用户执行。
- 验证结果：足球/PAM/W&B 回归 62/62；本次修改文件的 Black、isort、Flake8 和 diff 空白检查通过。未执行 Isaac Lab 训练或云端上传验收。

### 2026-12-06：云端安装反馈，修正 wrapt 依赖冲突

- 用户反馈根包与本地 RSL-RL 已成功安装，但 pip 将 `wrapt` 安装为 2.5.2，与 `isaacsim-kernel==5.1.0.0` 的 `wrapt==1.16.0` 以及 `aiobotocore==2.24.0` 的 `wrapt>=1.10.10,<2.0.0` 冲突。
- 根目录 `setup.py` 增加 `wrapt==1.16.0`，显式保留当前目标 Isaac Sim 5.1 的依赖要求。此版本也满足上述 aiobotocore 范围。
- 给出的云端修复命令是 `python -m pip install "wrapt==1.16.0"`，然后 `python -m pip check` 检查当前环境是否还有其他冲突；不重装 Isaac Lab、PyTorch 或 CUDA。
- 此处只修正依赖声明并检查约束；云端降级结果和首次训练结果尚未收到。pip 的 root 用户提示与本次版本冲突是两件事。

### 2026-12-06：进一步定位 SwanLab / Isaac Sim 的互斥依赖

- 用户确认云端 `wrapt` 已降为 1.16.0，但现有 `swanlab==0.7.3` 明确要求 `wrapt>=1.17.0`；两者无可同时满足的版本。上一条只处理了 Isaac Sim 和 aiobotocore，遗漏了 SwanLab 约束。
- 用户选择 W&B 日志，因此从根包必装依赖中删除 SwanLab，保留 `wrapt==1.16.0`、W&B 与 TensorBoard。已有 SwanLab 后端是按 logger 选择延迟导入的，不会影响 W&B 训练。
- README 中旧的默认安装/步态示例改用 TensorBoard，并说明不默认安装 SwanLab 的原因。
- 云端需同步新的 `setup.py`（或删除旧文件中 SwanLab 的依赖项），卸载 `swanlab` 并重新 editable 安装根包以更新依赖元信息，然后运行 `pip check`。仅卸载 SwanLab 而不更新旧 LeggedLab 元信息，会残留“LeggedLab 需要 SwanLab”的提示。
- 本地检查限定于依赖声明、日志后端延迟导入和安装文档一致性；云端修复后的依赖检查及训练结果待用户反馈。

### 2026-12-07：首次云端训练启动日志反馈，初始化阶段待定位

- 用户已确认框架安装成功，并提供 `t2_soccer_dribble` / DR / 4096 环境 / seed 42 / W&B / headless 启动日志。
- 日志显示 EULA 已接受、L40 被识别、Isaac Sim/Isaac Lab 已加载；最后输出是 SimulationContext 设置 PhysX 参数时的外力更新配置警告，并伴随 GPU 忽略 CCD 的提示。没有异常堆栈，也未输出训练日志目录或 PPO iteration。
- 按当前入口的执行顺序，环境构造尚未完成，W&B 初始化在其后。现有日志不能确定具体阻塞调用，也不能证明发生死锁或显存不足；用户尚未提供停留时长、实时资源状态或调用栈。
- 建议在持续无进展时，以 64 环境、2 轮 PPO、本地日志重现，并启用 90 秒 faulthandler 定时调用栈，进一步区分模型导入、场景构建及首次物理初始化等阶段。尚未获得该重现结果。
- 本次没有修改奖励、仿真参数或训练实现。

### 2026-12-07：用户确认自行退出且状态码为 0，修正异常被快速关闭掩盖的问题

- 用户明确进程自行退出，并反馈 shell 退出码为 0；前一条按“持续等待”安排排查不再适用。0 只能表示进程返回状态，不能证明 PPO 已完成或初始化没有异常。
- 检查发现此前 W&B 收尾修改将训练入口包成 `try: train(); finally: simulation_app.close()`。Isaac Sim 5.1 默认 fast shutdown，`close()` 会进入原生进程关闭路径，可能在 Python 输出待传播异常之前终止并覆盖退出状态。
- 将入口恢复为成功路径执行 `train(); simulation_app.close()`。训练失败时让原异常正常传播；`train()` 内的 W&B/TensorBoard 收尾保持不变。
- 新增不依赖 Isaac Sim 的子进程回归测试，模拟 close 内直接结束进程，覆盖初始化异常保留、显式非零退出码保留、成功后关闭模拟器。
- 此修正解决的是异常可见性问题，**尚不能据此确定原始初始化失败的具体原因**。需用户同步 `train.py` 后重跑，提供首次出现的完整 traceback。
- 本次 3 项退出逻辑测试通过，相关文件的 Black、Flake8 及 diff 空白检查通过；未在云端执行重现。

### 2026-12-07：首次显式 traceback，修复足球刚体的非法 CCD 配置参数

- 用户重跑后首次显示原始错误：构造 `SoccerSceneCfg` 中足球的 `RigidBodyPropertiesCfg` 时，`enable_ccd` 是不支持的关键字。这是场景配置 API 使用错误，发生在 PPO / W&B 初始化之前。
- 对照 Isaac Lab v2.3.2 官方 `schemas_cfg.py`，从足球刚体属性配置中移除该字段；当前代码库未发现其他同类刚体配置错误用法。
- `PhysxCfg.enable_ccd` 是另一层合法配置，但用户的 Isaac Sim 5.1 GPU 日志已明确忽略 CCD 请求，因此将公共足球环境的场景级开关显式设为 False。此项不会移除碰撞体、接触传感器或普通离散碰撞检测。
- 此修正解除当前配置构造错误，不能据此声称云端完整场景、rollout 或 PPO 已通过；需继续云端启动验收。

### 2026-12-07：修复自碰撞与地面接触过滤路径

- 用户的新日志已进入 Actor/Critic 构造（321/342 维，31 动作），但 PhysX 报 `Robot/*` 过滤目标数量错误：4096 环境对应 139264 个匹配对象，即每环境 34 个。这不是显存容量错误；每条克隆过滤表达式应定位每环境单个目标，不能用一条通配符代替目标列表。
- 地面过滤 `/World/ground/terrain` 指向导入器生成的父 Xform；官方生成器在其下创建 `mesh` 碰撞体，因此原路径不能提供预期的 GPU 脚地过滤力。
- 新增 `configure_soccer_contact_filters()`：场景生成后、`sim.reset()` 初始化传感器前，从 env_0 的实际 USD 查询启用的碰撞体及其所属刚体，排除没有碰撞几何的空链接。自碰撞逐刚体生成表达式并排除传感器自身；地面使用实际启用的碰撞体路径。避免 URDF 固定关节合并后硬编码失效。
- 脚腾空时间改为根据地面过滤法向力按 5 ms 物理步累计，并在 reset 清零。原 ContactSensor 的 `current_air_time` 基于净接触力，不能依靠 filter 将脚球/自碰撞与脚地触碰区分开。
- smoke 新增接触矩阵形状/有限性检查，并要求 100 步以上的测试至少观察到脚地接触，避免空矩阵/全零地面信号静默进入训练。
- 新增 6 项过滤数量、源环境隔离、力向量聚合与腾空计时测试，以及 2 项真实 USD 场景路径发现测试。最新 USD 26.8 在此 Windows 主机无法加载；改用临时 USD 25.5.1，并从 ASCII 临时路径加载后成功运行真实 USD 测试。测试资源仅位于忽略目录和系统临时目录，没有替换项目运行环境。
- smoke 的应用关闭也改为成功路径调用，保留失败时的 traceback；新增对应退出码回归测试。最终回归 74/74，格式和静态检查通过；仍需云端 GPU smoke。
- 日志中的三个 ActorCritic 多余参数提示来自 Isaac Lab 2.3.2 配置与仓库 RSL-RL 2.3.1 的接口差异；本地 runner 使用 `empirical_normalization=True` 处理归一化。此次优先修正影响接触奖励与 critic 的 PhysX 过滤错误，没有升级或替换 RSL-RL。
- 本轮不加入外脚背奖励。云端需同步修复后重新运行小规模 smoke，GPU 接触数据有效性和完整 PPO rollout 尚待验收。

### 2026-12-07：云端接触过滤初始化已推进，当前等待 W&B 在线初始化

- 用户最新日志显示动态发现 21 个带碰撞体的机器人刚体，地面目标为 `/World/ground/terrain/mesh`；未再出现上一轮地面过滤和 4096/139264 匹配数量错误。Actor/Critic 已成功构建，维度仍为 321/342，动作 31。
- 最后输出是 W&B 从 `/root/.netrc` 读取凭据并提示 API key 已配置，没有 run URL 或 PPO iteration。结合当前执行顺序，等待点位于在线 W&B 初始化阶段；不能把“读到凭据”当作“服务端连接/项目访问已成功”。
- 优先建议脱离 Isaac Sim 单独执行一次 30 秒 init 超时的 W&B 项目连接测试，区分网络/权限问题与嵌入仿真后的 SDK 行为；测试结果待反馈。也可在新进程中用 `WANDB_MODE=offline` 保留本地 W&B 日志并继续验证训练。
- 此时尚未取得 PPO 更新输出或有效脚地接触 smoke 的最终 PASS，不能记录为训练验收通过。本条没有修改训练代码或自动切换用户的日志模式。

### 2026-12-07：独立 W&B 测试返回 HTTP 403

- 用户在不启动 Isaac Sim 的独立 `wandb.init(project="t2_soccer", name="connection_check")` 测试中复现失败，错误为 HTTP 403 / `Error uploading run`；确认当前在线日志阻塞可独立于框架和仿真出现。
- `.netrc` 凭据已读取，但未证明身份验证和项目写入授权成功。响应的 GraphQL errors.message 内嵌 HTML `403 Forbidden` 页面，与常规结构化 `PERMISSION_ERROR` 不同；存在网络网关/代理/服务访问策略拒绝的可能，同时不能排除账号或 entity 权限。
- 下一步应核实当前本人凭据和实际可写的 W&B entity；若仍出现同类 HTML 403，再检查服务器到官方 GraphQL 端点的响应和网络出口配置。凭据与 API key 不进入聊天、配置或实验记录。
- 可用离线 W&B 先验证训练并保留本地日志，在线同步与正式 PPO 验收仍待用户操作结果；没有自动将在线失败切换为离线。

### 2026-12-07：W&B 官方近期地区访问限制线索

- 用户确认已设置团队 entity，但独立测试仍返回同类 HTML 403。截图显示的是组织账户项，不能单凭组织名是否带 `-org` 判定团队 entity 是否填写正确。
- 检索到 [W&B 官方问题 #13337](https://github.com/wandb/wandb/issues/13337)，其报错内容与用户日志一致。维护者在 2026-11-20 明确回复中国地区访问受限；这是比反复修改 API key/entity 更相关的外部线索。
- 仍需确认云服务器实际网络出口及无认证 `/healthz` 请求结果，不能仅凭截图认定该服务器的具体拒绝原因。若健康端点也返回同类 HTML 403，应优先按服务边缘访问策略排查。
- 建议保留现有账号配置，以显式 `WANDB_MODE=offline` 记录本地实验或使用 TensorBoard，避免在线初始化继续阻塞仿真训练；没有自动降级或修改凭据。

### 2026-12-07：回到盘带风格讨论，改为触球阶段的腿部运动约束

- 用户确认当前运行问题已解决，未提供新的 PPO 迭代、checkpoint 或性能数据，因此仅记录用户确认，不补写训练成绩。
- 新方向：不预先指定脚面接触区域，优先探索“髋/大腿带动送脚、触球时小腿在侧视平面接近竖直”的运动风格。原来的外脚背区域/法线方案暂不进入奖励实现。
- 需要区分可直接测量的小腿姿态与关节发力归因：小腿近竖直不能直接证明髋功率主导，也不能等同于膝关节伸直或静止。髋膝的协调运动可能是维持小腿绝对姿态所必需的。
- T2 几何可用 knee_pitch_link 与 ankle_pitch_link 的链接原点定义膝—踝向量；URDF 的膝到踝存在前向偏置，不能直接把某个 link 的局部 Z 轴当作小腿长轴。拟在机器人 yaw 对齐、世界 Z 竖直的矢状面中评估倾角。
- 当前仅讨论事件窗口内的小腿倾斜与快速甩动约束、髋运动贡献的后续评估方式；尚未改动奖励、观测、动作或训练参数。

### 2026-12-07：优先讨论稳定盘带中的同脚连续触球

- 用户基于脚踝灵活度限制，暂不约束外脚背触球，当前优先目标是一段稳定带球中同一只脚连续触球，减少无必要的左右脚交替争球。
- 最小方案建议：按独立、有效的分脚触球事件，比较本次脚与上一有效触球脚是否相同，结合非零命令、可控距离和球速追踪质量给予固定的小额奖励；第一脚不指定左右，不按连续次数无界累加。
- 持续接触不重复计分，分离需去抖；双脚同时触球不计连续奖励。明确变向、控球中断、长时间未触球或 reset 时允许重新开始；正常切脚不额外强罚。
- 当前 `first_ball_touch` 仅是回合首次脚球接触，`foot_ball_touch` 合并了左右脚，不能直接支撑该项；实现前需保留分脚接触事件和上一触球脚/时间状态。
- 此项左右规则对称，但不保证学习结果自动左右均衡；当前正中初始化可能产生单侧偏好，应与连续性效果分开评估。
- 本条是设计讨论记录，尚未增加该奖励或改变机器人动作/观测/初始化分布。

### 2026-12-10：用户确认当前 T2 版本可正常运行，作为 G1 适配基线

- 用户明确确认当前 T2 版本已经验证，可以正常运行；验证来源为用户反馈，本次未在本地重新执行 Isaac Sim 或训练。
- 当前版本作为后续提取公共足球环境、接入 G1 时的功能回归基线。用户尚未提供此次验证对应的提交、启动命令、checkpoint 或定量成绩，不据此补写四项技能或 PAM 的训练验收结果。
- 计划在同一个 Soccer-BFM/Soccer-BFM 远端仓库中，分别通过 `zzx/T2-JOGA` 和 `zzx/g1-JOGA` orphan 分支交付。公共足球逻辑可复用，机器人模型、关节/刚体映射、执行器、相机及 PAM 特征布局需按机器人独立适配。
- G1 型号尚未确定，尚未实施公共环境重构、G1 训练配置或远端 Git 操作；本次仅更新进度记录。

### 2026-12-10：准备交付 T2 独立分支

- 用户授权将当前 T2 版本保存到 `https://github.com/Soccer-BFM/Soccer-BFM` 的 `zzx/T2-JOGA` 分支。
- 已查询远端：目标分支尚不存在。采用独立发布目录创建没有父提交的根提交，保留原工作区 `cph/t2_gait` 分支、工作树和 origin 配置。
- 提交范围包含当前源代码、T2 模型、训练配置、测试和说明；排除日志、checkpoint、缓存、AMP 数据集、论文 PDF 及未接入的 `unitree_ros/`。
- 新增 `T2_JOGA_BASELINE.md`，说明 Isaac Lab 2.3.2 运行环境、安装/训练/播放入口及 PAM 未训练等状态；本次不改动训练实现。
- 分支推送状态以远端核验结果为准；本条准备记录本身不代表推送成功。
- 发布前重新执行本地回归，74/74 项通过；未在本地重新执行 GPU 仿真。检查发现旧 `run-test.yaml` 含硬编码 SwanLab 凭据，已移除该赋值，避免凭据进入独立分支。
- **发布完成（根提交后的本地记录）**：已成功推送 `zzx/T2-JOGA`，并用 `git ls-remote` 核验远端提交为 `fe826713e1dfe749393c77ee6a661b0b07abe0b5`，与发布目录 HEAD 一致。该分支当前只有一个没有父提交的根提交。
- 发布快照位于 `outputs/t2_joga_publish/`，包含 284 个文件，约 115.62 MiB；123 个 Python 文件语法检查通过。完整文件 SHA256 清单位于忽略目录 `outputs/t2_joga_snapshot_manifest.json`。
- 原仓库仍位于 `cph/t2_gait`，原 HEAD `ff66d343dfa069db1006687d348dda23fe200583` 和 Gitee origin 均保持不变。没有创建 G1 分支、合并其他分支或提交 PR；本条完成记录只追加在原工作区，未改变已核验的远端根提交。

### 2026-12-10：搭建 G1 rev 1.0 足球配置并准备独立分支

- 用户指定使用仓库中的 `g1_29dof_rev_1_0`，授权搭建并推送 `zzx/g1-JOGA`。远端查询确认该分支尚不存在，T2 分支仍为 `fe826713e1dfe749393c77ee6a661b0b07abe0b5`。
- 将原始 URDF、35 个所需网格及 Unitree BSD-3-Clause LICENSE 纳入 `legged_lab/assets/unitree_g1/`，无需发布整个嵌套的 `unitree_ros` 仓库。原始 URDF SHA256 为 `c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8`，资产清单包含每个文件的 SHA256 和来源仓库提交。
- 原 URDF 每只脚只有四个半径 5 mm 的脚底球形碰撞体，无法覆盖完整脚面。保留原文件逐字节不变，通过 `prepare_g1_asset.py` 生成足球副本，仅将双脚碰撞体替换为原足部 visual 网格，导入为凸包；惯量、质量、关节、限位及其他几何均保持一致。该接触近似尚未完成实物标定。
- 新增 `legged_lab/envs/unitree/g1_soccer_cfg.py` 及四套独立 `g1_{dribble,pass,shoot,receive}_{env,cfg}.py`；注册四个 `g1_soccer_*` 任务。沿用现有奖励与课程，不添加 WB-UAN 或同脚连续触球奖励。
- G1 29 个活动关节和动作顺序来自本版本 URDF；Actor 三帧历史为 303 维，Critic 为 324 维。逐组执行器力矩/速度上限与 URDF 一致，使用独立 `G1SoccerPDActuator`；PD 增益、armature、零指令延迟和初始姿态属于工程起点，未做 G1 实机辨识。
- 基础环境改为通过配置获取足部/骨盆/躯干/颈腰关节、姿态惩罚与终止碰撞映射；保留原模块路径和 T2 默认值。G1 无活动颈部，颈部缓冲区为 Nx0，接球颈部惩罚权重为零，不假造关节。
- G1 相机安装位置来自原 URDF 的 d435_joint，相对于 torso_link。安装旋转与约定的光学轴组合；90°×60° FOV、50 Hz、检测噪声与漏检参数是未标定的仿真假设，视觉延迟暂为零，不套用 T2 60±20 ms。未启用真实 RGB/深度相机渲染。
- G1 缺少配对数据、检测流标定和兼容 PAM 特征布局，当前仅支持 DR/ideal；选择 PAM 时在创建仿真前明确报错，不加载 T2 checkpoint。T2 PAM 工具保留。
- 播放入口按足球 runner 识别任务；smoke 根据受控关节数推导维度，支持 T2 与 G1。G1 日志默认项目 `g1_soccer`，新增 `G1_JOGA_BASELINE.md` 和资产说明。
- 本地新增 14 项 G1 检查，覆盖资产完整性、仅足部碰撞变化、29 关节动作/电机限位、合并后碰撞体映射、初始 FK/脚底间隙、相机安装旋转、无颈部缓冲区/PAM 拒绝、四任务课程与执行器限幅；连同既有测试共 88/88 项通过。初始平足 FK 给出约 2.17 cm 脚底间隙。
- **验证限制：本机没有 Isaac Lab/Isaac Sim，尚未执行 G1 GPU smoke、PPO rollout 或训练收敛验证。** T2 的用户验证不扩展为 G1 结论。云端首次运行需按说明验证导入、接触和观测。
- 发布将从独立根提交开始，保留已有 T2 远端分支和本地 Git 历史；推送结果以远端核验为准。
- 最终复核：88/88 项本地测试通过，相关文件 Black/isort/Flake8 检查通过。与已发布 T2 快照比对，四任务 env/cfg 与 T2 执行器相关共 11 个文件逐字节不变，所有既有 T2 公共配置默认值保持一致。
- G1 发布目录为 `outputs/g1_joga_publish/`，准备快照包含 341 个文件，约 134.50 MiB；139 个 Python 文件语法检查通过，凭据检查无命中。资产和框架随分支提供，不依赖被排除的 `unitree_ros/`、论文或本地缓存。
- **发布完成（根提交后的本地记录）**：已推送并用 `git ls-remote` 核验 G1 分支为 `62d93555c33ddf10803b0dc53f522fcb090bb8ec`，与发布目录 HEAD 一致，当前只有一个没有父提交的根提交。远端 T2 分支仍为 `fe826713e1dfe749393c77ee6a661b0b07abe0b5`，未被修改。
- 原工作区仍在 `cph/t2_gait`、HEAD `ff66d343dfa069db1006687d348dda23fe200583`，原 Gitee origin 保留。没有提交 PR、合并或强制覆盖分支；本条最终核验记录保存在本地，未改动已发布的根提交。

### 2026-12-10：G1 改为纯仿真 JOGA 主动视觉复现，补齐 31 个关节

- 用户明确 G1 不上真机，要求使用 JOGA 的相机参数计算训练观测，不创建真实/渲染相机。上一版“原装 G1 29 关节 + D435 位置 + 自设 FOV”不再作为当前 G1 训练设置。
- 核对论文附录 B.2/D.2：JOGA 的 31 关节由 G1 本体 29 关节与定制 yaw/pitch 颈部 2 关节构成。找到作者公开的 [joga-neck 训练模型](https://github.com/mfpeticco/joga-neck/tree/8a3a47d82d0054b9400f6183380930ab24d597fe/dynamixel/urdf)，导入颈部关节运动链、质量、惯性和相机固定变换，省略颈部/摄像头 visual，不创建 Camera prim 或读取 RGB/depth。
- 新增运行模型 `g1_31dof_joga.urdf` 及生成脚本；本体仍为用户指定 rev 1.0，保留原始及 29 关节足球资产。颈部派生文件按 CC BY 4.0 保留署名与许可，Unitree 本体保持 BSD-3-Clause。来源提交、原文件 SHA256、生成输入/输出 SHA256 均已记录。
- 相机内参取自 [JOGA 官方在线演示配置](https://joga.csail.mit.edu/demo/assets/skills.json?v=4)：416×416，fx=249.496、fy=249.371、cx=206.358、cy=206.038。论文只描述标定方法，未列出完整数值，因此明确区分“正文公开信息”和“作者公开配置”。
- 相机系采用论文 +X 前、+Y 左、+Z 上。相对于 neck_tilt_link 使用作者 camera_joint 的固定变换；颈部 mount 使用作者 G1 MJCF 的校准安装变换，不再采用原装 D435 或 T2 外参。由图像边界和内参推导的水平/垂直视场约为 79.633°/79.661°；实际判定使用内参及图像边界，支持球部分入画，不依赖对称半 FOV 近似。
- 保留作者 neck_root/pan/tilt 的真实惯性；yaw/pitch 与身体同时由策略控制。Kp/Kd 使用作者公开值（与论文约 6.60/5.92、0.155/0.137 对应），armature 使用论文 1.17/1.32×10^-3，指令延迟为 10 ms。颈部使用位置控制/箱形力矩限制，不套用本体力矩—速度限幅。限位、0.93 Nm/8.48 rad/s 来自论文 M288 型颈部 URDF，不混用演示中另一电机的 1.9 Nm 设置。
- 动作顺序对齐作者公开的 31 关节列表，Actor/ Critic 恢复为 321/342 维；接球颈部惩罚恢复 -0.005。默认颈部 pitch=1.0，接球 pitch=0.38 rad，来源为作者演示的标称姿态。
- 视觉延迟对齐表 VI：每环境启动采样 {0,1,2} 策略步，即 0/20/40 ms，跨 reset 保持；T2 原有每 reset 正态延迟不变。G1 不再套用 T2 角噪声、距离漏检或身体遮挡启发式；当前使用几何观测/FOV/保持和延迟。
- 当前阶段不包含拟合 PAM 或 WB-UAN，不能声称复现完整感知误差分布及论文成绩。官方在线演示采用矩形图像边界；论文设备整流曲线遮罩未公开，尚未复现该遮罩。无需为几何仿真阶段采集 G1 真机数据。
- 本地 95/95 项检查通过，包括 31 关节顺序、颈部惯性、正 yaw 向左/正 pitch 向下、动态相机运动、公开内参、视野边界/部分入画、启动延迟保持和 T2 延迟回归。Black/isort/Flake8 通过；T2 原有任务文件和配置默认值核对保持不变。仍未运行 G1 GPU smoke 或 PPO 训练。
- 本次在已有 `zzx/g1-JOGA` orphan 根历史上追加普通提交，不重建或强制覆盖历史；T2 分支不更新。推送结果待远端核验。
- **推送与核验完成（提交后的本地记录）**：远端 G1 分支为 `705d27530469c152e852d517e64045552402dc04`，父提交仍为原 G1 根提交 `62d93555c33ddf10803b0dc53f522fcb090bb8ec`；T2 分支仍为 `fe826713e1dfe749393c77ee6a661b0b07abe0b5`。发布快照 347 个文件、140 个 Python 语法检查通过，工作树干净。原工作区分支、HEAD 和 origin 保持不变；本条核验结果只追加于本地记录。

### 2026-12-10：将根目录开发仓库迁移到个人 GitHub main

- 用户授权将当前根目录仓库的远端改为 `https://github.com/ZzxGeorge/G1-Joga.git`，使用 `main` 并推送，不再连接 Gitee。查询目标远端没有现有分支或标签。
- 原工作区 HEAD 为 `ff66d343dfa069db1006687d348dda23fe200583`，原分支 `cph/t2_gait`，原 origin 指向 Booster Gitee。检查确认旧 HEAD 的 `run-test.yaml` 仍含历史硬编码凭据；仅移除工作区凭据不足以避免随旧提交历史上传。
- 采用保留本地旧分支、引入已清理的 G1 提交历史 `62d9355 -> 705d275` 建立 main 的方式迁移。保留工作区文件，不将旧 Gitee 历史上传到新 GitHub；备份旧索引及原远端/分支信息到被忽略的 outputs 目录。
- 根目录 origin 将替换为个人 GitHub；后续直接在根目录 main 提交/推送即可。团队 Soccer-BFM 的既有分支作为独立交付快照保留，不在此次迁移中更新。
- README 与 G1 安装说明改为个人仓库入口；本地参考 unitree_ros 和论文 PDF 加入忽略规则，运行所需 G1 模型和框架代码已包含在版本内。训练实现不变，沿用上一轮 95 项检查结果，不新增 GPU 验证结论。
- 推送和 tracking 状态以最后远端核验为准。
- 用户进一步授权删除根目录导入用的 `unitree_ros/` 与 `booster_T2/`。已先核验运行 G1 资产清单及 T2 模型；独立运行资产保留在 `legged_lab/assets/`。G1 资产准备脚本默认改为从已保留的原始 URDF/网格重建，继续保留上游模型提交信息，不依赖将删除的嵌套仓库。
- 已校验两个删除目标的绝对路径位于工作区内且为普通目录，随后删除成功。删除后资产重建脚本运行通过，全部 95 项检查通过，相关脚本 Black/Flake8 检查通过；没有改变训练参数或增加 GPU 验证结论。
- **迁移与首次推送完成**：根目录当前为 `main`，唯一 origin 为 `https://github.com/ZzxGeorge/G1-Joga.git`，已跟踪 `origin/main`。首次推送提交 `ca29efd6b0218d181e7239f5ad4cb93d88f624d6`，已通过 `git ls-remote --symref` 核验远端 main 与默认 HEAD 一致。
- main 历史为清理后的 G1 `62d9355 -> 705d275 -> ca29efd`，未上传旧 Booster 的 48 个历史提交。旧 `cph/t2_gait` 分支保留在本地且已取消旧上游跟踪；原索引、配置和 refs 信息备份位于忽略目录 `outputs/git_migration_20261210/`。
- 当前版本包含 302 个文件，137 个 Python 文件语法检查通过；不再包含根目录导入模型、嵌套 Unitree 仓库、论文 PDF、AMP 数据集或训练日志。运行 G1/T2 资产仍位于 `legged_lab/assets/`。后续可直接在根目录使用 `git add`、`git commit`、`git push`，无需再切换到 outputs 发布副本。

### 2026-12-10：同步清理后的配置到两个团队分支

- 用户要求同步至团队仓库现有的 `zzx/T2-JOGA` 和 `zzx/g1-JOGA`。分别在独立发布副本追加提交，没有合并分支或强制改写历史。
- T2 分支更新为 `d6254e4facf7e3cf98639cd560a5c8c5238806cf`，父提交为 `fe82671`。同步公共环境的机器人绑定、接触/延迟兼容与目录清理；保持 T2 动作、奖励及 T2 相机默认参数，仅注册 T2 足球任务，没有引入 G1 资产依赖。
- G1 分支更新为 `4a35cbcb8adce41f9f283aac3d5ef47ce822d275`，父提交为 `705d275`。保持当前 31 关节 JOGA 主动视觉配置，资产准备脚本改为使用已保留模型；团队安装命令指向团队分支。
- 两个分支均删除重复根目录 `booster_T2/`，不包含已移除的 `unitree_ros/`，所需运行资产仍在 `legged_lab/assets/`。T2 发布树 239 个文件，G1 发布树 302 个文件。
- 分别在实际发布副本执行检查：T2 74/74、G1 95/95 通过。两个分支已推送，`git ls-remote` 核验提交一致，发布副本工作区干净。未增加 GPU 验证结论。
- 根目录仍为个人仓库 `main`，origin 继续指向 `https://github.com/ZzxGeorge/G1-Joga.git`；本条只补充同步进度，不改变训练实现。

### 2026-12-10：按团队新要求独立建立 JOGA_reproduction 仓库

- 用户转达新安排：JOGA 独立放在 Soccer-BFM 组织下的 `JOGA_reproduction`，个人开发分支使用 `zzx/` 前缀，另一位开发者使用 `whr/`。旧 Soccer-BFM/Soccer-BFM 中的两个分支由学长移除，本次不恢复它们，也不向 Gitee 提交。
- 经认证查询，新仓库尚未创建，当前账号为组织管理员；已按要求创建 `https://github.com/Soccer-BFM/JOGA_reproduction`，初始设为私有。
- 将现有已检查的 T2 与 G1 版本分别提交到新仓库 `zzx/T2-JOGA`、`zzx/g1-JOGA`，保留各自独立根历史，更新 README/克隆命令和跨分支链接；计划以 G1 分支作为默认入口，不创建其他开发者的分支。
- 本轮只更改仓库入口、文档和发布目标，训练代码及配置不变，沿用上一轮 T2 74/74、G1 95/95 的检查结果，不重复声称新的 GPU 验证。
- 个人仓库 origin 暂仍为 ZzxGeorge/G1-Joga；团队发布副本改为新仓库。最终提交、默认分支及推送状态以远端核验结果为准。
- **新仓库发布完成**：已推送并核验 T2 `a9d1a810c3e8b45ae1b7b5e1b37c04ef98a14b5b` 与 G1 `09db7d54e7754cea9fe22802013495b3e408e0dd`；新仓库为私有，默认分支已设为 `zzx/g1-JOGA`，`git ls-remote --symref` 的 HEAD 与 G1 提交一致。
- 两个发布副本的 origin 均已改为 `https://github.com/Soccer-BFM/JOGA_reproduction.git`，已跟踪对应新远端分支。没有向旧 Soccer-BFM/Soccer-BFM 仓库恢复分支，没有提交到 Gitee，也没有创建 whr/ 分支。

### 2026-12-10：改为完整工程的单一 zzx/JOGA 分支

- 用户明确要求直接提交原有完整工程，不再区分 G1/T2 两个发布分支。采用统一分支 `zzx/JOGA`，包含当前根目录全部已跟踪源码、两种机器人的运行模型、配置、测试和说明；日志、缓存、论文及已删除的导入目录继续排除。
- 统一版本直接从个人工作区已清理的 Git 历史产生，不再根据机器人筛选文件。训练时用 `t2_soccer_*` 或 `g1_soccer_*` 任务选择机器人，保留现有代码组织与不同相机参数。
- README 和两份机器人说明改为统一分支的链接及克隆命令。此轮没有改变训练代码、模型或参数，沿用完整工程已有 95 项本地检查结果，没有新增 GPU 验证结论。
- 计划先推送和核验统一分支，再将仓库默认分支切换为 `zzx/JOGA`，移除旧的 `zzx/T2-JOGA` 和 `zzx/g1-JOGA` 远端分支；旧版本保留在本地发布副本供追溯，不影响其他贡献者前缀。
- 根目录将直接使用本地 `zzx/JOGA` 开发分支，通过名为 `joga` 的团队远端跟踪新仓库；原个人 origin/main 保留。最终状态以核验记录为准。
- **统一发布完成**：完整工程首次提交 `64c3e7db48c963831a96fb246d389202d0bca9e4` 已推送至新仓库 `zzx/JOGA`，默认 HEAD 已切换并核验一致。共 302 个已跟踪文件，包含两种机器人的源码、模型、配置和测试。
- 确认旧 T2/G1 分支在本地发布副本均有对应完整提交后，已以精确提交校验原子删除远端 `zzx/T2-JOGA` 与 `zzx/g1-JOGA`。旧发布副本转为本地归档，避免再次恢复拆分发布。
- 根目录当前分支为 `zzx/JOGA`，上游为 `joga/zzx/JOGA`，后续直接 `git push` 更新团队仓库。个人 origin/main 继续作为镜像保留；没有推送 Gitee，也不改动其他贡献者分支。

### 2026-12-11：排查 G1 播放时悬空与脚尖支撑，恢复物理碰撞排除

- 用户使用 `g1_soccer_dribble`、32 个环境，加载 `2026-12-10_18-26-41_joga31_dr_seed42`；反馈视觉上悬停一段时间，多数时间脚尖触地。本地没有该 checkpoint，也没有 Isaac Lab/Isaac Sim，不能直接复现其 rollout。
- 当前资产配置 `fix_base=False`、`disable_gravity=False`；静态默认姿态双脚为平足，最低足部碰撞点高于生成平面约 0.021667 m。URDF 总质量约 33.494683 kg，检查未发现非正定或违反惯性三角不等式的连杆惯量。未发现明显单位/默认姿态错误；这些静态结论不替代导入后 PhysX 状态验证。
- 确认漏项：足球副本将脚底四点球形碰撞体换成完整脚掌凸包，同时开启全身自碰撞，却没有恢复 JOGA 作者公开 MJCF 的六对 `contact/exclude`。左右 knee_link 与同侧 ankle_roll_link 是祖孙刚体，不能依赖直接父子关节的默认碰撞过滤。
- 离线按实际 URDF/default pose 计算 FK，以网格凸包和线性规划检查非相邻刚体交叠；双侧膝部支架—脚掌均有交叠，交集可容纳半径约 12.3373 mm 的球。此数值是交集内切球半径，不是沿某个方向的穿透深度。30 个碰撞几何的静态检查中没有检出其他非相邻凸包交叠；圆柱使用 128 边近似，不代表所有运动姿态都无碰撞。离线脚本/报告保存在忽略目录 `outputs/audit_g1_colliders.py` 和 `outputs/g1_collision_audit.json`，SciPy 仅为本地审计依赖。
- 在 G1 `robot_spec.py` 保存作者六对排除（左右肘—腕 pitch、骨盆—左右髋 roll、左右膝—同侧脚掌）；通过 `g1.py::spawn_g1_soccer` 在源资产生成后、环境克隆及 PhysX 复制前写入 `UsdPhysics.FilteredPairsAPI`。这是物理响应过滤；保留其他自碰撞、地面与球接触，未改 T2 资产、任务或奖励。每次生成场景均应用过滤，不依赖重新转换 URDF 缓存。
- `smoke_soccer.py` 新增 `--default_pose`：平地、关闭噪声/域随机化、零动作对应默认关节目标，不加载策略；输出根高度、左右脚原点高度/pitch、脚地接触力及自动重置计数，供云端区分资产响应与旧策略行为。脚原点高度不等于脚底间隙，PASS 不代表站立稳定或技能收敛。
- 本地新增真实 USD 关系测试，覆盖克隆后目标路径重映射、既有排除保留、重复调用、非法刚体/路径拒绝及 G1 生成回调的接入。完整 CPU/USD 检查 99/99 通过，相关 Python 文件 Black/isort/Flake8 通过；未执行 GPU 仿真。已确认碰撞配置错误，但不能将用户全部悬空现象仅凭静态交叠归因于它；旧策略可能保留脚尖支撑习惯，修正后应先做云端默认姿态/单环境播放，再新开训练验证。
- 用户授权将本次修正提交并同步到个人仓库 `ZzxGeorge/G1-Joga` 的 `main` 和团队仓库 `Soccer-BFM/JOGA_reproduction` 的 `zzx/JOGA`；推送前已核验两者均位于 `c2c461a0d6ef1ed28762a0aafbf0a980d7ea0d9e`，采用同一普通提交向前更新，最终状态以远端核验为准。

### 2026-12-11：用户反馈 G1 云端默认姿态冒烟结果

- 碰撞排除修正提交 `55c7d9a76571c3177170e07eb48dc4af391a9ad2` 已推送并核验个人 `main`、团队 `zzx/JOGA` 一致。
- 用户提供云端 `--default_pose` 的 250 步结果：actions=31、actor=321、critic=342，接口检查 PASS；237 个环境步检测到至少一只脚接地，累计自动重置 2 次。
- t=1/3/5 s 的根高度约 0.772 m，双脚坐标系原点高度约 0.0352 m，脚部 pitch 约 -0.21 度；接地时左右脚接触力模长之和约 324–334 N，与约 33.5 kg 整机的重力数量级一致。脚原点高度接近足部最低网格点偏移 0.035409145 m，支持双脚正常落地而非脚底悬空数厘米；pitch 数据支持采样时刻足部接近平放，不证明所有时刻的完整支撑面。
- 起始及重置后的零接触力/短暂离地符合默认生成间隙和下落过程。该模式只有固定关节目标 PD，没有策略提供主动平衡；跌倒后自动重置本身正常，不能仅凭两次重置判断资产错误。每秒打印不能还原两次重置前的完整动作或独立证明触发条件。
- 这次用户云端反馈验证了基本接地、承重及观测接口，不等同于持续站立稳定、旧 checkpoint 行为改善、全动态自碰撞或训练收敛验证。日志中的 carb 警告标注为 Performance warning，未导致本次检查退出失败。本轮仅补充实验记录，不修改终止条件、奖励或物理配置。

### 2026-12-12：训练主线收敛到 T2 dribble

- 用户明确不再开展 G1 机器人相关训练，将精力集中在 `t2_soccer_dribble`。
- 后续环境、奖励、训练、播放与问题排查均默认围绕 T2 盘带推进，不主动继续 G1 训练或适配；已有 G1 代码、资产和历史结果保留，无删除或迁移操作。
- 继续使用 T2 自身的机器人绑定及此前确认的 T2 kick 相机/感知配置，不将 G1/JOGA 的相机或执行器参数套用到 T2。
- 本次更新项目范围与记忆记录，不修改训练实现、奖励或配置，也不启动新训练。

### 2026-12-12：T2 dribble 初次触球探索困难，提出热身课程方案

- 用户反馈当前奖励难以引导机器人开始触球，希望额外奖励或分阶段训练，先探索到触球。本轮检查当前实现并提出设计，尚未修改奖励、课程或训练代码。
- 当前 T2 dribble 球中心在机器人正前方 x=0.4–1.0 m、y=0 初始化；命令从起步就覆盖 0–2 m/s 和全方向，10% 为站立命令；现有课程仅改变命令重采样周期。dribble 没有直接的首次触球奖励，虽然公共事件缓冲已有 `first_ball_touch`/`has_struck`。
- 按现有公式，球静止在前方 0.4/0.7/1.0 m 时，`ball_in_zone` 乘权重后分别约 1.441/1.168/0.791；静止球面对 0/0.5/1/2 m/s 命令的 `ball_velocity_match` 加权值分别约 2/1.558/0.736/0.037，以上尚未乘 step_dt。朝向、直立和姿态等项也可在静止时获得正奖励，存在停留而不探索触球的激励风险；具体主因还需真实奖励分项、触球率和感知日志验证。
- 建议采用“触球热身 → 低速直线盘带 → 完整盘带”的课程，逐渐退火辅助奖励。热身时让球在脚前易达、无穿透且满足 T2 相机可见性的区域采样，左右对称随机；先简化命令、地形及扰动，再恢复原始范围。球面—脚面间隙 5–15 cm 等数值仅作工程试验起点，需要实际碰撞几何/FOV 验证。
- 辅助信号建议为首次触球前的接近进展，以及每回合一次的有效首次足部触球奖励。接近进展可按新的历史最小足球距离计算，限制来回摆脚刷奖励；现有 nearest_foot_distance 是脚链接原点到球心的三维距离，只能作接近代理，不等同于表面间隙或实际触球。触球必须依靠真实足球接触力，并限制身体姿态/球高度，避免摔倒撞球和持续压球获益；不在此阶段引入指定脚面或同脚连续触球风格。
- 事件奖励需考虑 RewardManager 的 step_dt 缩放，并检查跌倒/重置是否能刷首次触球奖励；站立/姿态及运动正则化只做有节制的阶段调节，保留稳定性、限位和自碰撞约束。首次触球奖励不宜长期压过球速/方向任务。
- 课程是否升级应结合移动窗口首次有效触球率、首次触球耗时及触球前跌倒率，不能仅凭训练迭代数。70% 触球率和 3 s 内触球可作未验证的起步判据，不是论文参数或已验证标准。另需检查接触力阈值 5 N 与相机检测是否使真实轻触/近球观测被遗漏。

### 2026-12-12：实现 T2 dribble 显式多阶段训练与触球辅助奖励

- 用户授权以方便管理的方式实现多阶段配置及奖励，并要求提供 GitHub 上传、云端拉取与运行指令，由用户执行。本轮不提交、不推送、不启动云端训练；本地分支仍为 `zzx/JOGA`。
- `t2_dribble_cfg.py` 集中管理 `T2DribbleStageCfg` 和 `T2DribbleCurriculumCfg.touch/straight/full`，默认 touch。阶段手动切换，以真实指标/播放表现决定升级，不按固定迭代强制晋级；每次应用阶段先从完整奖励配置重建，避免覆盖值残留。
- touch：球心 x=0.4–0.55 m、y=±0.08 m；命令 0.2–0.5 m/s、初始朝向 ±15°；平地、8 s 回合，关闭环境 DR/本体观测噪声/推扰，减弱姿态和动作变化等正则化。straight：球心 x=0.4–0.75 m、y=±0.10 m；命令 0.3–1 m/s、±30°，平地、15 s 回合，环境 DR/本体噪声开启、推扰关闭。full 恢复原始球距、命令范围、20 s 回合、地形和随机化。
- `legged_lab/mdp/t2_dribble.py` 新增三个工程奖励：首次有效触球前刷新历史最小足球距离才给接近进展；超过原 5 N 足球接触阈值并在安全姿态/近地球条件下稳定确认 0.2 s 后，每回合发一次触球奖金；与环境终止判据一致的跌倒事件惩罚。躯干倾角限 35°、根高度高于终止阈值 0.1 m，不限定脚面或惯用脚。
- 接近/首次触球/跌倒实际权重分别为 touch 的 6 分/m、2 分/次、-5 分/次；straight 的 1、0.5、-5；full 的 0、0、-5。内部除以 step_dt 抵消 RewardManager 时间积分；full 保留跌倒惩罚，不能声称与论文奖励逐项完全相同。姿态、限位、自碰撞等基础项保留。
- 初始默认姿态的 URDF FK 静态检查：touch 的 31×31 共 961 个球心采样点全部在既有 T2 几何视场内，球面与左右足部网格世界 AABB 至少间隔约 0.0908 m；对应脚掌 collision/visual 使用同一网格。检查仅针对默认静态姿态和名义生成平面，不替代动态 PhysX 验收。
- 新增已完成回合的有效首次触球率、原始足球触球率、成功触球耗时、失败按回合时长计入的耗时、触球前跌倒率、总跌倒率及初始几何 FOV 比例。每回合向量直接交给 logger 聚合，避免不同重置批次的均值等权偏差；修正 OnPolicyRunner 只取首个 log 字典键而遗漏 rollout 后续新增指标的问题。
- train/play/smoke 支持 `--dribble_stage touch|straight|full`，仅用于 T2 dribble；日志按 `t2_soccer_dribble_<stage>` 分开。训练新增 `--init_from checkpoint.pt`，跨阶段只继承 actor/critic、动作标准差和观测归一化，保持新优化器并重置阶段时钟；同阶段 `--resume True` 恢复优化器和时钟，二者互斥。checkpoint 记录机器人和阶段，已知机器人或直接恢复阶段不匹配时在替换参数前报错；旧 T2 dribble 按 full 处理。
- T2 的 31 动作、321/342 维观测、相机外参/FOV/检测模型及电机参数不变。touch 关闭环境 DR 后，框架原有 DR 视觉延迟自然变为零；角噪声/检测概率以及执行器内部随机指令延迟仍保留，不宣称完全无感知/执行噪声。没有修改 G1 模型、训练配置或其他足球任务；既有 G1 回归仅调整为不再要求其课程与新 T2 探索课程完全相同。
- 新增 `T2_DRIBBLE_TRAINING.md`，说明配置入口、奖励、阶段切换标准、W&B 指标、逐阶段训练/恢复/播放、两个 GitHub 远端推送和云端拉取命令；更新 T2 基线入口。
- 本地完整 CPU/USD/W&B 离线检查 111/111 通过，涵盖阶段覆盖恢复、防重复进展/触球奖金、姿态/跌倒门限、事件奖励时间缩放、按回合聚合指标、重置隔离、阶段迁移/优化器/时钟及机器人标识检查。相关 Python 文件 Black/isort/Flake8 和 diff 空白检查通过；本机仍无 Isaac Lab/Isaac Sim，未执行本轮 GPU smoke、PPO rollout 或训练收敛验证。需由用户先在云端执行小规模 smoke 再训练。

### 2026-12-12：播放时可视化足球指令与实际速度

- 用户要求在球底部用箭头对比指令速度和实际运动方向。在 `play.py` 的有界面足球播放中默认启用，绿色为世界系指令 XY 速度，蓝色为球心实际世界系 XY 线速度；不再乘机器人姿态，不显示球的竖直速度或自转。
- 新增 `legged_lab/utils/ball_velocity_visualizer.py`。使用本地圆柱/锥体与 Isaac Lab VisualizationMarkers 组成两支箭头，无额外 USD 下载或 pip 依赖；形状不带碰撞/质量。尾部位于球外侧，近球底高度，绿/蓝采用不同粗细和微小高度差，避免同方向时完全遮挡。
- 共用速度—长度标尺，默认 1 m/s 对应 0.5 m，上限 1.5 m；速度小于 0.03 m/s 时隐藏该箭头。支持多环境独立方向/显隐、reset、随机命令重采样和固定 `--ball_velocity`。新增 `--ball_arrow_scale` 调整标尺，`--hide_ball_velocity_arrows` 关闭；headless 不创建 marker。
- 足球公共 `step(actions, render=True)` 增加可选渲染开关，原有调用默认行为不变；play 先完成物理更新与 reset，再更新箭头并渲染一次，避免用上一步球位置显示箭头。固定命令在 reset 后、绘制前重新覆盖并刷新最后一帧 actor command，避免箭头短暂显示 reset 随机命令；不推进观测历史。
- 没有更改训练奖励、观测维度、动作、电机或足球物理参数；说明已补充到 `T2_DRIBBLE_TRAINING.md`。本轮在用户已提交的本地 `3f04ff6` 基础上修改工作树，不提交、不推送。
- 新增 CPU 检查覆盖四个世界方向与球底锚点、速度比例及上限、零速度/纯竖直速度隐藏、输入不变性、多环境显隐与重新出现、手动命令 reset 同步。完整 CPU/USD/W&B 离线回归 116/116 通过，相关文件 Black/isort/Flake8 及 diff 空白检查通过；本机没有 Isaac Lab/Isaac Sim，尚未执行真实 viewport 或 GPU 渲染验收。

### 2026-12-13：旧三阶段 full 约 7000 轮的云端反馈

- 用户按 touch、straight、full 训练。full 约 7k 轮时开局能踢一脚，随后没有形成连续步态，也不会主动跟球。用户观察到接近 5.5 m 丢球距离时可能出现缓慢、不自然的挪动。尚无该次运行的 checkpoint、分项曲线或逐帧轨迹，无法确认是否由避免终止驱动。
- 静态分析发现原始速度匹配没有距离限制，静止姿态有持续正收益，原先的首次触球奖励也允许单次伸腿完成任务。按正前方 0.5 m、命令 0.5 m/s、姿态理想计算，静止与完美跟球主要正项约为 5.93 与 6.67 分/s，尚未扣除动作与稳定性代价。距离 2 m 时原区域奖励仅约 0.059 分/s。
- 旧 RSL-RL 的归一化统计在 1 亿样本后停止更新，原跨阶段加载一并继承计数。若单进程 4096 环境、每轮 24 步，约第 1018 轮即可触及上限。真实 checkpoint 是否冻结、动作噪声是否过低、球速衰减是否合理均待核验。

### 2026-12-13：先学步再带球的五阶段工程课程

**设计决定**

- 用户同意先修正训练归一化，再在现有足球 VecEnv 上学步、追球与控球。保留 31 动作、三帧 321/342 观测、PPO 和电机、足球物理。没有引入 23 动作步态模型、AMP、固定步频或指定脚面。此课程属于 T2 工程试验。
- 主线从零训练 walk，再按表现选择 chase、carry、turn、full。保留旧 7k 模型作为对照，可单独从它初始化 chase。所有预算和晋级参考都需要实测。

**代码实现**

- T2 盘带 Actor/Critic 不再于 1 亿样本冻结，训练第一帧也做归一化。新阶段保留均值、方差及策略标准差，统计计数最多继承 100 万，给命令、yaw、球相关输入设置有效标准差下限。直接恢复保留计数、优化器及阶段时钟。记录分组动作噪声，未强制放大探索。
- 新阶段先按动作所见命令计分，再为下一帧重采样。walk 屏蔽两套观测的球通道与丢球终止，训练速度和交替有效落脚。播放时箭头跟随机器人。chase 混合远球、近球与滚动初态，对静止近球保留接近速度。carry、turn、full 使用受距离限制的球速、共同前进、追赶、控球区与独立后续触球奖励。阶段阈值集中于 `t2_dribble_cfg.py`。
- 新 checkpoint 标注课程版本。旧 touch、straight 可直接选择，旧 full 原奖励续训指定 legacy_full 并提供旧日志实验名。新增步态、二三次触球、触球后完整 1 s 跟进、控球距离、丢球与分球距朝球速度统计。`smoke_soccer.py --roll_test` 可独立检查四种初速的自由滚动。
- 更正 12 月 12 日感知说明。当前 `_observe_ball` 中 T2 dr 模式的随机漏检和角噪声还要求 `observation_noise=True`。旧 touch 及新 walk、chase 关闭该开关，保留几何视场和遮挡判定。DR 视觉延迟独立受环境随机化控制。未修改感知模型。

**本地验证**

- CPU 轨迹测试暴露并修复了首触后观测帧计数取错缓冲区的问题。首次完整回归中，工作区路径下的 USD 25.5 无法创建内存场景，改用现有临时目录中同版本 USD 后复查通过。完整 CPU/USD/W&B 离线回归 126/126 通过。覆盖新阶段隔离、归一化与 TorchScript、旧模型兼容、行走与静止对比、近球追赶、滚动采样、触球去抖、确认取消、分环境清零与指标聚合。
- 本地无 Isaac Lab / Isaac Sim，未执行 GPU 仿真、PPO 训练或真实 viewport 验收。没有提交或推送。

**云端实验台账（新课程）**

| 试验 | 来源 | 优先记录 | 结果 |
| --- | --- | --- | --- |
| 步态主线 | walk | L40，4096 环境，预算 20000 轮。seed、运行目录、checkpoint、5 m 播放未提供 | 已收到迭代 23 的性能和行为快照，尚未验收步态 |
| 主动追球 | walk → chase | 远球朝球速度、首触后 1 s 位移、恢复耗时 | 待验证 |
| 可选对照 | 旧 full 7k → chase | 同条件追球及动作噪声，与 walk 迁移对照 | 未启动 |
| 持续控球 | chase → carry → turn → full | 二三次触球率、共同距离、球速误差、控球时间、丢球与跌倒 | 待验证 |
| 球物理 | 平地自由滚动 | 0.3、0.5、1、2 m/s 初速在 1、2、3、5 s 的速度与位移 | 待验证 |

### 2026-12-13：walk 云端早期性能基线

- 用户提供单卡 L40、4096 环境的第 23/20000 轮日志。累计 2,359,296 个环境步，吞吐 13,261 步/s。采集 7.306 s，学习 0.107 s，合计 7.413 s，采集占 98.56%。单次 nvidia-smi 显示 GPU 利用率 39%，显存 7328/46068 MiB，功耗 99 W。尚未获得连续采样或 CPU / GPU 分段耗时。
- 当轮平均回报 −3.30，平均回合长度 80.74 步（约 1.61 s，walk 上限 12 s）。Locomotion 跌倒率 1.0，有效步频 0.0073 步/s，平均水平速率 0.5745 m/s，沿命令速度 0.3200 m/s，速度误差 0.6227 m/s，滑移指标 0.3976 m/s。此时不能把根部移动视为已经学会行走。
- 代码排查发现每步至少两次全环境 _geometry()，存在重置时还会额外计算一次。walk 中角动量权重为 0 仍读取质量和惯量，球相关计算也未全部跳过。21 个自碰撞传感器仍为有效的自碰撞惩罚提供数据。各部分耗时待实测，尚不能归因于某个传感器或 CPU。
- Runner 的 ETA 以时分秒显示，超过 24 小时省略整天。按当前单轮耗时估算 20000 轮约 41.2 小时，不含保存和日志等额外用时。本次只记录云端反馈及静态分析，未改训练逻辑。

### 2026-12-13：T2 采集性能优化

**设计范围**

- 优先减少控制步中的重复计算和设备间传输。保留原奖励公式与权重、终止与重采样顺序、50 Hz 控制、4 个物理子步、PPO、归一化和 checkpoint 流程。保留足球刚体、全部 21 个自碰撞传感器、相机诊断及随机采样。

**代码实现**

- 每个控制步只调用一次 `_geometry()`，复用最后一个物理子步的地面接触力。无重置时 Critic 复用当前帧数据，有重置时在 `sim.forward()` 后只重读特权观测所需字段。初始化脚球距离仅计算重置行。
- 仅在 walk 屏蔽球观测、无丢球终止且启用项均为已知步态奖励时，跳过脚球几何、触球事件和控球统计。角动量权重为零时跳过计算。其余阶段需要角动量时，在启动随机化完成后缓存固定的质量和惯量，仍逐步更新质心、位姿和速度。
- 固定索引留在仿真设备上。开启材质随机化时每次重置只把环境编号传回 CPU 一次。各自碰撞传感器仍分别取力模长的历史最大值，合并后统一按严格大于 10 N 计数。

**本地离线验证**

- CPU / USD / W&B 离线回归 129/129 通过。新增 `tests/test_t2_collection.py`，覆盖步态奖励和统计、接触力阈值、部分环境重置后的 Critic 状态、惯性参数缓存。
- 对照 `83cf009`，八个阶段分别使用 8 行合成输入、65 个控制步，包含命令重采样、足部接触、跌倒、丢球距离越界和超时场景。逐项启用奖励、总奖励、Actor / Critic 观测、终止标志、命令、回合日志、视觉诊断与 CPU 随机数状态逐步一致。每阶段全环境几何计算从 145 次降至 65 次。
- 单线程 CPU 合成 walk 测试用 128 行输入，新旧版本交替执行，预热 15 步后各计时 200 步，单步中位耗时从 5.10 ms 降至 2.42 ms。使用合成刚体、传感器和简化旋转，未包含 Isaac Sim / PhysX、真实 RewardManager 或 PPO。该数字仅用于对比本地张量计算。

**云端待验证**

- 尚未运行优化后的 L40 仿真。建议在同一台 L40、4096 环境、相同 walk checkpoint 与日志设置下，跳过预热，对比连续 100 轮的 `Perf/collection time`、`Perf/learning_time` 和 `Perf/total_fps` 中位数，同时记录回合长度和跌倒率。此前第 23 轮只是单点参考。

### 2026-12-13：V1 走跑 AMP 与 V1.1 近球动态 mask

**设计与范围**

- 用户报告 walk 出现前跳以匹配速度。先检查走跑先验对步态的影响，再从同一个 walk 模型比较追球时的 fixed 与 masked。保留 off 对照。只用原有 T2 走跑 TXT，暂不训练第二个足球判别器。
- `motphys_t2` 本地 406 个 32 列 CSV 共 38,269 帧，含 dribble 73 段和 adjust 24 段。关节序与去除腕部后的 URDF 对齐，未发现非有限数。原始帧率未确认，后续转换需处理头部两列。

**代码实现**

- 基于 `main` 的 `599d492` 保留原 PPO、31 动作、321/342 维观测、阶段配置与足球奖励。足球环境新增自动 reset 前的 64 维运动特征，训练 Runner 组合相邻两帧。配置和权重集中于 `T2LocomotionAmpCfg`。仅 AMP 训练和相应 smoke 读取专家。三个模式默认分目录。
- 复用仓库判别器和梯度惩罚，判别器使用独立优化器。walk 全程权重 1，后续 masked 从 0.6 m 到 1.5 m 平滑从 0.1 增至 1，足部触球降到 0.1。每秒最大扣分 2，第一次更新前及回合首帧不扣分。过滤近球、触球冷却、终止与跨回合负样本。合格样本不足则跳过更新。
- 直接恢复检查模式和专家文件，恢复两个优化器。阶段交接可继承判别器与特征尺度，重开两个优化器及课程时钟。新增 AMP 曲线和三个跳跃诊断指标，播放只需策略 checkpoint。

**本地离线验证**

- 走跑专家抽查显示手端相对肘 yaw 链接偏移约 ±0.212 m，已按数据对齐。walk 筛选 58 个文件、20,702 个运动帧对，后续阶段 130 个文件、46,522 个运动帧对。两组另有 6,304 个站立帧对。
- 本地真实专家和合成策略帧的 CPU 前向、梯度及奖励范围检查通过。新增 10 项回归，完整离线测试 139/139 通过。覆盖采样、关节序、动态权重、奖励尺度、重置、冷却、跳跃统计、采集调用顺序、恢复和迁移。Python 编译、Black、isort、Flake8 通过。

**云端待验证**

- 尚未运行带 AMP 的 Isaac Lab / PhysX、L40 训练或播放。建议从头验证 masked walk，检查相同速度下同步落地、腾空、垂直起伏和速度误差，再做同源 chase 对照。详细命令和验收项见 [AMP 实验记录](T2_DRIBBLE_AMP.md)。未提交或推送。

### 2026-12-13：T2 专家数据的 Git 跟踪范围

- 调整 `.gitignore`，允许跟踪 `motion_amp_expert_t2/` 的 132 个走跑 TXT 和 `motphys_t2/` 的 406 个足球 CSV，其他数据集继续忽略。此次仅修改忽略规则和说明，未暂存、提交或推送数据。

### 2026-12-13：motphys_t2 动作列顺序修正

- **诊断**。在 `main` 的 `b907337` 核对 406 个原始 CSV 均已跟踪。32 列文件存放根位姿 7 列、头部 2 列和身体关节 23 列。旧转换脚本读取 `7:30` 会错把头部当左臂并漏掉右踝两列，两个播放器也依赖手动指定带头部格式。
- **实现**。共用读取器自动选择 32 列的 `9:32` 或旧 30 列的 `7:30`，兼容 83 列 AMP 导出帧。保留头部原始数据，额外生成 `outputs/motphys_t2_23dof/` 下的 406 个 30 列 CSV。未改时间顺序、关节符号和训练数据选择。复现命令见 [AMP 数据说明](T2_DRIBBLE_AMP.md#motphys_t2-与-23-关节接口)。
- **本地验证**。逐帧对照 38,269 帧，保留字段文本和加载后的数值均一致。XML、URDF 与策略去除头腕后的身体关节顺序一致。按本地 URDF 的 23 关节范围检查，旧切片每帧至少一个关节偏离限位超过 5°，修正后最大偏差约 2°。保留源角度，未截断。新增 5 项测试，完整离线回归 144/144 通过，编译及格式检查通过。
- **待验证**。本地临时安装的 MuJoCo 3.3.2 和 3.3.7 均出现 Windows 插件 DLL 初始化失败。TXT 测试使用模拟末端和根姿态，仅验证列序与写入。实际正向运动学、窗口播放和原始动作帧率尚未验收。未修改项目依赖、启动训练、提交或推送。

### 2026-12-14：完整 T2 URDF 可视化 CSV

- 对照用户的查看器截图，`catch_run_L30_run_R150.csv` 索引 83 的 25 个原始关节角均与截图吻合。原文件未包含手腕，直接导入 31 关节模型会导致右臂、腰、双腿错位。
- 新增 `python legged_lab/scripts/dataset/t2_motion_csv.py --urdf31`，按 URDF 关节名排列，保留根位姿和头部，左右腕各插入 3 个零值。输出 `outputs/motphys_t2_31dof/` 及本地打包文件 `outputs/motphys_t2_31dof.zip`。原始数据、23 关节副本及训练配置均未改动。
- 本地逐帧验证 406 个文件、38,269 帧，每帧 38 列，移除 6 个占位值后与原始数值文本完全一致。ZIP 完整性检查通过，离线回归 145/145 通过。尚未在截图中的第三方查看器实际播放。

### 2026-12-14：motphys_t2 侧移等动作的世界坐标轴校正

- **诊断**。用户观察到 `run_to_sidestep` 从空中向下跑。对照原始和 31 关节导出文件，根位姿一致，四元数模长最大偏差约 9.0 × 10⁻⁷。16 个 `run_to_sidestep_*_free_*`、2 个 `run_sidestep_free_*`、7 个盘带及 1 个守门动作的平移与姿态均符合 −Y 向上特征。4 个 `run_to_sidestep_stop_*` 保持原样。
- **设计与实现**。新增离线脚本 `t2_motion_axes.py`，同步旋转根位置和姿态，使用双脚 URDF 网格估算地面。另存 `outputs/motphys_t2_31dof_fixed/`，本地打包同名 ZIP，按文件记录校正前后根高度范围至 `outputs/motphys_t2_31dof_fixed_report.csv`。复现命令见 [AMP 数据说明](T2_DRIBBLE_AMP.md#在-31-关节-urdf-查看器里播放)。
- **本地验证**。406 个文件共 38,269 帧。校正 26 个文件的 2,894 帧，关节列文本不变，其余 380 个文件逐字节一致。独立复算旋转矩阵、平移增量及足底网格，校正帧最低点均未低于地面超过 10⁻⁷ m。`run_to_sidestep_L90_free_forward` 首末根高度从 3.213 / 0.228 m 变为 0.857 / 0.879 m。ZIP 完整性及内容一致性通过，离线回归 148/148 通过。
- **验证边界**。高度是可视化估计值，真实接触、滑步与第三方查看器播放效果待验收。原始 CSV、原导出目录和训练数据源未变，未启动训练或云端验证。

### 2026-12-14：masked walk 约 1 万轮后步态诊断

- **用户训练反馈**。用户确认使用 `--dribble_amp masked`，walk 约 1 万轮后步态仍不自然。未收到该次训练的指标、模型或视频，暂不能确定判别器是否饱和或具体异常步态。
- **本地复核**。检查 132 个走跑 TXT 共 87,978 帧，按 URDF 复算四个末端，最大位置误差约 0.16 mm。实际 walk 读取器选中 58 个文件，合计 20,702 个运动帧对、6,304 个站立帧对。AMP 专项 CPU 测试 10/10 通过。详见 [AMP 实验记录](T2_DRIBBLE_AMP.md#7-2026-12-14-步态诊断)。
- **设计待确认**。优先对照专家与仿真速度的计算方式、参考状态初始化和风格奖励强度。后续区分机器人运动参考与球速意图。仅更新记录，未改训练代码、启动实验或验证云端收敛。

### 2026-12-14 盘带指令与最终行为验收目标

- **用户目标**。唯一外部指令是足球在世界系的期望速度向量。允许机器人自行选择追球速度、绕球路径和转身速度。walk 预训练可使用独立的内部步态参考，不能要求操作者同时指定机器人速度。
- **用户纠正的零指令行为**。command 为零时足球的目标速度为零。球可见且在 zone 外时主动追球，入区后按需收球，直至球留在区内且机器人站稳。盘带中切零也按此规则处理。若球再次滚出且可见，恢复追球。静止球已经在区内时无需踢球。
- **非零指令**。远球可见时主动追上并把球纳入身体前方的控球区。大角度改向时允许短暂减速和调整站位，尽快使机器人朝向、机器人指向球的方向和目标球速方向一致。持续盘带时兼顾球在区内的时间和球速向量误差。球再次脱离但可见时恢复追球。
- **待验收**。按 [固定验收场景](T2_DRIBBLE_PIPELINE.md#固定验收场景) 单独测试零指令追球、收停、再追，以及非零指令带球和改向。分开记录追球耗时和入区后的停稳表现。
- **当前实现差距**。现有 play 省略 `--ball_velocity` 会沿用环境采样指令。chase 与 carry 默认不采样零指令。现有朝向奖励只衡量是否面向球。已整理 [训练清单与实验日志](T2_DRIBBLE_PIPELINE.md)，未修改训练代码或启动验证。

### 2026-12-14　E005 · walk V2 复用 T2 步态配置

- **设计**　按用户要求撤销 walk 速度和方向课程，直接复用 [t2_walk_cfg.py](legged_lab/envs/booster/t2_walk_cfg.py) 的五组指令、21 项奖励和步态超参数。保留足球环境、31 维动作、321/342 观测、3 帧历史、50 Hz、经验归一化和足球电机限制。后续阶段手动选择，零球速先追后停的目标保持不变。
- **实现**　walk 在原指令槽传入当前机体系目标旋转得到的世界 XY 速度及目标 yaw 角速度。播放固定世界速度时转向目标为零。启用 80% RSI、正向 AMP 融合、全量 MotionWeight 采样、步态启动随机化和三帧镜像损失。使用足球 Runner 的独立判别器优化器，每轮 20 次更新，批量上限 2048。未接入旧 23 动作模型和里程计。判别器宽度写入 checkpoint，兼容 walk 到 chase 及其后续恢复。
- **本地测试**　155/155 通过，修改的 Python 文件编译与格式检查通过。真实 132 份专家文件读出 87,846 个合法相邻帧对，预采样 200,000 个索引。CPU 合成重置与前向检查见 [E005](T2_DRIBBLE_PIPELINE.md#实验日志)。
- **云端待验证**　未启动训练。旧 walk 不能直接恢复新版优化器，建议从头训练。重点检查启动事件、地形和足底接触、双支撑与航向偏差终止率、判别器分数、采集和学习耗时、静止起步及多方向自然性。操作见 [训练说明](T2_DRIBBLE_TRAINING.md#云端起步)。
