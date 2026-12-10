# T2 PAM：代码、数据与使用方法

当前完成的是 PAM 的数据处理、离线拟合和仿真观测接入。**尚无真实 T2 配对数据、完整图像内参或实机拟合模型**。没有启动足球 PPO 训练，也没有加入 WB-UAN。

## 1. 从哪里阅读

| 文件 | 作用 |
| --- | --- |
| `legged_lab/envs/booster/soccer_base_cfg.py` | `SoccerPamCfg` 与 `perception_mode`，四个任务继承共用 |
| `legged_lab/envs/booster/soccer_base_env.py` | `_observe_ball()` 构建上下文并调用 PAM，再走视觉更新、延迟和位置保持 |
| `legged_lab/perception/pam.py` | 相机参数、投影/反投影、网络、论文损失、checkpoint 和冻结采样器 |
| `legged_lab/perception/pam_mocap.py` | 80 ms 姿态平滑、marker 到光学系/root 系的真值变换 |
| `legged_lab/perception/pam_data.py` | 8 ms 时间配对、漏检标签、残差目标及按片段划分数据 |
| `legged_lab/perception/pam_training.py` | 离线拟合和评估，不依赖 Isaac Lab |
| `legged_lab/scripts/{prepare_pam_data,train_pam,evaluate_pam}.py` | 三个离线命令入口 |
| `configs/pam/t2_camera.template.json` | T2 参数模板；`null` 必须用实际标定结果填写 |

四个任务仍各有自己的 `t2_*_cfg.py` 和 `t2_*_env.py`，不在任务文件里复制一套 PAM。

## 2. 与论文对齐的内容

依据 Joga II-A，PAM 学习的是：

```text
phi -> mu[4], sigma[4], detection_probability[1]
真实球位置 -> 理想检测框 b
采样 r ~ Normal(mu, diag(sigma²))
采样 s ~ Bernoulli(detection_probability)
带误差检测框 = b + r
反投影 -> 相机系球位置
FOV / 视觉更新 / 延迟 -> actor 的 (x, y, z, visible)
```

四维框表示为 `(u_center, v_center, log(width), log(height))`，前两维单位为像素，后两维无量纲。不是直接对三维球位置加高斯噪声，也不是只学习一个标定修正矩阵。

T2 上下文固定为 **17 维**，单位为 m、rad/s 和无量纲重力方向：

| 范围（Python 切片） | 含义 |
| --- | --- |
| `0:3` | 真实球在 T2 相机光学系中的位置 |
| `3:6` | root 角速度，在 root 机体系表达 |
| `6:8` | `aa_head_yaw_joint, head_pitch_joint` 速度 |
| `8:11` | `waist_pitch_joint, waist_roll_joint, waist_yaw_joint` 速度 |
| `11:14` | root 机体系重力投影，水平姿态为 `(0,0,-1)` |
| `14:17` | 真实球在 root 机体系中的位置，包含完整 roll/pitch/yaw 变换 |

PAM 训练和仿真采样使用球真值作为条件；策略不会收到这 17 维 PAM 上下文。Actor/Critic 维度保持 321/342。

损失是检测成功帧上的四维 Gaussian NLL，加所有帧上的 visibility BCE。两项都按批次总帧数归一化；漏检帧不参与框误差回归。`visibility_weight` 是 BCE 权重。框中心与 log-size 的归一化只用训练片段计算，模型输出和 NLL 还原为原始框单位。

网络默认 `17 → 128 → 128 → 9`、ELU、dropout=0.1，AdamW、lr=1e-3、weight_decay=1e-4、batch=1024、epochs=100、visibility_weight=1。**这些具体网络宽度和优化值是可调的工程初值，论文没有公开相应数值**，不能称为原文精确超参数。sigma 的标准化 log-scale 截断到 [-7,3] 防止数值溢出。

## 3. T2 相机适配

继续使用用户提供的 T2 kick 参考：相对 `head_pitch_link` 的位置 `(0.08622,0,0.08288)` m、wxyz 四元数 `(0.46229037,0,0.88672860,0)`、105°×94° FOV、50 Hz 更新，默认视觉延迟 60±20 ms，每回合取整为策略步并截断到 0–19 步。

这些是当前参考配置，不是已完成的新相机实机标定。若实测安装外参不同，应同时更新 `SoccerPerceptionCfg` 与标定文件，并重新准备数据/拟合；加载器会拒绝与环境外参、FOV、球半径或上下文布局不一致的模型。

论文相机是 +X 前方；本仓库 T2 参考相机是 **+Z 前方**。因此使用以下同等针孔关系：

```text
u = cx + u_sign * fx * x/z
v = cy + v_sign * fy * y/z
logw = log(2*fx*R/z)
logh = log(2*fy*R/z)

z_hat = 2*fx*R/exp(logw_hat)
x_hat = (u_hat-cx)*z_hat/(u_sign*fx)
y_hat = (v_hat-cy)*z_hat/(v_sign*fy)
```

`u_sign/v_sign` 必须各为 ±1，取决于 T2 光学 X/Y 与图像像素轴的实际对应关系；仅凭绝对角度 FOV 判断无法确定符号。反投影按论文使用**框宽度**恢复深度。

复制模板为 `configs/pam/t2_camera.json`，填入实际检测流的 `image_width,image_height,fx,fy,cx,cy,u_sign,v_sign,stream_id`。内参必须对应去畸变、resize/crop/letterbox **之后**的图像。模板不会从 FOV 猜焦距，也没有搬用 G1 的 OAK-1 W 或 416×416 参数。若图像轴与 T2 光学轴之间不只是符号差异，应先完成完整坐标变换，不能仅改 sign。

去畸变及无效像素 mask 应在实际检测数据管线执行；落在 letterbox/无效整流像素区域的球按漏检记录，PAM 会从标签中学习该分布。本实现不运行 RGB 检测器或深度相机。

PAM 模式保留几何 FOV 和 T2 视觉延迟。手工 ±0.05 rad 角噪声、0.9/0.1 检测概率、距离衰减、机器人朝向系 x<0 遮挡门控**不叠加到 PAM 输出上**；这些误差与漏检应由配对数据学习。`body_occluded` 日志仍是旧规则的诊断值，不是 PAM 的有效门控。

`observation_noise=False` 只会关掉本体噪声，不会关闭 PAM。`pam.retain_latency=True` 默认保留延迟，即使 play 关闭物理 DR。漏检时输出延迟后的可见性标志，位置保持最后一个成功检测的位置；reset 清空缓存。

## 4. 采集数据格式

每个独立采集片段保存一个 **NPZ**，不用 pickle/object 数组。文件名作为 sequence ID，必须唯一。相邻或重叠片段应合并为同一独立序列，不能靠改文件名把同一轨迹拆到训练和验证两边。数据应覆盖行走、运球、球距离/方向、头腰运动、运动模糊和身体遮挡；所有检测帧都要写入，**包括没有输出框的帧**。

所有时间戳用已经对齐的同一时钟，单位秒、单调不降。检测时间应为图像采集时间，不是推理完成/消息到达时间，否则会将延迟混入误差后再次叠加。准备脚本按最近邻分别对齐 MoCap 和本体状态，误差超过 8 ms 的帧丢弃；不自动估计时钟偏移。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `detector_timestamp_s` | `(Nd,)` | 每次相机采集的时间，包括漏检帧 |
| `detected` | `(Nd,)` bool/0或1 | 目标足球是否有有效检测框 |
| `bbox_xyxy` | `(Nd,4)` | 处理后的图像像素坐标 `(xmin,ymin,xmax,ymax)`；漏检可填 NaN |
| `mocap_timestamp_s` | `(Nm,)` | MoCap 时间 |
| `robot_timestamp_s` | `(Nr,)` | 本体状态时间 |
| `base_ang_vel` | `(Nr,3)` | root 机体系角速度 |
| `neck_joint_vel` | `(Nr,2)` | 上述颈部顺序，rad/s |
| `waist_joint_vel` | `(Nr,3)` | 上述腰部顺序，rad/s |
| `projected_gravity` | `(Nr,3)` | root 系单位重力方向 |

MoCap 真值可以选下面一种输入方式。

**方式 A：测得的 world marker 位姿（推荐）。** 增加：

| 字段 | 形状 |
| --- | --- |
| `ball_center_pos_w` | `(Nm,3)`，世界系足球中心，m |
| `camera_marker_pos_w`, `base_marker_pos_w` | 各 `(Nm,3)`，m |
| `camera_marker_quat_w`, `base_marker_quat_w` | 各 `(Nm,4)`，wxyz |
| `camera_marker_to_optical_pos` | 固定 `(3,)`，光学原点在相机 marker 系中的位置 |
| `camera_marker_to_optical_quat` | 固定 `(4,)`，将光学向量转到 marker 系的 wxyz |
| `base_marker_to_root_pos`, `base_marker_to_root_quat` | 固定 `(3,)/(4,)`，同理，将机器人 root 变换到 base marker 系 |

脚本先对 marker 姿态做 80 ms 中心窗口平滑，再组合测得的 marker-to-optical/root 变换，得到球在光学系和 root 系中的位置。平滑采用四元数符号连续化后的归一化弦均值；论文只给窗口长度，未指定平均算法。此离线平滑会用未来样本，不放进策略在线观测。边缘帧采用现有窗口。

marker 到 optical 的变换应来自实际 CAD/标定，不能用环境里的 head 外参代替相机 MoCap 真值，否则会掩盖希望 PAM 学习的安装差异。足球 marker 的位置也必须先变为**球心**。

**方式 B：已有预处理好的真值。** 增加 `ball_camera_pos(Nm,3)`、`ball_base_pos(Nm,3)`，以及标量 `orientation_smoothing_ms=80` 声明已按要求平滑。此模式不会再平滑或重复应用外参；应保证相机是 T2 +Z 前方的光学系，base 是仿真 root 的完整机体系。

准备过程保留所有匹配且真值在几何 FOV 内的帧，包括遮挡、模糊和无效像素造成的漏检。FOV 外的帧由环境硬门控负责，故不放进拟合分布。输出包含原始时间戳、sequence ID、数据来源和标定 hash。

## 5. 命令顺序

以下从仓库根目录运行。离线命令只需要 NumPy 和 PyTorch；足球训练/smoke 需要仓库原有 Isaac Lab 环境。路径是采集完成后的示例，不代表文件已经存在。

```bash
# 1. 填写 t2_camera.json 后，准备至少两个独立采集片段
python -m legged_lab.scripts.prepare_pam_data \
  --inputs data/pam/raw/session_01.npz data/pam/raw/session_02.npz \
  --calibration configs/pam/t2_camera.json \
  --provenance hardware --output data/pam/paired.npz

# 2. 拟合 PAM；按采集片段划分训练/验证，仅用训练集计算归一化参数
python -m legged_lab.scripts.train_pam \
  --data data/pam/paired.npz --calibration configs/pam/t2_camera.json \
  --output logs/pam/t2_pam.pt --epochs 100 --device cuda:0

# 3. 复核 checkpoint 的验证片段；不能当成独立测试集成绩
python -m legged_lab.scripts.evaluate_pam \
  --checkpoint logs/pam/t2_pam.pt --data data/pam/paired.npz \
  --split validation --output logs/pam/validation.json

# 独立测试：另采集从未用于训练/模型选择的序列，准备 paired_test.npz 后
python -m legged_lab.scripts.evaluate_pam \
  --checkpoint logs/pam/t2_pam.pt --data data/pam/paired_test.npz \
  --split external --output logs/pam/test.json

# 4. 先在 Isaac Lab 中检查 PAM rollout
python legged_lab/scripts/smoke_soccer.py --task t2_soccer_dribble \
  --pam_checkpoint logs/pam/t2_pam.pt --num_envs 16 --steps 100 --headless

# 5. 训练技能策略，其他任务替换为 pass / shoot / receive
python legged_lab/scripts/train.py --task t2_soccer_dribble \
  --perception_mode pam --pam_checkpoint logs/pam/t2_pam.pt --headless
```

PowerShell 可将多行命令合成一行，或使用反引号换行。

`--pam_checkpoint` 会隐含选择 PAM；没有提供该参数时任务默认仍为 DR。play 同样支持这两个参数用于仿真评测。加载缺失、未训练、布局/标定不匹配的模型会报错；合成测试来源默认拒绝，只有显式 `--allow_synthetic_pam` 才可用于管线 smoke。

checkpoint 保存拟合数据来源、数据/标定 hash、网络参数、训练集归一化、片段划分及最优验证轮次。PPO checkpoint 的 infos 另外记录 PAM 文件 hash，方便实验追溯。评估报告包括检测 BCE/Brier、实际/预测检测率、框残差 bias/RMSE 和预测 sigma；仍需结合距离/视角/转动速度分组检查并做实机对比，单一平均值不能证明全分布对齐。

PAM 在 PPO 训练期间处于 eval 模式且全部参数冻结，不进入 PPO 优化器。导出的策略仍只含 actor；实机使用真实检测结果形成相同的 `(camera xyz, visible)` 接口，**不部署 PAM**。
# G1 rev 1.0 compatibility

The PAM feature layout and checkpoints described in this guide currently target T2.
The G1 simulation now adds the author's Joga neck (29 body + 2 neck joints) and uses
the published +X-forward geometric camera. Its environment still rejects T2 PAM
checkpoints: axes, joints and model provenance differ. Use `dr` or `ideal` for the
current geometry-only simulation stage; no hardware calibration is needed for it.
A full PAM reproduction requires a compatible fitted artifact or dataset.
See [G1_JOGA_BASELINE.md](G1_JOGA_BASELINE.md).

