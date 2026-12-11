# G1 JOGA 开发基线

团队主仓库：[`Soccer-BFM/JOGA_reproduction`](https://github.com/Soccer-BFM/JOGA_reproduction)。
统一开发分支：[`zzx/JOGA`](https://github.com/Soccer-BFM/JOGA_reproduction/tree/zzx/JOGA)，同时包含 G1 和 T2。
个人镜像保留在 [`ZzxGeorge/G1-Joga` 的 `main`](https://github.com/ZzxGeorge/G1-Joga/tree/main)。
使用用户指定的 **`g1_29dof_rev_1_0` 本体 + JOGA 作者公开的两自由度颈部**，共 31 个受控关节。
目标为纯仿真复现，不部署真机；不创建 RGB/深度渲染相机，使用运动链和相机参数计算球的观测。
本分支使用完整足球框架，通过 `--task g1_soccer_*` 选择 G1，通过 `--task t2_soccer_*` 选择 T2。

## 已实现与验证范围

- 31 维动作；每帧观测 `14 + 3 × 31 = 107`，三帧历史 Actor **321** 维，Critic **342** 维。
- `g1_soccer_dribble`、`g1_soccer_pass`、`g1_soccer_shoot`、`g1_soccer_receive`
  四个独立 env/cfg，沿用已有 Joga 奖励计算、命令和课程。
- G1 独立执行器参数、默认姿态、骨盆/躯干/脚部映射、终止碰撞及接触过滤。
- 颈部 yaw/pitch 与本体关节同时由策略控制；接球的颈部速度/加速度惩罚恢复论文权重。
- 训练、播放、smoke 和 W&B 接口均已支持 G1；日志默认项目为 `g1_soccer`。
- 已完成本地 CPU/静态检查，**尚未在 Isaac Sim/云端 GPU 上运行 G1 smoke 或 PPO 训练**。
  T2 的既有运行结论不代表 G1 已通过运行验收；本分支没有预训练策略。

旧 29 关节版本的 checkpoint 与当前 31 关节网络维度不兼容，需要重新训练。

公共足球环境目前继续位于 `legged_lab/envs/booster/soccer_base_env.py`，
通过配置读取机器人差异；保留该路径以兼容已有 T2 代码。
G1 的任务文件位于 `legged_lab/envs/unitree/g1_*_{env,cfg}.py`，
机器人共用配置位于 `legged_lab/envs/unitree/g1_soccer_cfg.py`。
没有实现 WB-UAN，也没有加入讨论中的同脚连续触球奖励。

## 安装和启动

在已经安装 Isaac Lab **2.3.2** / Isaac Sim **5.1.0** 的 conda 环境中：

```bash
conda activate isaaclab
git clone --single-branch --branch zzx/JOGA https://github.com/Soccer-BFM/JOGA_reproduction.git g1-joga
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
原模型逐字节保留，29 关节足球副本将双脚的四点支撑碰撞体替换成足部网格凸包；
当前运行的 `g1_31dof_joga.urdf` 在该副本上连接作者公开的颈部运动链与惯性参数，省略颈部/摄像头外观网格。
详见 [资产说明](legged_lab/assets/unitree_g1/README.md)。
执行器力矩/速度上限来自所选 URDF，PD 增益及 armature 是尚未辨识的仿真起点。
默认根高度 0.80 m，初始姿态的静态正运动学计算给出脚底约 2.17 cm 的生成间隙。

完整足部凸包需要排除与同侧小腿支架的虚假自碰撞。当前已按作者模型恢复六对
物理碰撞排除，列表见 `robot_spec.py::SELF_COLLISION_EXCLUDED_BODY_PAIRS`，在环境克隆前写入。
此前未包含这些排除的配置训练出的策略，需要在修正后重新评估，建议新开训练运行。

若要区分资产接触异常与旧策略的脚尖支撑，可以先执行不加载 checkpoint 的检查：

```bash
python legged_lab/scripts/smoke_soccer.py --task g1_soccer_dribble --num_envs 1 --steps 250 --default_pose
```

此模式使用平地、关闭噪声和域随机化，并用 PD 保持默认关节角。
每秒输出根高度、左右脚坐标系原点高度、脚部 pitch、脚地接触力及自动重置次数。
脚坐标系原点高度不等于脚底离地间隙；最终 PASS 仅表示接口/有限值与接触检查通过，
不能代替默认姿态的稳定性或动态技能验证。无图形界面时加 `--headless`。

## JOGA 几何相机与主动视觉

相机参数不再使用 G1 原装 D435 或 T2。来源是作者的
[颈部训练模型](https://github.com/mfpeticco/joga-neck/tree/8a3a47d82d0054b9400f6183380930ab24d597fe/dynamixel/urdf)
和[官方演示技能配置](https://joga.csail.mit.edu/demo/assets/skills.json?v=4)。
论文正文介绍了标定方法，但没有列出完整内参数值；这里使用作者公开的数值，并记录来源 SHA256。

| 参数 | 当前值与来源 |
| --- | --- |
| 相机型号背景 | 论文 Luxonis OAK-1 W；仿真不加载设备或渲染传感器 |
| 检测图像 | 416 × 416，已整流、letterbox 的检测流 |
| fx / fy | 249.496 / 249.371 px |
| cx / cy | 206.358 / 206.038 px |
| 按图像边界计算的水平/垂直视场 | 约 79.633° / 79.661°，不等于原始广角镜头 FOV |
| 坐标轴 | 论文约定：+X 前、+Y 左、+Z 上 |
| 相机父刚体 | `neck_tilt_link`，固定 camera frame 合并后的等价变换 |
| 相对父刚体位置 | (-0.00883897264, 0.0487498674, -0.0144588247) m |
| 颈部安装 | 作者发布模型中的校准 mount，非旧版 D435 安装位姿 |
| 观测更新 | 50 Hz；保持策略和附录的 20 ms 周期 |
| 视觉延迟 | 表 VI 的 {0,1,2} 策略步，即 0/20/40 ms；每环境启动时采样并跨 reset 保持 |

每步先由仿真关节状态得到颈部末端世界位姿，再变换真实球位置到相机系。
按针孔内参投影球的轮廓框，检查与检测图像边界是否相交；球部分进入视野时也可见。
不需要采集图像、创建 Camera prim 或运行目标检测器。不可见时保持上次位置，并输出可见标志。
与官方演示一致，当前采用矩形图像边界；设备整流后的曲线遮罩没有公开，不能声称复现了该遮罩。

本阶段尚未加入 PAM，使用几何真值与视野门限，不再套用 T2 的角噪声、距离漏检或身体遮挡启发式。
`dr` 模式仍有本体噪声、物理随机化和上述视觉延迟；`ideal` 不加入视觉延迟，但仍保留几何视野门限。
这属于技能/主动视觉的仿真阶段，不能据此声称完整复现论文 PAM 的感知误差分布或最终成绩。

颈部采用论文 D.2 与作者公开配置的 Kp/Kd、armature，以及 10 ms 指令延迟；
两个关节范围来自作者 URDF。盘带/传球/射门默认 yaw=0、pitch=1.0 rad，接球默认 pitch=0.38 rad，
与作者公开演示中的标称姿态一致。摄像头的壳体不渲染，颈部质量和惯性保留以支持实际动力学控制。

## PAM 状态

保留现有 T2 PAM 工具，但 **G1 不接受 `--perception_mode pam` 或 T2 PAM checkpoint**，
会在创建仿真之前给出明确错误。
现在已有两自由度颈部，但相机坐标轴/关节布局与现有 T2 PAM 不同，也没有论文拟合权重。
纯仿真几何观测可以直接训练技能，不要求为此采集真机数据；若以后复现 PAM，需要另行提供兼容的模型/数据，
不能用随机网络或 T2 模型伪装成论文的感知误差分布。

完整进度及本地检查结果记录于 [JOGA_PROGRESS.md](JOGA_PROGRESS.md)。
