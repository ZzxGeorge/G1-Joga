# Unitree G1 rev 1.0 + JOGA 31 关节仿真模型

来源：用户仓库中的 `unitree_ros/robots/g1_description/g1_29dof_rev_1_0.urdf`，
对应嵌套仓库提交 `9f64f72886f224f1b9fb040aac9fa80c68864c99`。
上游为 [Unitree Robotics / unitree_ros](https://github.com/unitreerobotics/unitree_ros)。
原始 URDF SHA256：`c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8`。

本目录包含原始 URDF、所需的 35 个原始网格，以及上游 BSD-3-Clause `LICENSE`。
`asset_manifest.json` 记录这些资产及足球训练副本的 SHA256。

## 足球碰撞几何适配

原始 URDF 的每只脚只有四个半径 5 mm 的脚底球形碰撞体，用于足底支撑，
没有覆盖脚面的完整碰撞体。直接用于足球任务会遗漏脚面与球的接触。

`g1_29dof_rev_1_0_soccer.urdf` 只修改左右 `ankle_roll_link` 的碰撞几何：
用对应的原始足部 visual 网格替代四个脚底小球，导入时采用凸包。
其余关节、惯量、质量、限位、visual 和传感器安装变换均与原模型一致。
原始 `g1_29dof_rev_1_0.urdf` 保持逐字节不变。
这项适配提供脚面碰撞，尚未经过真实脚球接触标定。

完整脚掌凸包会与小腿上的连杆支架凸包交叠，不能依赖父子刚体的默认碰撞过滤：
两者之间还隔着 `ankle_pitch_link`。运行时通过 `g1.py::spawn_g1_soccer`
在资产生成阶段写入 `UsdPhysics.FilteredPairsAPI`，早于环境克隆及 PhysX 复制。
`robot_spec.py::SELF_COLLISION_EXCLUDED_BODY_PAIRS` 对齐作者固定版本
[`g1_joga_neck.xml` 的 contact/exclude](https://github.com/mfpeticco/joga-neck/blob/8a3a47d82d0054b9400f6183380930ab24d597fe/dynamixel/urdf/g1/g1_joga_neck.xml)：
左右肘—腕 pitch、骨盆—左右髋 roll、左右膝部—同侧脚掌，共六对。
其他自碰撞及脚球、脚地碰撞继续保留；这不是接触传感器读数过滤。
过滤在每次生成场景时写入，不需要删除已有 URDF 转换缓存。

原始模型已经保存在本目录，可以直接重新生成并检查已有文件是否一致：

```bash
python legged_lab/scripts/prepare_g1_asset.py
```

默认使用本目录中的原始 URDF、网格及 LICENSE，保留导入时的上游提交信息。
不需要根目录的 `unitree_ros/`；该导入用目录已移除。

## 执行器与安装假设

- 当前控制 G1 本体 29 个关节及 JOGA 定制颈部 2 个关节；动作顺序显式写在 `robot_spec.py` 中。
- 力矩和速度上限逐组对齐本版本 URDF：不能用其他 G1 型号或新电机表替代。
- 本体 PD 增益、armature、默认姿态及零指令延迟仍为工程起点。颈部使用论文/作者公开的拟合参数及 10 ms 延迟。
- `G1SoccerPDActuator` 直接基于 Isaac Lab `DelayedPDActuator`，采用 Joga 附录 B.2
  的目标角与力矩—速度限幅，不使用 Booster 电机配置。
- 固定关节合并后，头部和 logo 的碰撞归入 `torso_link`，骨盆外壳归入 `pelvis`。
  原装 D435 不用于足球观测。JOGA 相机相对于 `neck_tilt_link`，使用作者 camera_joint 的固定变换。

## JOGA 主动视觉模型

运行资产改为 `g1_31dof_joga.urdf`。通过 `python legged_lab/scripts/prepare_g1_joga_asset.py`
在既有 29 关节足球副本上添加作者颈部的运动学、质量和惯性，保留本体和足部配置。
`joga_model_manifest.json` 记录生成模型与输入数据 SHA256。
这里不创建渲染相机，也不添加颈部/摄像头的外观网格；相机仅作为末端刚体上的坐标变换参与计算。

颈部来源为 Martin Peticco / JOGA 作者公开的
[`mfpeticco/joga-neck`](https://github.com/mfpeticco/joga-neck)，固定提交
`8a3a47d82d0054b9400f6183380930ab24d597fe`。
`joga_neck/joga_neck_kinematics.urdf` 从其 DYNAMIXEL URDF 派生：省略 visual 与 MuJoCo 专用设置，
保留全部关节、惯性和相机变换。该部分按 **CC BY 4.0** 署名，完整许可见 `joga_neck/LICENSE`；
Unitree 本体继续保留原 BSD-3-Clause 许可。
相机内参取自 [JOGA 官方演示](https://joga.csail.mit.edu/demo/assets/skills.json?v=4)，
参考文件 `joga_reference.json` 记录来源、版本、SHA256 及颈部标称姿态。

API 对照版本为 [Isaac Lab v2.3.2 的 URDF 配置](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/sim/converters/urdf_converter_cfg.py)
及 [DelayedPDActuator 实现](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/actuators/actuator_pd.py)。
