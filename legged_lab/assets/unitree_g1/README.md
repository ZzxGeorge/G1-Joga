# Unitree G1 29 DoF rev 1.0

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

有原始 `unitree_ros/` 时可以重新生成并检查已有文件是否一致：

```bash
python legged_lab/scripts/prepare_g1_asset.py
```

发布分支包含完整的运行资产，不需要另外克隆 `unitree_ros/`。

## 执行器与安装假设

- 控制 29 个活动关节，不添加颈部关节；动作顺序显式写在 `robot_spec.py` 中。
- 力矩和速度上限逐组对齐本版本 URDF：不能用其他 G1 型号或新电机表替代。
- PD 增益、armature、默认姿态及零指令延迟为仿真起点，尚未做硬件辨识。
- `G1SoccerPDActuator` 直接基于 Isaac Lab `DelayedPDActuator`，采用 Joga 附录 B.2
  的目标角与力矩—速度限幅，不使用 Booster 电机配置。
- 固定关节合并后，头部和 logo 的碰撞归入 `torso_link`，骨盆外壳归入 `pelvis`。
  相机使用 `torso_link` 上的等价安装变换，不查找会被合并的 `d435_link` 刚体。

API 对照版本为 [Isaac Lab v2.3.2 的 URDF 配置](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/sim/converters/urdf_converter_cfg.py)
及 [DelayedPDActuator 实现](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/actuators/actuator_pd.py)。
