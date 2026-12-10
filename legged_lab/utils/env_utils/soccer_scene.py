"""足球基础场景：配置指定的机器人、足球、地形与接触传感器。"""

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from pxr import Usd, UsdPhysics

from legged_lab.utils.contact_filters import self_contact_filter_patterns


class SoccerSceneCfg(InteractiveSceneCfg):
    def __init__(self, cfg):
        super().__init__(num_envs=cfg.scene.num_envs, env_spacing=cfg.scene.env_spacing)
        # Motor limits/gains come from the selected robot, never from the other platform.
        self.robot = cfg.scene.robot.replace(prim_path="{ENV_REGEX_NS}/Robot")
        if cfg.robot.soccer_actuator_class is not None:
            for actuator in self.robot.actuators.values():
                actuator.class_type = cfg.robot.soccer_actuator_class
        self.terrain = terrain_gen.TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type=cfg.scene.terrain_type,
            collision_group=-1,
            terrain_generator=(
                cfg.scene.terrain_generator.replace(seed=cfg.scene.seed)
                if cfg.scene.terrain_generator is not None
                else None
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.6,
                dynamic_friction=0.6,
                restitution=0.0,
                friction_combine_mode="min",
                restitution_combine_mode="max",
            ),
        )
        self.ball = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Ball",
            spawn=sim_utils.SphereCfg(
                radius=cfg.ball.radius_m,
                activate_contact_sensors=True,
                mass_props=sim_utils.MassPropertiesCfg(mass=cfg.ball.mass_kg),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    angular_damping=cfg.ball.angular_damping,
                    linear_damping=0.0,
                    max_depenetration_velocity=1.0,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.75,
                    dynamic_friction=0.75,
                    restitution=cfg.ball.restitution,
                    friction_combine_mode="min",
                    restitution_combine_mode="max",
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.9, 0.9)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.0, cfg.ball.radius_m + cfg.ball.spawn_clearance_m)),
        )
        self.contact_sensor = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*",
            history_length=4,
            track_air_time=True,
            update_period=cfg.sim.dt,
        )
        # One ball body -> explicit robot-body filters, supported by PhysX.
        self.ball_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Ball",
            history_length=4,
            update_period=cfg.sim.dt,
            filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/{name}" for name in cfg.robot.collision_body_names],
        )
        for side, foot_name in zip(("left", "right"), cfg.robot.foot_body_names):
            setattr(
                self,
                f"{side}_ground_contact",
                ContactSensorCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Robot/{foot_name}",
                    # Actual collision prims are resolved after scene spawning, before physics starts.
                    filter_prim_paths_expr=[],
                    history_length=4,
                    update_period=cfg.sim.dt,
                ),
            )
        if cfg.robot.self_contact_sensors:
            for i, body in enumerate(cfg.robot.collision_body_names):
                setattr(
                    self,
                    f"self_contact_{i}",
                    ContactSensorCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Robot/{body}",
                        # Explicit rigid-body targets are resolved before the sensor initializes.
                        filter_prim_paths_expr=[],
                        history_length=4,
                        update_period=cfg.sim.dt,
                    ),
                )
        self.light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))


def configure_soccer_contact_filters(scene, robot_cfg):
    """Resolve real USD bodies/colliders before sim.reset() initializes contact views.

    Filtering a robot wildcard matches multiple targets per environment. Filtering
    the terrain Xform instead of its collision Mesh does not report GPU contacts.
    Discover actual spawned geometry so fixed-joint merging does not leave stale paths.
    """
    env_path = scene.env_prim_paths[0]
    robot_root = scene.stage.GetPrimAtPath(env_path + "/Robot")
    terrain_root = scene.stage.GetPrimAtPath("/World/ground")
    if not robot_root.IsValid() or not terrain_root.IsValid():
        raise RuntimeError("Spawn the soccer robot and terrain before configuring contact filters.")
    # Links without colliders are not valid contact-filter targets.
    body_paths = set()
    for prim in Usd.PrimRange(robot_root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        owner = prim
        while owner.IsValid() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if owner.IsValid() and str(owner.GetPath()).startswith(env_path + "/Robot/"):
            body_paths.add(str(owner.GetPath()))
    ground_paths = [
        str(prim.GetPath())
        for prim in Usd.PrimRange(terrain_root, Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.CollisionAPI)
        and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
    ]
    if not ground_paths:
        raise RuntimeError("No terrain collision prim was found for soccer foot-ground sensing.")
    for side in ("left", "right"):
        sensor = scene.sensors[f"{side}_ground_contact"]
        if sensor.is_initialized:
            raise RuntimeError("Configure contact filters before starting physics.")
        sensor.cfg.filter_prim_paths_expr = ground_paths.copy()
    if robot_cfg.self_contact_sensors:
        for i, body in enumerate(robot_cfg.collision_body_names):
            sensor = scene.sensors[f"self_contact_{i}"]
            if sensor.is_initialized:
                raise RuntimeError("Configure contact filters before starting physics.")
            sensor.cfg.filter_prim_paths_expr = self_contact_filter_patterns(
                sorted(body_paths), env_path + "/Robot/" + body, env_path, scene.env_regex_ns
            )
    print(
        f"[INFO] Soccer contact filters: {len(body_paths)} robot bodies; terrain colliders: {ground_paths}", flush=True
    )
