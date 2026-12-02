# -*- coding: utf-8 -*-
"""Gymnasium environment for the push-cube task (mocap + weld driven).

Standard Env interface on top of `assets/scenes/push_cube.xml`:

- **Observation** (controlled by ``obs_mode``):
  - ``obs_mode="both"`` (default, backward compatible): a ``spaces.Dict`` with
    - `image`: Box(224, 224, 3) uint8, fixed `top_cam` RGB view
    - `state`: Box(13,) float32 -- arm joint angles (7) + cube pos (3) + target pos (3)
  - ``obs_mode="image"``: only the RGB image (Box(224, 224, 3) uint8)
  - ``obs_mode="state"``: only the low-dimensional state (Box(13,) float32)
- **Action**: Box(4,) -- `[dx, dy, dz, gripper]` per-step increments.
  `a[:3]` is the EE Cartesian increment, bounded to +/- 0.02 m per axis so
  exploration stays meaningful; `a[3]` is the binary gripper flag in [0, 1]
  (reserved, kept closed for pushing). No joint torques are touched.
- **Reward** (dense guidance + sparse final):
  - dense 1: distance-reduction shaping  `-(dist_t - dist_{t-1}) * K_DIST`
  - dense 2: EE-to-cube proximity        `-||ee - cube|| * K_EE`  (weak guidance)
  - time penalty                          `-0.01` per step
  - sparse:  cube centre within 0.03 m of target  -> `+10`, episode success
- **Termination**: success (cube on target) or failure (cube fell off the table).
- **Truncation**: `max_episode_steps` (default 50).
- **Rendering**: `render_mode="rgb_array"` returns the RGB frame from
  ``render_camera`` (default `top_cam`); `render_mode="human"` uses the
  `global_cam` third-person view and displays via PIL when a display is
  available (headless-safe: returns None and warns otherwise).

Example::
    env = PushCubeEnv()
    obs, info = env.reset(seed=0)
    obs, r, term, trunc, info = env.step(env.action_space.sample())

    # low-dimensional ablation
    env = PushCubeEnv(obs_mode="state")
    obs, info = env.reset(seed=0)       # obs is a (13,) float32 array
"""

import os

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

try:  # package import (pushcube_envs / envs)
    from .offscreen_render import PRESETS, OffscreenRenderer
except ImportError:  # direct import from scripts/ that put envs/ on sys.path
    from offscreen_render import PRESETS, OffscreenRenderer

DEFAULT_XML = os.path.join(
    os.path.dirname(__file__), "..", "assets", "scenes", "push_cube.xml"
)

# mocap (EE target) home pose == hand pose at the all-zero home keyframe
HOME_POS = np.array([0.088, 0.0, 0.926])
HOME_QUAT = np.array([0.0, 0.92388, 0.382683, 0.0])
# reachable workspace clamp for the mocap target (keeps the arm clear of the table)
MOCAP_LOW = np.array([0.10, -0.25, 0.82])
MOCAP_HIGH = np.array([0.85, 0.25, 1.15])

# ---- task geometry ----------------------------------------------------------
TARGET_XY = np.array([0.82, -0.12])  # red disc centre (on the table)
TABLE_TOP_Z = 0.75  # tabletop surface height
TABLE_X_RANGE = (0.45, 1.25)  # table top half-extents (from scene xml)
TABLE_Y_RANGE = (-0.30, 0.30)
FALL_MARGIN = 0.03  # cube centre below tabletop - margin => fell

# ---- reward / episode config ------------------------------------------------
SUCCESS_RADIUS = 0.03  # sparse success: cube centre within 3 cm of target
SUCCESS_BONUS = 10.0  # sparse reward on success (episode terminates)
FAIL_PENALTY = -1.0  # reward on failure termination (cube off the table)
K_DIST = 10.0  # dense shaping coefficient on distance reduction
K_EE = 0.1  # weak guidance: EE-to-cube proximity coefficient
TIME_PENALTY = 0.01  # per-step time penalty

IMG_SIZE = 224

STATE_LOW = np.array(
    [-3.0] * 7 + [0.3, -0.4, 0.70] + [0.3, -0.4, 0.70], dtype=np.float32
)
STATE_HIGH = np.array([3.0] * 7 + [1.3, 0.4, 0.90] + [1.3, 0.4, 0.90], dtype=np.float32)

# Action bounds: +/- 2 cm Cartesian EE increment, binary gripper flag in [0, 1].
ACTION_LOW = np.array([-0.02, -0.02, -0.02, 0.0], dtype=np.float32)
ACTION_HIGH = np.array([0.02, 0.02, 0.02, 1.0], dtype=np.float32)

OBS_MODES = ("both", "image", "state", "rgb")
RENDER_MODES = (None, "rgb_array", "human")


class PushCubeEnv(gym.Env):
    """Push the 0.1kg cube from its start position onto the red target disc."""

    metadata = {
        "render_modes": ["rgb_array", "human"],
        "render_fps": 50,
    }

    def __init__(
        self,
        xml_path=DEFAULT_XML,
        frame_skip=10,
        image_obs=True,
        max_episode_steps=50,
        render_mode=None,
        obs_mode=None,
        render_camera=None,
        randomize_start=False,
        start_xy_range=0.03,
        rgb_preset="train",
        scene_override=False,
    ):
        super().__init__()
        # ``obs_mode`` is the new canonical switch.  Fall back to the legacy
        # ``image_obs`` flag when unset so all existing callers keep working.
        if obs_mode is None:
            obs_mode = "both" if image_obs else "state"
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
        if render_mode not in RENDER_MODES:
            raise ValueError(
                f"render_mode must be one of {RENDER_MODES}, got {render_mode!r}"
            )

        self.xml_path = os.path.abspath(xml_path)
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.obs_mode = obs_mode
        self.image_obs = bool(image_obs)  # legacy alias, kept for compatibility
        self.render_mode = render_mode
        self.render_camera = render_camera
        self.randomize_start = bool(randomize_start)
        self.start_xy_range = float(start_xy_range)
        self.rgb_preset = rgb_preset if rgb_preset in PRESETS else "train"
        self._cube_start_xy = np.array([0.62, -0.12], dtype=np.float64)
        # Generalisation scene injection. Disabled by default so every existing
        # caller keeps exactly the same behaviour as before.
        self.scene_override = bool(scene_override)
        self.target_xy = np.array(TARGET_XY, dtype=np.float64)
        self._scene_meta = None

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        self._home_key = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "push_home"
        )
        self._cube_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "cube"
        )
        self._hand_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "hand"
        )
        self._prev_dist = None
        self._steps = 0
        self._rendered_once = False

        # A renderer is needed for image/both observations or for any render_mode.
        self._renderer = None
        need_renderer = self.obs_mode in ("both", "image") or render_mode is not None
        if need_renderer:
            try:
                self._renderer = mujoco.Renderer(
                    self.model, height=IMG_SIZE, width=IMG_SIZE
                )
            except Exception as e:  # headless without EGL etc.
                import warnings

                warnings.warn(
                    f"offscreen renderer unavailable ({e}); "
                    f"image observations will be zeros"
                )

        self._offscreen = None
        if self.obs_mode == "rgb" or render_mode is not None:
            try:
                self._offscreen = OffscreenRenderer(
                    self.model, self.data, self._cube_body, self._hand_body
                )
            except Exception as e:
                import warnings

                warnings.warn(
                    f"offscreen renderer unavailable ({e}); "
                    f"rgb observations will be zeros"
                )
        self._rgb_cache = None

        # spaces --------------------------------------------------------------
        self.action_space = spaces.Box(
            low=ACTION_LOW, high=ACTION_HIGH, dtype=np.float32
        )
        self.observation_space = self._make_observation_space()

    def _make_observation_space(self):
        image_space = (
            spaces.Box(low=0, high=255, shape=(IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            if self._renderer
            else spaces.Box(low=0, high=0, shape=(1,), dtype=np.uint8)
        )
        state_space = spaces.Box(low=STATE_LOW, high=STATE_HIGH, dtype=np.float32)
        if self.obs_mode == "rgb":
            h, w, gray = PRESETS[self.rgb_preset]
            ch = 1 if gray else 3
            return spaces.Box(low=0.0, high=1.0, shape=(ch, h, w), dtype=np.float32)
        if self.obs_mode == "image":
            return image_space
        if self.obs_mode == "state":
            return state_space
        return spaces.Dict({"image": image_space, "state": state_space})

    # ------------------------------------------------------------------ helpers
    def _get_image(self, camera=None):
        if self._renderer is None:
            return np.zeros((1,), dtype=np.uint8)
        self._renderer.update_scene(self.data, camera=camera or "top_cam")
        return self._renderer.render()  # uint8 RGB, (224, 224, 3)

    def _get_state(self):
        return np.concatenate(
            [
                self.data.qpos[:7].copy(),  # arm joint angles
                self.data.xpos[self._cube_body].copy(),  # cube position
                np.array(
                    [self.target_xy[0], self.target_xy[1], 0.752]
                ),  # target position
            ]
        ).astype(np.float32)

    def _get_rgb(self):
        if self._rgb_cache is None:
            if self._offscreen is None:
                h, w, gray = PRESETS[self.rgb_preset]
                ch = 1 if gray else 3
                self._rgb_cache = np.zeros((ch, h, w), dtype=np.float32)
            else:
                self._rgb_cache = self._offscreen.get_rgb_image(preset=self.rgb_preset)
        return self._rgb_cache

    def get_rgb_image(self, preset=None, camera="top_cam", chw=True, normalize=True):
        """Offscreen capture: 'train' (84x84 gray) / 'demo' (224x224 RGB).
        Returns CHW float32 [0,1] (SB3 CNN convention) by default."""
        if self._offscreen is None:
            raise RuntimeError("offscreen renderer unavailable in this env")
        return self._offscreen.get_rgb_image(
            preset=preset or self.rgb_preset,
            camera=camera,
            chw=chw,
            normalize=normalize,
        )

    def _get_obs(self):
        if self.obs_mode == "rgb":
            return self._get_rgb()
        if self.obs_mode == "image":
            return self._get_image()
        if self.obs_mode == "state":
            return self._get_state()
        return {"image": self._get_image(), "state": self._get_state()}

    def _cube_target_dist(self):
        c = self.data.xpos[self._cube_body]
        return float(np.linalg.norm(c[:2] - self.target_xy))

    def _ee_cube_dist(self):
        ee = self.data.xpos[self._hand_body]
        c = self.data.xpos[self._cube_body]
        return float(np.linalg.norm(ee - c))

    def _cube_fell_off(self):
        """Cube fell off the table: below tabletop level or outside its bounds."""
        c = self.data.xpos[self._cube_body]
        if c[2] < TABLE_TOP_Z - FALL_MARGIN:
            return True
        if not (
            TABLE_X_RANGE[0] - FALL_MARGIN <= c[0] <= TABLE_X_RANGE[1] + FALL_MARGIN
            and TABLE_Y_RANGE[0] - FALL_MARGIN <= c[1] <= TABLE_Y_RANGE[1] + FALL_MARGIN
        ):
            return True
        return False

    def _compute_reward(self):
        """Dense guidance + sparse final reward.

        Returns (reward, components_dict, terminated).
        Pure function of the current MuJoCo state + `self._prev_dist`, so it can
        be unit-tested by injecting states directly.
        """
        dist = self._cube_target_dist()
        ee_d = self._ee_cube_dist()

        success = dist < SUCCESS_RADIUS
        fell = self._cube_fell_off()

        # dense 1: distance-reduction shaping (potential difference)
        if self._prev_dist is not None:
            r_shaping = -K_DIST * (dist - self._prev_dist)
        else:
            r_shaping = 0.0
        # dense 2: weak EE-to-cube proximity guidance
        r_ee = -K_EE * ee_d
        # time penalty
        r_time = -TIME_PENALTY
        # sparse
        r_sparse = SUCCESS_BONUS if success else 0.0
        r_fail = FAIL_PENALTY if fell else 0.0

        reward = r_shaping + r_ee + r_time + r_sparse + r_fail
        comps = {
            "r_shaping": r_shaping,
            "r_ee": r_ee,
            "r_time": r_time,
            "r_sparse": r_sparse,
            "r_fail": r_fail,
            "cube_target_dist": dist,
            "ee_cube_dist": ee_d,
        }
        terminated = bool(success or fell)
        return float(reward), comps, terminated

    # ---------------------------------------------------------- generalisation
    def _apply_scene(self, scene):
        """Apply one shared generalisation-test scene.

        ``scene`` is a plain dict emitted by the common scene generator.  It
        carries ABSOLUTE cube/target XY coordinates plus optional visual
        jitter, so every algorithm consumes byte-identical task geometry.
        Physics (action space, reward, success radius) is never changed.
        """
        cube_xy = np.asarray(
            scene.get("cube_xy", self._cube_start_xy), dtype=np.float64
        )
        target_xy = np.asarray(scene.get("target_xy", TARGET_XY), dtype=np.float64)
        self.target_xy = target_xy.copy()

        # cube initial pose: free joint qpos is [x, y, z, qw, qx, qy, qz]
        qadr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        ]
        cube_z = self.data.qpos[qadr + 2]
        self.data.qpos[qadr : qadr + 3] = [cube_xy[0], cube_xy[1], cube_z]
        self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        # target disc is a visual-only body (contype=0): move it in the model
        tid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self.model.body_pos[tid, 0] = target_xy[0]
        self.model.body_pos[tid, 1] = target_xy[1]

        # lighting / surface colour jitter (visual observations only)
        light = scene.get("light_rgb")
        if light is not None:
            self.model.light_diffuse[0, :3] = np.asarray(light, dtype=np.float64)
        for mat_name, key in (
            ("table_top_mat", "table_rgba"),
            ("cube_mat", "cube_rgba"),
            ("target_mat", "target_rgba"),
        ):
            rgba = scene.get(key)
            if rgba is None:
                continue
            mid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_name)
            if mid >= 0:
                self.model.mat_rgba[mid] = np.asarray(rgba, dtype=np.float64)

        # keep the fast 84x84 proxy renderer geometrically + visually in sync
        if self._offscreen is not None:
            self._offscreen.apply_scene(scene)

        self._scene_meta = {
            "scene_id": int(scene.get("scene_id", -1)),
            "cube_xy": cube_xy.tolist(),
            "target_xy": target_xy.tolist(),
        }

    # ------------------------------------------------------------------ gym API
    def seed(self, seed=None):
        """Explicit seed setter (Gymnasium also accepts ``reset(seed=...)``)."""
        if seed is not None:
            self._np_random, self._np_random_seed = gym.utils.seeding.np_random(seed)
        return [getattr(self, "_np_random_seed", None)]

    def reset(self, *, seed=None, options=None):
        """重置环境并返回初始观测。

        Args:
            seed: 可选随机种子，用于复现初始状态。
            options: 可选配置字典，可指定随机起点。

        Returns:
            tuple: (obs, info)，obs 为 13 维状态或 84x84x3 图像。"""
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key)
        self.data.mocap_pos[0] = HOME_POS
        self.data.mocap_quat[0] = HOME_QUAT
        self.target_xy = np.array(TARGET_XY, dtype=np.float64)
        self._scene_meta = None
        if self.randomize_start:
            dx = self.np_random.uniform(-self.start_xy_range, self.start_xy_range)
            dy = self.np_random.uniform(-self.start_xy_range, self.start_xy_range)
            cq = self._cube_start_xy + np.array([dx, dy])
            qadr = self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
            ]
            cube_z = self.data.qpos[qadr + 2]
            self.data.qpos[qadr : qadr + 3] = [cq[0], cq[1], cube_z]
            self.data.qpos[qadr + 3 : qadr + 7] = [1, 0, 0, 0]
        if self.scene_override and options and "scene" in options:
            self._apply_scene(options["scene"])
        mujoco.mj_forward(self.model, self.data)
        self._rgb_cache = None
        self._steps = 0
        self._prev_dist = self._cube_target_dist()
        obs = self._get_obs()
        info = {
            "cube_target_dist": self._prev_dist,
            "success": False,
            "fell_off": False,
            "cube_start_xy": self.data.xpos[self._cube_body][:2].copy(),
            "target_xy": self.target_xy.copy(),
            "scene_id": (self._scene_meta or {}).get("scene_id", -1),
        }
        return obs, info

    def step(self, action):
        """执行一步动作并推进物理仿真。

        Args:
            action: 4 维动作 [dx, dy, dz, gripper]。

        Returns:
            tuple: (obs, reward, terminated, truncated, info)。"""
        action = np.clip(
            np.asarray(action, dtype=np.float64),
            self.action_space.low,
            self.action_space.high,
        )
        # per-step EE increment on the mocap target (weld constraint does the rest)
        target = self.data.mocap_pos[0] + action[:3]
        self.data.mocap_pos[0] = np.clip(target, MOCAP_LOW, MOCAP_HIGH)
        # action[3] = binary gripper flag 0..1: interface reserved, kept closed

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._steps += 1

        reward, comps, terminated = self._compute_reward()
        self._prev_dist = comps["cube_target_dist"]
        self._rgb_cache = None
        truncated = bool(self._steps >= self.max_episode_steps and not terminated)
        success = comps["cube_target_dist"] < SUCCESS_RADIUS
        info = dict(comps)
        info.update(
            {
                "success": success,
                "fell_off": self._cube_fell_off(),
                "is_success": success,
                "ee_target_pos": self.data.mocap_pos[0].copy(),
                "cube_pos": self.data.xpos[self._cube_body].copy(),
                "steps": self._steps,
            }
        )
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        """Render according to ``render_mode``.

        - rgb_array: RGB ndarray (224, 224, 3) from ``render_camera``/top_cam.
        - human: third-person global_cam shown via PIL when a display exists;
          on headless servers this is a safe no-op (returns None).
        """
        if self.render_mode is None:
            return None
        if self.render_mode == "rgb_array":
            return self._get_image(self.render_camera)
        # human mode: prefer the third-person camera
        cam = self.render_camera or "global_cam"
        img = self._get_image(cam)
        if self._renderer is None or img.ndim != 3:
            gym.logger.warn(
                "human rendering unavailable (no renderer); "
                'set render_mode="rgb_array" on headless hosts'
            )
            return None
        try:
            from PIL import Image

            Image.fromarray(img).show()
        except Exception as e:
            if not self._rendered_once:
                gym.logger.warn(
                    f"human display unavailable ({e}); "
                    f'use render_mode="rgb_array" headlessly'
                )
        self._rendered_once = True
        return None

    def close(self):
        """释放离屏渲染器与 MuJoCo 仿真资源，可重复调用。"""
        if self._offscreen is not None:
            self._offscreen.close()
            self._offscreen = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
