# -*- coding: utf-8 -*-
"""PushCube 环境的最小契约测试：重置、步进、观测维度。"""

import numpy as np

from pushcube_envs.push_cube_env import PushCubeEnv


def test_state_reset_and_step():
    """状态观测为 13 维，step 返回 Gymnasium 五元组。"""
    env = PushCubeEnv(obs_mode="state", render_mode=None)
    try:
        obs, info = env.reset(seed=7)
        assert np.asarray(obs).shape == (13,)
        assert isinstance(info, dict)
        assert "success" in info

        next_obs, reward, terminated, truncated, step_info = env.step(
            np.zeros(4, dtype=np.float32)
        )
        assert np.asarray(next_obs).shape == (13,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(step_info, dict)
    finally:
        env.close()


def test_image_observation_shape():
    """图像观测为三维 HWC 张量，通道数为 3。"""
    env = PushCubeEnv(obs_mode="image", render_mode=None)
    try:
        obs, _ = env.reset(seed=11)
        arr = np.asarray(obs)
        assert arr.ndim == 3
        assert arr.shape[-1] == 3
    finally:
        env.close()
