"""
Usage:
python expert_recovery.py -n 2 -o eval/expert_recovery
"""

import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import os
import pathlib
import click
import hydra
import torch
import dill
import wandb
import json

import random

import h5py
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils

import numpy as np

import collections

import copy
from datetime import datetime

import ipdb

# Demo: 0.032 and 0.07
SIDE_OFFSET = 0.04
HANDLE_OFFSET = 0.08

# Fix imports by adding root directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
from diffusion_policy.gym_util.sync_vector_env import SyncVectorEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
from diffusion_policy.gym_util.gif_recording_wrapper import GIFRecordingWrapper
from diffusion_policy.gym_util.debug_gif_recording_wrapper import DebugGIFRecordingWrapper
from diffusion_policy.real_world.gif_recorder import GIFRecorder
from diffusion_policy.gym_util.debug_gif_recorder import DebugGIFRecorder
from diffusion_policy.model.common.rotation_transformer import RotationTransformer

from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper

from scipy.spatial.transform import Rotation as R

from diffusion_policy.env_runner.robomimic_lowdim_runner import create_env as robomimic_lowdim_create_env

# Import exact classes from expert_demo.py
from expert.expert_demo import NoiseInjector, SquareSideScriptedPolicy

from custom_tasks.patch_square_environment import *  # noqa: F401,F403

def create_env():
    # create a single environment using the same approach as expert_demo.py
    env_meta = {'env_name': 'NutAssemblySquare', 'type': 1, 'env_kwargs': {'has_renderer': True, 'has_offscreen_renderer': True, 'ignore_done': True, 'use_object_obs': True, 'use_camera_obs': False, 'control_freq': 20, 'controller_configs': {'type': 'OSC_POSE', 'input_max': 1, 'input_min': -1, 'output_max': [0.05, 0.05, 0.05, 0.5, 0.5, 0.5], 'output_min': [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5], 'kp': 150, 'damping': 1, 'impedance_mode': 'fixed', 'kp_limits': [0, 300], 'damping_limits': [0, 10], 'position_limits': None, 'orientation_limits': None, 'uncouple_pos_ori': True, 'control_delta': False, 'interpolation': None, 'ramp_ratio': 0.0059}, 'robots': ['Panda'], 'camera_depths': False, 'camera_heights': 84, 'camera_widths': 84, 'reward_shaping': False}}
    obs_keys = ['object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos']

    env = robomimic_lowdim_create_env(env_meta, obs_keys)
    env = MultiStepWrapper(
            DebugGIFRecordingWrapper(
                RobomimicLowdimWrapper(
                    env=env,
                    obs_keys=obs_keys,
                ),
                gif_recorder=DebugGIFRecorder(),
            ),
            n_obs_steps=1,
            n_action_steps=1,
        )

    return env

class RecoverySquareSideScriptedPolicy(SquareSideScriptedPolicy):
    """Enhanced version of SquareSideScriptedPolicy with same-episode recovery."""
    
    def __init__(self, env, enable_modes=True, enable_noise=True, **kwargs):
        # Add recovery-specific attributes first
        self._attempt_count = 0
        self._max_attempts = 5
        self._in_recovery = False
        self._should_break = False
        self._failed_strategies = set()  # Track failed grasp strategies
        
        # Initialize with same parameters as original
        super().__init__(env, enable_modes=enable_modes, enable_noise=enable_noise, **kwargs)

    def reset(self):
        """Reset for new episode - use our own trajectory generation for first attempt."""
        self._attempt_count = 0
        
        # Get cube placement side to ensure first attempt fails
        self._cube_placement_side = None
        try:
            # Try to get cube placement side from environment
            if hasattr(self.env, 'env') and hasattr(self.env.env, 'env') and hasattr(self.env.env.env, 'env'):
                base_env = self.env.env.env.env.env
                if hasattr(base_env, 'get_cube_placement_side'):
                    self._cube_placement_side = base_env.get_cube_placement_side()
                    print(f"🎯 CUBE PLACEMENT: Cube placed on '{self._cube_placement_side}' side - will force this strategy for first attempt")
        except Exception as e:
            print(f"⚠️ Could not get cube placement side: {e}")
        
        # Use our own trajectory generation for first attempt instead of parent's
        self.generate_initial_trajectory()
        
        # Store the current strategy
        if hasattr(self, '_current_grasp_location'):
            self._current_strategy = self._current_grasp_location
        elif hasattr(self, 'grasp_location'):
            self._current_strategy = self.grasp_location
        
        # Store the initial gripper position for recovery
        initial_obs = self.env.env.env.env.get_observation()
        self.initial_gripper_pos = initial_obs['robot0_eef_pos'].copy()
        self.initial_gripper_quat = initial_obs['robot0_eef_quat'].copy()
        self.initial_gripper_rot = R.from_quat(self.initial_gripper_quat).as_euler('xyz')[2]
    
    def generate_initial_trajectory(self):
        """Generate trajectory for first attempt with forced cube placement side strategy."""
        # Copy parent's generate_trajectory logic but with strategy override
        self.nut_pos = self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.obj_body_id['SquareNut']]
        self.nut_ori = self.env.env.env.env.env.sim.data.body_xmat[self.env.env.env.env.env.obj_body_id['SquareNut']].reshape(3, 3)
        quat = R.from_matrix(self.nut_ori).as_quat()
        self.nut_ori = R.from_matrix(self.nut_ori).as_euler('xyz')
        self.nut_rot = self.nut_ori[2]

        # Override strategy selection for first attempt only
        if self._cube_placement_side:
            grasp_location = self._cube_placement_side
            print(f"🎯 FORCING STRATEGY: Using '{grasp_location}' (cube side) for first attempt")
        else:
            # Use parent's normal strategy selection
            if self.enable_modes:
                grasp_location = random.choice(['handle', 'right', 'left'])
            else:
                grasp_location = 'handle'

        # Store grasp location for video naming
        self._current_grasp_location = grasp_location

        # Calculate grasp rotation
        print(f"Grasping {grasp_location}")

        if -np.pi/2 < self.nut_rot < np.pi/2:
            pick_rot = self.nut_rot
            angle = 0
        elif self.nut_rot > np.pi/2:
            pick_rot = self.nut_rot - np.pi
            angle = np.pi
        else:
            pick_rot = self.nut_rot + np.pi
            angle = np.pi

        # Calculate grasp position
        peg_pos = np.array(self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.peg1_body_id])
        grasp_pos = self.nut_pos.copy()
        grasp_pos[2] -= 0.062

        above_nut_pos = grasp_pos.copy()
        above_nut_pos[2] += .2

        above_peg_pos = peg_pos.copy()
        above_peg_pos[2] += .25

        offset1 = SIDE_OFFSET
        offset2 = HANDLE_OFFSET

        if grasp_location == 'handle':
            above_peg_pos[1] += offset2
            grasp_pos[1] += offset2 * np.sin(self.nut_rot)
            grasp_pos[0] += offset2 * np.cos(self.nut_rot)
        elif grasp_location == 'left':
            grasp_pos[1] -= offset1 * np.cos(pick_rot)
            grasp_pos[0] += offset1 * np.sin(pick_rot)
        elif grasp_location == 'right':
            grasp_pos[1] += offset1 * np.cos(pick_rot)
            grasp_pos[0] -= offset1 * np.sin(pick_rot)

        print(f"Grasp position: {grasp_pos}")
        print(f"Above peg position: {above_peg_pos}")
        
        if (grasp_location == 'right' and angle == 0) or (grasp_location == 'left' and angle == np.pi):
            above_peg_pos[0] -= offset1
        elif (grasp_location == 'left' and angle == 0) or (grasp_location == 'right' and angle == np.pi):
            above_peg_pos[0] += offset2

        top_peg_pos = above_peg_pos.copy()
        top_peg_pos[2] -= 0.10

        # Generate trajectories (copy from parent)
        self.trajectory = []
        self.trajectory_segments = []
        
        t = 50
        self.trajectory.append({"t": t, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, 3.14159 / 2 - pick_rot, -1])])})
        self.trajectory_segments.append('approach')
        t += 15

        if self.noise_injector.enabled:
            curved_traj_1 = self.generate_curved_trajectory(above_nut_pos, grasp_pos, np.random.uniform(low=0.25, high=0.75),np.random.uniform(low=0., high=0.1), 30)
            curved_traj_2 = self.generate_curved_trajectory(grasp_pos, above_nut_pos, np.random.uniform(low=0.25, high=0.75),np.random.uniform(low=0.16, high=0.2), 30)
            curved_traj_3 = self.generate_curved_trajectory(above_nut_pos, above_peg_pos, np.random.uniform(low=0.25, high=0.75),np.random.uniform(low=0.33, high=0.4), 45)
            curved_traj_4 = self.generate_curved_trajectory(above_peg_pos, top_peg_pos, np.random.uniform(low=0.25, high=0.75),0.0, 30)
        else:
            curved_traj_1 = self.generate_curved_trajectory(above_nut_pos, grasp_pos, 0.5,0.1, 30)
            curved_traj_2 = self.generate_curved_trajectory(grasp_pos, above_nut_pos, 0.5,0.2, 30)
            curved_traj_3 = self.generate_curved_trajectory(above_nut_pos, above_peg_pos, 0.5,0.4, 45)
            curved_traj_4 = self.generate_curved_trajectory(above_peg_pos, top_peg_pos, 0.5,0.0, 30)
# Segment 1: Above Nut -> Grasp Position (descent to grasp)
        for t, point in enumerate(curved_traj_1, start=t+1):
            self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, 3.14159 / 2 - pick_rot, -1])])})
            self.trajectory_segments.append('grasp_descent')
        t += 10 # <-- Also, give 10 steps like in your recovery fn
        
        # Grasp action
        self.trajectory.append({"t": t, "action": np.concatenate([grasp_pos, np.array([0., 3.14159, 3.14159 / 2 - pick_rot, 1.])])}) # <--- FIXED
        self.trajectory_segments.append('grasp')
        
        # Segment 2: Grasp Position -> Above Nut (lift)
        for t, point in enumerate(curved_traj_2, start=t+1):
            self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, 3.14159 / 2 - pick_rot, 1.])])}) # <--- FIXED
            self.trajectory_segments.append('lift')
        t += 50 # <-- Also, give 50 steps like in your recovery fn
        
        # Reorientation
        # Note: 'point' is the last point from curved_traj_2, which is above_nut_pos
        self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, angle, 1.])])}) # <--- FIXED (used 'angle' and '1')
        self.trajectory_segments.append('reorient')
        
        t += 20 # <-- Also, give 20 steps like in your recovery fn
        
        # Above Nut (Aligned) -> Above Peg (transport)
        for t, point in enumerate(curved_traj_3, start=t+1):
            self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, angle, 1.])])}) # <--- FIXED (used 'angle' and '1')
            self.trajectory_segments.append('transport')
            
        # Descent to peg (place_descent)
        for t, point in enumerate(curved_traj_4, start=t+1):
            self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, angle, 1.])])}) # <--- FIXED (used 'angle' and '1')
            self.trajectory_segments.append('place_descent')

        # Release and retract
        release_time = t + 1
        retract_time = t + 80 # <-- Also, use 80 steps like in your recovery fn
        
        self.trajectory.append({"t": release_time, "action": np.concatenate([top_peg_pos, np.array([0., 3.14159, angle, -1.])])}) # <--- FIXED
        self.trajectory_segments.append('release')
        self.trajectory.append({"t": retract_time, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, angle, -1.])])}) # <--- FIXED
        self.trajectory_segments.append('retract')

        # Store trajectory waypoints for noise injection
        self.trajectory_waypoints = [item["action"] for item in self.trajectory]
        
        # Initialize missing attributes from parent's reset method
        self.noise_injector.reset()
        self.actions_history = []
        
        cur_xyz = self.env.env.env.env.get_observation()['robot0_eef_pos']
        self.last_t = 0
        self.last_action = np.concatenate([cur_xyz, np.array([0., 3.14159, 3.14159/2, 0.])])
        self.step_num = 0

    def soft_restart_from_here(self, *, warmup_steps: int = 20, next_strategy: str = None):
        """
        Rebuild the whole expert plan and splice a short 'bridge' from the current EEF pose
        to the first approach waypoint. No separate recovery queue needed.
        """
        
        # 1) Read current EEF pose from sim
        obs = self.env.env.env.env.get_observation()
        cur_pos = obs['robot0_eef_pos'].copy()
        cur_quat = obs['robot0_eef_quat'].copy()
        cur_euler = R.from_quat(cur_quat).as_euler('xyz')
        cur_euler = np.array([cur_euler[0], cur_euler[1], cur_euler[2]])

        # safety: clamp Z up a bit if under the table; optional
        cur_pos[2] = max(cur_pos[2], 0.05)

        # 2) Optionally force a specific grasp strategy (or leave your random logic)
        if next_strategy is not None:
            self.grasp_location = next_strategy
            self._current_strategy = next_strategy

        # 3) Rebuild the canonical main trajectory starting at t=0 (your existing method)
        # Let physics settle briefly by holding current pose before re-reading target peg pose
        try:
            for _ in range(5):
                cur = self.env.env.env.env.get_observation()
                cur_pos = cur['robot0_eef_pos']
                cur_quat = cur['robot0_eef_quat']
                rotvec = R.from_quat(cur_quat).as_rotvec()
                hold = np.zeros((1, 7))
                hold[0, :3] = cur_pos
                hold[0, 3:6] = rotvec
                hold[0, 6] = -1.0
                _obs, _, _, _ = self.env.step(hold)
        except Exception:
            pass
        self.generate_subsequent_trajectory()

        # First real waypoint in your trajectory is the 'approach' point:
        first_wp = self.trajectory[0]['action'].copy()
        first_t  = self.trajectory[0]['t']  # should be 50 (matches expert_demo)
        
        # Make sure we have a proper time difference for bridge interpolation
        if first_t <= warmup_steps:
            # If the first waypoint is too close to warmup_steps, adjust it
            self.trajectory[0]['t'] = warmup_steps + 1
            first_t = warmup_steps + 1

        # 4) Build a 2-point bridge in front:
        #    wp0 = current pose (open gripper), wp1 = first approach (open gripper) at t=warmup_steps
        bridge_start = np.concatenate([cur_pos, np.array([cur_euler[0], np.pi, cur_euler[2], -1.0])])
        bridge_goal  = first_wp.copy()
        bridge_goal[6] = -1.0  # open during approach

        bridge = [
            {"t": 0,                 "action": bridge_start},
            {"t": warmup_steps,      "action": bridge_goal  }
        ]
        
        # Ensure we have a proper time difference for interpolation
        if warmup_steps <= 1:
            warmup_steps = 2
            bridge[1]["t"] = warmup_steps

        # 5) Shift all your existing waypoints by +warmup_steps
        shifted = []
        for item in self.trajectory:
            shifted.append({"t": item["t"] + warmup_steps, "action": item["action"]})

        # 6) Replace trajectory with bridge + shifted original
        self.trajectory = bridge + shifted

        # Fix segments: prepend two 'approach' labels, then keep yours
        self.trajectory_segments = (["approach", "approach"] + self.trajectory_segments)

        # 7) Reset interpolator & noise state so parent.predict_action() smoothly interpolates
        self.step_num = 0
        self.last_t = 0
        self.last_action = bridge_start.copy()
        self.actions_history = []
        if hasattr(self, "noise_injector"):
            self.noise_injector.reset()

        # 8) Recompute waypoints cache for noise
        self.trajectory_waypoints = [it["action"] for it in self.trajectory]
        
        return True

    def try_new_strategy(self):
        """Try a new grasping strategy without resetting the environment"""
        self._attempt_count += 1
        
        if self._attempt_count >= self._max_attempts:
            return False  # No more attempts allowed
        
        # Pick next strategy (super simple cycle)
        available_strategies = ["handle", "right", "left"]
        next_strategy = None
        
        # Try each strategy in order, skipping failed ones
        for candidate in available_strategies:
            if candidate not in self._failed_strategies:
                next_strategy = candidate
                break
        
        if next_strategy is None:
            # All strategies failed, reset and try again
            self._failed_strategies.clear()
            next_strategy = "right"
        
        # Soft restart right here — no environment reset
        return self.soft_restart_from_here(warmup_steps=20, next_strategy=next_strategy)
    
    def generate_subsequent_trajectory(self):
        """Generate a fresh trajectory starting from t=0 instead of t=50."""
        print(f"🔍 [RECOVERY] ===== TRAJECTORY GENERATION START =====")
        
        # Use sim state like the original (robust and unambiguous)
        nut_pos = self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.obj_body_id['SquareNut']]
        nut_ori = self.env.env.env.env.env.sim.data.body_xmat[self.env.env.env.env.env.obj_body_id['SquareNut']].reshape(3, 3)
        nut_rot = R.from_matrix(nut_ori).as_euler('xyz')[2]
        
        print(f"🔍 [RECOVERY] Nut position: {nut_pos}")
        print(f"🔍 [RECOVERY] Nut rotation: {nut_rot}")
        
        # Get peg position
        peg_pos = np.array(self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.peg1_body_id])
        print(f"🔍 [RECOVERY] Peg position: {peg_pos}")
        
        # Get current grasp location and angle from parent class
        grasp_location = getattr(self, 'grasp_location', 'right')  # Default to 'right' if not set
        angle = getattr(self, 'angle', 0.0)  # Default to 0.0 if not set
        
        # If this strategy has failed before, try a different one
        if grasp_location in self._failed_strategies:
            print(f"🔄 Strategy '{grasp_location}' has failed before, trying a different approach...")
            # Try different strategies in order of preference
            available_strategies = ['handle', 'right', 'left']
            for strategy in available_strategies:
                if strategy not in self._failed_strategies:
                    grasp_location = strategy
                    print(f"🔄 Switching to strategy: {grasp_location}")
                    break
            else:
                print(f"⚠️ All strategies have been tried, using original: {grasp_location}")
        
        # Store the current strategy for potential failure tracking
        self._current_strategy = grasp_location
        
        # Also set the grasp_location attribute for the parent class
        self.grasp_location = grasp_location
        
        print(f"🔍 [RECOVERY] Grasp location: {grasp_location}")
        print(f"🔍 [RECOVERY] Initial angle: {angle}")
        
        # Calculate grasp rotation (exact same logic as expert_demo.py)
        if -np.pi/2 < nut_rot < np.pi/2:
            pick_rot = nut_rot
            angle = 0
        elif nut_rot > np.pi/2:
            pick_rot = nut_rot - np.pi
            angle = np.pi
        else:
            pick_rot = nut_rot + np.pi
            angle = np.pi
        
        print(f"🔍 [RECOVERY] Calculated pick_rot: {pick_rot}")
        print(f"🔍 [RECOVERY] Calculated angle: {angle}")
        
        # Calculate grasp position (exact same as expert_demo.py)
        grasp_pos = nut_pos.copy()
        grasp_pos[2] -= 0.062
        
        above_nut_pos = grasp_pos.copy()
        above_nut_pos[2] += .2
        
        above_peg_pos = peg_pos.copy()
        above_peg_pos[2] += .25
        
        offset1 = SIDE_OFFSET
        offset2 = HANDLE_OFFSET
                
        # *** CRITICAL DEBUG: Show the difference between nut_rot and self.nut_rot ***
        if hasattr(self, 'nut_rot'):
            print(f"🔍 [RECOVERY] *** CRITICAL BUG FOUND: ***")
            print(f"🔍 [RECOVERY]   Local nut_rot:  {nut_rot}")
            print(f"🔍 [RECOVERY]   self.nut_rot:   {self.nut_rot}")
            print(f"🔍 [RECOVERY]   Difference:     {abs(nut_rot - self.nut_rot)}")
        
        if grasp_location == 'handle':
            above_peg_pos[1] += offset2
            grasp_pos[1] += offset2 * np.sin(nut_rot)  # *** CRITICAL FIX: Use nut_rot not self.nut_rot ***
            grasp_pos[0] += offset2 * np.cos(nut_rot)  # *** CRITICAL FIX: Use nut_rot not self.nut_rot ***
        elif grasp_location == 'left':
            grasp_pos[1] -= offset1 * np.cos(pick_rot)
            grasp_pos[0] += offset1 * np.sin(pick_rot)
        elif grasp_location == 'right':
            grasp_pos[1] += offset1 * np.cos(pick_rot)
            grasp_pos[0] -= offset1 * np.sin(pick_rot)

        print(f"Grasp position: {grasp_pos}")
        print(f"Above peg position: {above_peg_pos}")
        
        if (grasp_location == 'right' and angle == 0) or (grasp_location == 'left' and angle == np.pi):
            above_peg_pos[0] -= offset1
        elif (grasp_location == 'left' and angle == 0) or (grasp_location == 'right' and angle == np.pi):
            above_peg_pos[0] += offset2
        
        top_peg_pos = above_peg_pos.copy()
        top_peg_pos[2] -= 0.10
        
        print(f"🔍 [RECOVERY] Final positions calculated:")
        print(f"🔍 [RECOVERY]   grasp_pos: {grasp_pos}")
        print(f"🔍 [RECOVERY]   above_nut_pos: {above_nut_pos}")
        print(f"🔍 [RECOVERY]   above_peg_pos: {above_peg_pos}")
        
        # Generate trajectories starting from t=50 (same as expert_demo)
        self.trajectory = []
        self.trajectory_segments = []
        
        t = 50  # *** FIXED: Now matches expert_demo.py starting time ***
        print(f"🔍 [RECOVERY] *** FIXED: Starting trajectory at t={t} (matches expert_demo) ***")
        
        self.trajectory.append({"t": t, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, 3.14159 / 2 - pick_rot, -1])])})
        self.trajectory_segments.append('approach')
        t += 15
        
        # Generate curved trajectories (same as original)
        if self.noise_injector.enabled:
            curved_traj_1 = self.generate_curved_trajectory(above_nut_pos, grasp_pos, np.random.uniform(low=0.25, high=0.75),np.random.uniform(low=0., high=0.1), 30)
            curved_traj_2 = self.generate_curved_trajectory(grasp_pos, above_nut_pos, np.random.uniform(low=0.25, high=0.75),np.random.uniform(low=0.16, high=0.2), 30)
            curved_traj_3 = self.generate_curved_trajectory(above_nut_pos, above_peg_pos, np.random.uniform(low=0.25, high=0.75),np.random.uniform(low=0.33, high=0.4), 45)
            curved_traj_4 = self.generate_curved_trajectory(above_peg_pos, top_peg_pos, np.random.uniform(low=0.25, high=0.75),0.0, 30)
        else:
            curved_traj_1 = self.generate_curved_trajectory(above_nut_pos, grasp_pos, 0.5,0.1, 30)
            curved_traj_2 = self.generate_curved_trajectory(grasp_pos, above_nut_pos, 0.5,0.2, 30)
            curved_traj_3 = self.generate_curved_trajectory(above_nut_pos, above_peg_pos, 0.5,0.4, 45)
            curved_traj_4 = self.generate_curved_trajectory(above_peg_pos, top_peg_pos, 0.5,0.0, 30)
        
        # Segment 1: Above Nut -> Grasp Position (descent to grasp)
        for t, point in enumerate(curved_traj_1, start=t+1):
            self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, 3.14159 / 2 - pick_rot, -1])])})
            self.trajectory_segments.append('grasp_descent')
        t += 10
        
        # Grasp action
        self.trajectory.append({"t": t, "action": np.concatenate([grasp_pos, np.array([0., 3.14159, 3.14159 / 2 - pick_rot, 1.])])})
        self.trajectory_segments.append('grasp')
        
        # Segment 2: Grasp Position -> Above Nut (lift)
        for t, point in enumerate(curved_traj_2, start=t+1):
            self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, 3.14159 / 2 - pick_rot, 1.])])})
            self.trajectory_segments.append('lift')
        t += 50
        
        # Reorientation
        self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, angle, 1.])])})
        self.trajectory_segments.append('reorient')
        
        t += 20
        
        # Above Nut (Aligned) -> Above Peg (transport)
        for t, point in enumerate(curved_traj_3, start=t+1):
            self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, angle, 1.])])})
            self.trajectory_segments.append('transport')
        
        # Descent to peg (place_descent)
        for t, point in enumerate(curved_traj_4, start=t+1):
            self.trajectory.append({"t": t, "action": np.concatenate([point, np.array([0., 3.14159, angle, 1.])])})
            self.trajectory_segments.append('place_descent')
        
        # Release and retract
        release_time = t + 1
        retract_time = t + 80  # Increased to 80 to give more time for release (like expert_demo.py)
        
        self.trajectory.append({"t": release_time, "action": np.concatenate([top_peg_pos, np.array([0., 3.14159, angle, -1.])])})
        self.trajectory_segments.append('release')
        self.trajectory.append({"t": retract_time, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, angle, -1.])])})
        self.trajectory_segments.append('retract')
        
        # Set last_t and last_action to match the first trajectory waypoint
        if len(self.trajectory) > 0:
            self.last_t = self.trajectory[0]['t']
            self.last_action = self.trajectory[0]['action'].copy()
    
    def _generate_recovery_trajectory(self):
        """Generate a smooth trajectory to return to the initial gripper position."""
        # Get current robot position from the environment
        current_obs = self.env.env.env.env.get_observation()
        current_pos = current_obs['robot0_eef_pos'].copy()
        current_quat = current_obs['robot0_eef_quat'].copy()
        current_rot = R.from_quat(current_quat).as_euler('xyz')[2]
        
        # Get the initial gripper position (stored during reset)
        initial_pos = self.initial_gripper_pos.copy()
        initial_rot = self.initial_gripper_rot
        
        # Create recovery trajectory using the same method as original
        # Generate curved trajectory from current position to initial position
        if hasattr(self, 'noise_injector') and self.noise_injector.enabled:
            recovery_traj = self.generate_curved_trajectory(
                current_pos, initial_pos, 
                np.random.uniform(low=0.25, high=0.75),
                np.random.uniform(low=0.0, high=0.1), 
                20
            )
        else:
            recovery_traj = self.generate_curved_trajectory(
                current_pos, initial_pos, 0.5, 0.05, 20
            )
        
        # Convert to trajectory format with time steps
        self.recovery_trajectory = []
        t = 0
        for point in recovery_traj:
            action = np.concatenate([point, np.array([0., 3.14159, 3.14159/2 - initial_rot, 1.0])])
            self.recovery_trajectory.append({"t": t, "action": action})
            t += 10  # 10 time steps per waypoint for slower, more visible recovery
    
    def predict_action(self, obs):
        """Enhanced predict_action that uses parent's logic."""
        # Check if trajectory is empty (completed)
        if not hasattr(self, 'trajectory') or not self.trajectory:
            return np.zeros((1, 7))
        
        # Check if we should break out after lift phase
        if self._should_break_after_lift():
            return self._break_out_of_loop()
        
        # Custom trajectory execution that handles empty trajectories
        return self._execute_trajectory(obs)
    
    def _execute_trajectory(self, obs):
        """Execute trajectory using the exact same logic as expert_demo.py"""
        # Check if trajectory is empty
        if not self.trajectory:
            return np.zeros((1, 7))
        
        # Use the EXACT same logic as expert_demo.py
        if self.step_num == self.trajectory[0]["t"]:
            self.last_action = self.trajectory[0]['action']
            self.last_t = self.trajectory[0]['t']
            self.trajectory.pop(0)
            if self.trajectory_segments:
                self.trajectory_segments.pop(0)
        
        # Check if trajectory is now empty after popping
        if not self.trajectory:
            return np.zeros((1, 7))
        
        # Interpolate between last action and next waypoint (exact same as expert_demo.py)
        action = self.last_action + (self.trajectory[0]['action'] - self.last_action)*(self.step_num - self.last_t)/(self.trajectory[0]["t"] - self.last_t)
        
        # Apply noise if enabled (exact same as expert_demo.py)
        if self.noise_injector.enabled and len(self.actions_history) > 0:
            max_steps = 500  # Maximum steps from the environment setup
            trajectory_progress = min(self.step_num / max_steps, 1.0)
            
            # Get previous action and gripper state
            previous_action = self.actions_history[-1] if self.actions_history else None
            previous_gripper = previous_action[6] if previous_action is not None else 0.0
            
            # Get current segment
            current_segment = self.get_current_segment()
            
            # Apply noise with segment information
            action = self.noise_injector.inject_noise(
                action=action,
                waypoints=self.trajectory_waypoints,
                trajectory_progress=trajectory_progress,
                previous_action=previous_action,
                previous_gripper=previous_gripper,
                segment_name=current_segment
            )
        
        # Store action for history
        self.actions_history.append(action.copy())
        
        # Convert to proper format and apply rotation transformation (exact same as expert_demo.py)
        action = action.reshape((1,7))
        action[0][3:6] = self.rotation_transformer.forward(action[:,3:6].reshape((1,3)))
        
        self.step_num += 1
        return action
    
    def _should_break_after_lift(self):
        """Check if we should break out after the lift phase (before reorient)."""
        if not hasattr(self, 'trajectory') or not self.trajectory:
            return False
        
        current_segment = self.get_current_segment()
        
        # Only check during reorient phase - once we're past reorient, we're committed to the full trajectory
        if current_segment == 'reorient':
            # Check if the grasp was successful by looking at the object position
            # If the object is close to the gripper, the grasp was successful
            try:
                obs = self.env.env.env.env.get_observation()
                robot_pos = obs['robot0_eef_pos']
                nut_pos = obs['object'][:3]
                distance = np.linalg.norm(robot_pos - nut_pos)
                
                if distance > 0.1:  # 10cm threshold - object is far from gripper
                    return True
                else:
                    return False
            except:
                # If we can't check distance, assume failure and break out
                return True
        
        # For all other phases (transport, place_descent, release), don't break out
        return False
    
    def _break_out_of_loop(self):
        """Break out of the current loop and signal for a new attempt."""
        # Mark the current strategy as failed
        if hasattr(self, '_current_strategy'):
            self._failed_strategies.add(self._current_strategy)
        
        # Set a special flag to indicate we should break out
        self._should_break = True
        
        # Return a zero action to stop execution
        return np.zeros((1, 7))
    
    
    def _segment_for_time(self, t):
        """Get the segment for a given time step by looking up the appropriate waypoint."""
        if not hasattr(self, 'trajectory') or not self.trajectory:
            return 'default'
        
        # Find the first waypoint with waypoint['t'] >= t
        for i, waypoint in enumerate(self.trajectory):
            if t <= waypoint['t']:
                if i < len(self.trajectory_segments):
                    return self.trajectory_segments[i]
                else:
                    return 'default'
        
        # If we're past all waypoints, return the last segment
        return self.trajectory_segments[-1] if self.trajectory_segments else 'default'
    
    def _should_break_before_transport(self):
        """Check if we should break out before the transport phase (after lift and reorient)."""
        if not hasattr(self, 'trajectory') or not self.trajectory:
            return False
        
        current_segment = self.get_current_segment()
        
        # Break out after lift and reorient, before transport
        if current_segment == 'transport':
            print(f"🔄 Detected transport phase - breaking out to restart attempt")
            return True
        
        return False
    
    def _break_out_of_loop(self):
        """Break out of the current loop and signal for a new attempt."""
        # Mark the current strategy as failed
        if hasattr(self, '_current_strategy'):
            self._failed_strategies.add(self._current_strategy)
        
        # Set a special flag to indicate we should break out
        self._should_break = True
        
        # Return a zero action to stop execution
        return np.zeros((1, 7))
    
    
    def _check_cube_position(self, stage_name):
        """Check and print cube position at different stages."""
        try:
            sim = self.env.env.env.env.env.sim
            obj_body_id = self.env.env.env.env.env.obj_body_id
            
            nut_pos = sim.data.body_xpos[obj_body_id['SquareNut']]
            cube_body_id = sim.model.body_name2id('extra_cube_main')
            cube_pos = sim.data.body_xpos[cube_body_id]
            
            distance = np.linalg.norm(nut_pos - cube_pos)
            print(f"🔍 CUBE CHECK [{stage_name}]: Nut={nut_pos}, Cube={cube_pos}, Distance={distance:.4f}m")
            
            # if distance < 0.02:
            #     # print(f"⚠️  [{stage_name}] WARNING: Cube overlapping with nut!")
            # elif distance > 0.15:
            #     # print(f"⚠️  [{stage_name}] WARNING: Cube too far from nut!")
            # else:
            #     print(f"✅ [{stage_name}] Cube position is good")
                
        except Exception as e:
            print(f"🔍 CUBE CHECK [{stage_name}] ERROR: {e}")

    def _update_debug_info(self):
        """Update debug information in the environment wrapper."""
        if hasattr(self.env, 'set_debug_info'):
            mode = "Recovery" if self._in_recovery else "Grasping"
            grasp_position = getattr(self, '_current_strategy', getattr(self, 'grasp_location', 'Unknown'))
            attempt = f"{self._attempt_count + 1}/5"
            
            # Get current segment using the parent's method
            current_segment = self.get_current_segment()
            
            # Get nut, cube, and grasp positions for debug overlay
            nut_pos = np.array([0,0,0])
            cube_pos = np.array([0,0,0])
            grasp_target_xyz = np.array([0,0,0])
            
            try:
                # Get grasp target from trajectory
                if hasattr(self, 'trajectory') and self.trajectory and len(self.trajectory) > 0:
                    grasp_target_xyz = self.trajectory[0]['action'][:3]
                
                # Access simulation safely - use the same path as in generate_subsequent_trajectory
                try:
                    # Try the path that works in generate_subsequent_trajectory
                    sim = self.env.env.env.env.env.sim
                    obj_body_id = self.env.env.env.env.env.obj_body_id
                    
                    if sim is not None and obj_body_id is not None and 'SquareNut' in obj_body_id:
                        nut_pos = sim.data.body_xpos[obj_body_id['SquareNut']]
                    
                    # Try to get cube position
                    try:
                        cube_body_id = sim.model.body_name2id('extra_cube_main')
                        cube_pos = sim.data.body_xpos[cube_body_id]
                    except:
                        pass
                        
                except Exception as e:
                    # If the 5-level path fails, try alternative paths
                    try:
                        sim = self.env.env.env.sim
                        obj_body_id = self.env.env.env.obj_body_id
                        
                        if sim is not None and obj_body_id is not None and 'SquareNut' in obj_body_id:
                            nut_pos = sim.data.body_xpos[obj_body_id['SquareNut']]
                        
                        # Try to get cube position
                        try:
                            cube_body_id = sim.model.body_name2id('extra_cube_main')
                            cube_pos = sim.data.body_xpos[cube_body_id]
                        except:
                            pass
                    except:
                        pass
                
                print(f"🔍 DEBUG OVERLAY: nut={nut_pos}, cube={cube_pos}, grasp={grasp_target_xyz}")
                
                # Additional debug: Check if cube is still beside the nut
                if not np.allclose(nut_pos, [0,0,0]) and not np.allclose(cube_pos, [0,0,0]):
                    distance = np.linalg.norm(nut_pos - cube_pos)
                    # print(f"🔍 CUBE POSITION CHECK: Distance between nut and cube: {distance:.4f}m")
                    # if distance < 0.02:  # Less than 2cm apart
                    #     print(f"⚠️  WARNING: Cube is too close to nut! They might be overlapping!")
                    # elif distance > 0.15:  # More than 15cm apart
                    #     print(f"⚠️  WARNING: Cube is too far from nut! Distance: {distance:.4f}m")
                    # else:
                    #     print(f"✅ Cube position looks good - proper separation from nut")
            except Exception as e:
                print(f"🔍 DEBUG ERROR: {e}")
                # Keep default values
            
            # Console debug printout to verify what's being displayed
            print(f"📺 VIDEO OVERLAY: Mode={mode}, Grasp={grasp_position}, Segment={current_segment}, Attempt={attempt}")
            
            self.env.set_debug_info(
                mode=mode,
                grasp_position=grasp_position,
                segment=current_segment,
                attempt=attempt,
                nut_position=nut_pos,
                cube_position=cube_pos,
                grasp_position_xyz=grasp_target_xyz
            )

@click.command()
@click.option('-o', '--output_dir', default=f'eval/expert_recovery/{datetime.now().strftime("%m%d_%H%M%S")}')
@click.option('-d', '--device', default='cuda:0')
@click.option('-n', '--num_episodes', type=int, default=5)
@click.option('-s', '--num_side', type=int, default=3)
@click.option('--seed', type=int, default=0)
def main(output_dir, device, num_episodes, num_side, seed):
    # set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    # create output dir
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # create environment
    env = create_env()
    policy = RecoverySquareSideScriptedPolicy(env, enable_modes=True, enable_noise=False)

    # collect trajectories
    trajectories = []
    for ep_num in range(num_episodes):
        print(f"\n=== Episode {ep_num} ===")
        
        # Set up GIF recording for the entire episode
        filename = pathlib.Path(output_dir).joinpath(f"vids/episode{ep_num}_recovery.gif")
        filename.parent.mkdir(parents=False, exist_ok=True)
        filename = str(filename)
        env.env.file_path = filename
        assert isinstance(env.env, DebugGIFRecordingWrapper)
        env.env.gif_recorder.stop()
        
        # Reset environment and policy
        env_seed = seed + ep_num
        env.seed(env_seed)
        obs = env.reset()
        # policy.reset()
        
        # Let physics settle briefly by commanding a hold-at-current-pose action
        try:
            for _ in range(10):
                cur = env.env.env.env.get_observation()
                cur_pos = cur['robot0_eef_pos']
                cur_quat = cur['robot0_eef_quat']
                rotvec = R.from_quat(cur_quat).as_rotvec()
                hold = np.zeros((1, 7))
                hold[0, :3] = cur_pos
                hold[0, 3:6] = rotvec
                hold[0, 6] = -1.0  # keep gripper open
                obs, _, _, _ = env.step(hold)
        except Exception:
            pass
        
        policy.reset()
        
        episode_trajectory = {"obs": [], "actions": []}
        success = False
        attempt = 0
        
        # Try up to 5 attempts within the same episode
        while not success and attempt < 5:
            # Generate trajectory for this attempt
            if attempt > 0:
                # Try new strategy without resetting environment
                if not policy.try_new_strategy():
                    break
            
            # Execute the trajectory
            step_count = 0
            max_steps = 500  # Same as expert_demo.py to allow for full trajectory
            
            for step in range(max_steps):
                # Update debug info before each step (safely)
                if step % 10 == 0:  # Print every 10 steps to reduce console clutter
                    try:
                        # Quick check if simulation is accessible
                        _ = policy.env.env.env.env.env.sim
                        policy._update_debug_info()
                    except:
                        pass  # Skip debug update if simulation not ready
                elif not hasattr(policy.env, 'set_debug_info'):
                    # If no video recording, update every step for debug
                    try:
                        _ = policy.env.env.env.env.env.sim
                        policy._update_debug_info()
                    except:
                        pass
                
                # Still update video overlay every frame, just don't print to console
                if hasattr(policy.env, 'set_debug_info'):
                    mode = "Recovery" if policy._in_recovery else "Grasping"
                    grasp_position = getattr(policy, '_current_strategy', getattr(policy, 'grasp_location', 'Unknown'))
                    attempt_str = f"{policy._attempt_count + 1}/5"
                    current_segment = policy.get_current_segment()
                    policy.env.set_debug_info(
                        mode=mode,
                        grasp_position=grasp_position,
                        segment=current_segment,
                        attempt=attempt_str
                    )
                
                action = policy.predict_action(obs)
                
                # Check if we should break out and restart with new attempt
                if hasattr(policy, '_should_break') and policy._should_break:
                    policy._should_break = False  # Reset the flag
                    break
                
                # The original predict_action already returns the correct format
                obs, reward, done, info = env.step(action)
                
                episode_trajectory["obs"].append(obs.copy())
                episode_trajectory["actions"].append(action.copy())
                
                step_count += 1
                
                # Check for success using environment reward (same as expert_demo.py)
                if reward >= 1.0:
                    success = True
                    break
                
                # Check if we've completed the trajectory (both recovery and main)
                # Exit the execution loop when the main trajectory is complete
                if len(policy.trajectory) == 0:
                    break
            
            attempt += 1
        
        if success:
            print(f"✅ Episode {ep_num} completed successfully!")
        else:
            print(f"❌ Episode {ep_num} failed after {attempt} attempts")
        
        # Save episode trajectory
        trajectories.append(episode_trajectory)
        
        # Save GIF
        if hasattr(env.env, 'gif_recorder') and env.env.gif_recorder is not None:
            env.env.gif_recorder.stop()

    # Save trajectories
    output_path = output_dir / "trajectories.hdf5"
    with h5py.File(output_path, 'w') as f:
        for i, traj in enumerate(trajectories):
            grp = f.create_group(f"traj_{i}")
            grp.create_dataset("obs", data=np.array(traj["obs"]))
            grp.create_dataset("actions", data=np.array(traj["actions"]))

    print(f"Collected {len(trajectories)} trajectories, saved to: {output_path}")

if __name__ == '__main__':
    main()
