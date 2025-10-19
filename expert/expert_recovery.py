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
        """Reset for new episode - use original reset logic."""
        print(f"🔄 [LIFECYCLE] RecoveryPolicy.reset() START")
        self._attempt_count = 0
        # Call parent reset to get original trajectory generation
        print(f"🔄 [LIFECYCLE] RecoveryPolicy.reset() calling super().reset()")
        
        # Check cube position BEFORE super().reset()
        try:
            sim = self.env.env.env.env.env.sim
            cube_body_id = sim.model.body_name2id('extra_cube_main')
            cube_pos_before_super = sim.data.body_xpos[cube_body_id].copy()
            print(f"🔍 [POLICY] BEFORE super().reset() - Cube: {cube_pos_before_super}")
        except Exception as e:
            print(f"🔍 [POLICY] Could not check cube position before super().reset(): {e}")
        
        super().reset()
        
        # Check cube position AFTER super().reset()
        try:
            sim = self.env.env.env.env.env.sim
            cube_body_id = sim.model.body_name2id('extra_cube_main')
            cube_pos_after_super = sim.data.body_xpos[cube_body_id].copy()
            print(f"🔍 [POLICY] AFTER super().reset() - Cube: {cube_pos_after_super}")
        except Exception as e:
            print(f"🔍 [POLICY] Could not check cube position after super().reset(): {e}")
        
        print(f"🔄 [LIFECYCLE] RecoveryPolicy.reset() super().reset() COMPLETE")
        
        # Store the current strategy from the parent's trajectory generation
        if hasattr(self, '_current_grasp_location'):
            self._current_strategy = self._current_grasp_location
        elif hasattr(self, 'grasp_location'):
            self._current_strategy = self.grasp_location
        
        print(f"🔄 Initial strategy set to: {self._current_strategy}")
        
        print(f"🔄 [LIFECYCLE] RecoveryPolicy.reset() - checking cube position BEFORE get_observation()")
        # Check cube position BEFORE get_observation
        try:
            sim = self.env.env.env.env.env.sim
            cube_body_id = sim.model.body_name2id('extra_cube_main')
            cube_pos_before = sim.data.body_xpos[cube_body_id].copy()
            print(f"🔍 CUBE POSITION BEFORE get_observation(): {cube_pos_before}")
        except Exception as e:
            print(f"🔍 Could not check cube position before get_observation(): {e}")
        
        print(f"🔄 [LIFECYCLE] RecoveryPolicy.reset() - calling get_observation()")
        # Store the initial gripper position for recovery
        initial_obs = self.env.env.env.env.get_observation()
        self.initial_gripper_pos = initial_obs['robot0_eef_pos'].copy()
        self.initial_gripper_quat = initial_obs['robot0_eef_quat'].copy()
        self.initial_gripper_rot = R.from_quat(self.initial_gripper_quat).as_euler('xyz')[2]
        
        print(f"🔄 Stored initial gripper position: {self.initial_gripper_pos}")
        
        # Check cube position AFTER get_observation
        print(f"🔄 [LIFECYCLE] RecoveryPolicy.reset() - checking cube position AFTER get_observation()")
        try:
            sim = self.env.env.env.env.env.sim
            cube_body_id = sim.model.body_name2id('extra_cube_main')
            cube_pos_after = sim.data.body_xpos[cube_body_id].copy()
            print(f"🔍 CUBE POSITION AFTER get_observation(): {cube_pos_after}")
        except Exception as e:
            print(f"🔍 Could not check cube position after get_observation(): {e}")
        
        print(f"🔄 [LIFECYCLE] RecoveryPolicy.reset() - about to check cube position")
        
        # Check INITIAL cube position right after reset (only when nut is positioned)
        try:
            sim = self.env.env.env.env.env.sim
            obj_body_id = self.env.env.env.env.env.obj_body_id
            
            nut_pos = sim.data.body_xpos[obj_body_id['SquareNut']]
            
            # CRITICAL DEBUG: Log nut position from simulation
            print(f"🔍 SIMULATION NUT POSITION: {nut_pos}")
            print(f"🔍 NUT AT ORIGIN: {np.allclose(nut_pos, [0, 0, 0], atol=1e-6)}")
            
            # Only check if nut is properly positioned (not at origin)
            if not np.allclose(nut_pos, [0, 0, 0], atol=1e-6):
                cube_body_id = sim.model.body_name2id('extra_cube_main')
                cube_pos = sim.data.body_xpos[cube_body_id]
                
                xy_distance = np.linalg.norm(nut_pos[:2] - cube_pos[:2])
                print(f"🔍 INITIAL CUBE POSITION: Nut={nut_pos}, Cube={cube_pos}")
                print(f"🔍 INITIAL XY DISTANCE: {xy_distance:.4f}m")
                
                if xy_distance < 0.1:
                    print(f"❌ PROBLEM: Cube too close to nut! XY distance: {xy_distance:.4f}m")
                    print(f"🔍 DEBUG: This suggests the cube position was reset after RandomSquare")
                else:
                    print(f"✅ INITIAL: Cube is properly positioned beside nut (XY distance: {xy_distance:.4f}m)")
            else:
                print(f"🔍 INITIAL: Nut not positioned yet, skipping cube check")
                
        except Exception as e:
            print(f"🔍 INITIAL CUBE CHECK ERROR: {e}")
        
        # Update debug info only if simulation is ready
        # Temporarily disabled to debug segfault
        # try:
        #     # Quick check if simulation is accessible
        #     _ = self.env.env.env.env.env.sim
        #     self._update_debug_info()
        # except:
        #     print("🔍 DEBUG: Simulation not ready, skipping debug info update")

    def soft_restart_from_here(self, *, warmup_steps: int = 20, next_strategy: str = None):
        """
        Rebuild the whole expert plan and splice a short 'bridge' from the current EEF pose
        to the first approach waypoint. No separate recovery queue needed.
        """
        print(f"🔄 Soft restart with warmup_steps={warmup_steps}, next_strategy={next_strategy}")
        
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
        self.generate_trajectory_from_scratch()

        # First real waypoint in your trajectory is the 'approach' point:
        first_wp = self.trajectory[0]['action'].copy()
        first_t  = self.trajectory[0]['t']  # should be 0 in your code
        
        # Make sure we have a proper time difference
        if first_t == 0:
            # If the first waypoint is at t=0, we need to adjust it
            self.trajectory[0]['t'] = 1
            first_t = 1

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
        
        print(f"🔍 DEBUG: Soft restart complete - trajectory length: {len(self.trajectory)}, first waypoint: {self.trajectory[0]['action'][:3]}")
        
        # Update debug info only if simulation is ready
        # Temporarily disabled to debug segfault
        # try:
        #     # Quick check if simulation is accessible
        #     _ = self.env.env.env.env.env.sim
        #     self._update_debug_info()
        # except:
        #     print("🔍 DEBUG: Simulation not ready, skipping debug info update")
        return True

    def try_new_strategy(self):
        """Try a new grasping strategy without resetting the environment"""
        self._attempt_count += 1
        
        if self._attempt_count >= self._max_attempts:
            return False  # No more attempts allowed
            
        print(f"🔄 Retrying with new strategy...")
        
        # Pick next strategy (super simple cycle)
        available_strategies = ["handle", "right", "left"]
        next_strategy = None
        
        # Try each strategy in order, skipping failed ones
        for candidate in available_strategies:
            if candidate not in self._failed_strategies:
                next_strategy = candidate
                print(f"🔄 Selected strategy: {next_strategy}")
                break
        
        if next_strategy is None:
            # All strategies failed, reset and try again
            print(f"🔄 All strategies failed, resetting and trying 'right'")
            self._failed_strategies.clear()
            next_strategy = "right"
        
        # Soft restart right here — no environment reset
        return self.soft_restart_from_here(warmup_steps=20, next_strategy=next_strategy)
    
    def generate_trajectory_from_scratch(self):
        """Generate a fresh trajectory starting from t=0 instead of t=50."""
        print(f"🔍 DEBUG: Generating trajectory from scratch starting at t=0...")
        
        # Use sim state like the original (robust and unambiguous)
        nut_pos = self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.obj_body_id['SquareNut']]
        nut_ori = self.env.env.env.env.env.sim.data.body_xmat[self.env.env.env.env.env.obj_body_id['SquareNut']].reshape(3, 3)
        nut_rot = R.from_matrix(nut_ori).as_euler('xyz')[2]
        
        # CRITICAL DEBUG: Log nut position during trajectory generation
        print(f"🔍 TRAJECTORY GENERATION NUT POSITION: {nut_pos}")
        print(f"🔍 TRAJECTORY GENERATION NUT AT ORIGIN: {np.allclose(nut_pos, [0, 0, 0], atol=1e-6)}")
        
        # DEBUG: Check cube position during trajectory generation
        try:
            cube_body_id = self.env.env.env.env.env.sim.model.body_name2id('extra_cube_main')
            cube_pos = self.env.env.env.env.env.sim.data.body_xpos[cube_body_id]
            xy_distance = np.linalg.norm(nut_pos[:2] - cube_pos[:2])
            print(f"🔍 TRAJECTORY GENERATION CUBE POSITION: {cube_pos}")
            print(f"🔍 TRAJECTORY GENERATION XY DISTANCE: {xy_distance:.4f}m")
            if xy_distance < 0.1:
                print(f"⚠️  WARNING: Cube too close to nut during trajectory generation!")
        except Exception as e:
            print(f"🔍 TRAJECTORY GENERATION CUBE CHECK ERROR: {e}")
        
        # Get peg position (log multiple times to detect any settling shift)
        peg_pos = np.array(self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.peg1_body_id])
        try:
            print(f"🔎 Peg pos (pre-plan): {peg_pos}")
        except Exception:
            pass
        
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
        
        # Calculate positions (exact same as expert_demo.py)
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
        
        # Calculate grasp position (exact same as expert_demo.py)
        grasp_pos = nut_pos.copy()
        grasp_pos[2] -= 0.062
        
        above_nut_pos = grasp_pos.copy()
        above_nut_pos[2] += .2
        
        above_peg_pos = peg_pos.copy()
        above_peg_pos[2] += .25
        
        offset1 = 0.032
        offset2 = 0.08
        
        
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
        
        if (grasp_location == 'right' and angle == 0) or (grasp_location == 'left' and angle == np.pi):
            above_peg_pos[0] -= offset1
        elif (grasp_location == 'left' and angle == 0) or (grasp_location == 'right' and angle == np.pi):
            above_peg_pos[0] += offset2
        
        top_peg_pos = above_peg_pos.copy()
        top_peg_pos[2] -= 0.10
        
        # Generate trajectories starting from t=0
        self.trajectory = []
        self.trajectory_segments = []
        
        t = 0  # Start from 0 instead of 50!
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
        retract_time = t + 80  # Increased to 50 to give more time for release (like expert_demo.py)
        print(f"🔍 DEBUG: Release at t={release_time}, Retract at t={retract_time}")
        
        self.trajectory.append({"t": release_time, "action": np.concatenate([top_peg_pos, np.array([0., 3.14159, angle, -1.])])})
        self.trajectory_segments.append('release')
        self.trajectory.append({"t": retract_time, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, angle, -1.])])})
        self.trajectory_segments.append('retract')
        
        # Debug: Print the last few waypoints to verify release is there
        print(f"🔍 DEBUG: Last 3 waypoints:")
        for i, (wp, seg) in enumerate(zip(self.trajectory[-3:], self.trajectory_segments[-3:])):
            print(f"  {i}: t={wp['t']}, segment={seg}, gripper={wp['action'][6]}")
        
        print(f"🔍 DEBUG: Generated trajectory with {len(self.trajectory)} waypoints starting from t=0")
        
        # Set last_t and last_action to match the first trajectory waypoint
        if len(self.trajectory) > 0:
            self.last_t = self.trajectory[0]['t']
            self.last_action = self.trajectory[0]['action'].copy()
            print(f"🔍 DEBUG: Set last_t to: {self.last_t}, last_action to: {self.last_action[:3]}")
    
    def _generate_recovery_trajectory(self):
        """Generate a smooth trajectory to return to the initial gripper position."""
        print("🔄 Generating recovery trajectory...")
        
        # Get current robot position from the environment
        current_obs = self.env.env.env.env.get_observation()
        current_pos = current_obs['robot0_eef_pos'].copy()
        current_quat = current_obs['robot0_eef_quat'].copy()
        current_rot = R.from_quat(current_quat).as_euler('xyz')[2]
        
        # Get the initial gripper position (stored during reset)
        initial_pos = self.initial_gripper_pos.copy()
        initial_rot = self.initial_gripper_rot
        
        print(f"🔄 Current position: {current_pos}")
        print(f"🔄 Target position: {initial_pos}")
        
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
        
        print(f"🔄 Generated recovery trajectory with {len(self.recovery_trajectory)} waypoints")
    
    def predict_action(self, obs):
        """Enhanced predict_action that uses parent's logic."""
        # print(f"🔍 DEBUG: predict_action called - step_num: {getattr(self, 'step_num', 'NOT_SET')}, trajectory length: {len(getattr(self, 'trajectory', []))}")
        
        # Check if trajectory is empty (completed)
        if not hasattr(self, 'trajectory') or not self.trajectory:
            print(f"🎯 Trajectory completed - returning zero action")
            return np.zeros((1, 7))
        
        # Check if we should break out after lift phase
        if self._should_break_after_lift():
            print(f"🔄 Breaking out after lift phase - attempt failed")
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
            current_segment = self.trajectory_segments[0] if self.trajectory_segments else "unknown"
            print(f"🔍 DEBUG: Reached waypoint at step {self.step_num}, segment: {current_segment}")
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
                    print(f"🔄 Grasp failed - object distance: {distance:.3f}m, breaking out")
                    return True
                else:
                    print(f"✅ Grasp successful - object distance: {distance:.3f}m, continuing")
                    return False
            except:
                # If we can't check distance, assume failure and break out
                print(f"🔄 Cannot check grasp success, assuming failure and breaking out")
                return True
        
        # For all other phases (transport, place_descent, release), don't break out
        return False
    
    def _break_out_of_loop(self):
        """Break out of the current loop and signal for a new attempt."""
        # Mark the current strategy as failed
        if hasattr(self, '_current_strategy'):
            self._failed_strategies.add(self._current_strategy)
            print(f"❌ Marking strategy '{self._current_strategy}' as failed")
            print(f"📊 Failed strategies so far: {self._failed_strategies}")
        
        # Set a special flag to indicate we should break out
        self._should_break = True
        print("🔄 Setting break flag - will restart with new attempt")
        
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
            print(f"❌ Marking strategy '{self._current_strategy}' as failed")
            print(f"📊 Failed strategies so far: {self._failed_strategies}")
        
        # Set a special flag to indicate we should break out
        self._should_break = True
        print("🔄 Setting break flag - will restart with new attempt")
        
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
            
            if distance < 0.02:
                print(f"⚠️  [{stage_name}] WARNING: Cube overlapping with nut!")
            elif distance > 0.15:
                print(f"⚠️  [{stage_name}] WARNING: Cube too far from nut!")
            else:
                print(f"✅ [{stage_name}] Cube position is good")
                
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
                
                # Access simulation safely - use the same path as in generate_trajectory_from_scratch
                try:
                    # Try the path that works in generate_trajectory_from_scratch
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
                    print(f"🔍 CUBE POSITION CHECK: Distance between nut and cube: {distance:.4f}m")
                    if distance < 0.02:  # Less than 2cm apart
                        print(f"⚠️  WARNING: Cube is too close to nut! They might be overlapping!")
                    elif distance > 0.15:  # More than 15cm apart
                        print(f"⚠️  WARNING: Cube is too far from nut! Distance: {distance:.4f}m")
                    else:
                        print(f"✅ Cube position looks good - proper separation from nut")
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
        print(f"\n🔄 [LIFECYCLE] ========== EPISODE {ep_num} START ==========")
        env_seed = seed + ep_num
        env.seed(env_seed)
        print(f"🔄 [LIFECYCLE] Calling env.reset() for episode {ep_num}")
        obs = env.reset()
        print(f"🔄 [LIFECYCLE] env.reset() COMPLETE for episode {ep_num}")
        
        # Check cube position immediately after env.reset()
        try:
            sim = env.env.env.env.env.sim
            cube_body_id = sim.model.body_name2id('extra_cube_main')
            cube_pos_after_env_reset = sim.data.body_xpos[cube_body_id].copy()
            obj_body_id = env.env.env.env.env.obj_body_id
            nut_pos_after_env_reset = sim.data.body_xpos[obj_body_id['SquareNut']].copy()
            distance = np.linalg.norm(nut_pos_after_env_reset - cube_pos_after_env_reset)
            print(f"🔍 [LIFECYCLE] AFTER env.reset() - Nut: {nut_pos_after_env_reset}")
            print(f"🔍 [LIFECYCLE] AFTER env.reset() - Cube: {cube_pos_after_env_reset}")
            print(f"🔍 [LIFECYCLE] AFTER env.reset() - Distance: {distance:.4f}m")
        except Exception as e:
            print(f"🔍 [LIFECYCLE] Could not check positions after env.reset(): {e}")
        # Let physics settle briefly by commanding a hold-at-current-pose action
        try:
            for i in range(10):
                # Check cube position before each step
                if i == 0:  # Only check on first step to avoid spam
                    try:
                        sim = env.env.env.env.env.sim
                        cube_body_id = sim.model.body_name2id('extra_cube_main')
                        cube_pos_before_step = sim.data.body_xpos[cube_body_id].copy()
                        model_pos_before_step = sim.model.body_pos[cube_body_id].copy()
                        print(f"🔍 [PHYSICS] BEFORE env.step({i}):")
                        print(f"🔍 [PHYSICS]   sim.data.body_xpos[{cube_body_id}] = {cube_pos_before_step}")
                        print(f"🔍 [PHYSICS]   sim.model.body_pos[{cube_body_id}] = {model_pos_before_step}")
                        
                        # Check parent relationship
                        parent_id = sim.model.body_parentid[cube_body_id]
                        if parent_id != 0:
                            parent_pos = sim.data.body_xpos[parent_id].copy()
                            computed_abs = parent_pos + model_pos_before_step
                            print(f"🔍 [PHYSICS]   Parent[{parent_id}] at: {parent_pos}")
                            print(f"🔍 [PHYSICS]   Computed absolute: {computed_abs}")
                        
                    except Exception as e:
                        print(f"🔍 [PHYSICS] Could not check cube before step {i}: {e}")
                
                cur = env.env.env.env.get_observation()
                cur_pos = cur['robot0_eef_pos']
                cur_quat = cur['robot0_eef_quat']
                rotvec = R.from_quat(cur_quat).as_rotvec()
                hold = np.zeros((1, 7))
                hold[0, :3] = cur_pos
                hold[0, 3:6] = rotvec
                hold[0, 6] = -1.0  # keep gripper open
                
                print(f"🔍 [PHYSICS] Calling env.step({i}) with hold action...")
                obs, _, _, _ = env.step(hold)
                print(f"🔍 [PHYSICS] env.step({i}) COMPLETE")
                
                # Check cube position after each step
                if i == 0:  # Only check on first step to avoid spam
                    try:
                        sim = env.env.env.env.env.sim
                        cube_body_id = sim.model.body_name2id('extra_cube_main')
                        cube_pos_after_step = sim.data.body_xpos[cube_body_id].copy()
                        model_pos_after_step = sim.model.body_pos[cube_body_id].copy()
                        print(f"🔍 [PHYSICS] AFTER env.step({i}):")
                        print(f"🔍 [PHYSICS]   sim.data.body_xpos[{cube_body_id}] = {cube_pos_after_step}")
                        print(f"🔍 [PHYSICS]   sim.model.body_pos[{cube_body_id}] = {model_pos_after_step}")
                        
                        # Check if model position changed during env.step
                        if np.allclose(model_pos_before_step, model_pos_after_step, atol=1e-6):
                            print(f"🔍 [PHYSICS] ✅ Model position unchanged during env.step()")
                        else:
                            print(f"🔍 [PHYSICS] ❌ Model position CHANGED during env.step()!")
                            print(f"🔍 [PHYSICS]     Before: {model_pos_before_step}")
                            print(f"🔍 [PHYSICS]     After:  {model_pos_after_step}")
                        
                        # *** KEY TEST: Check if qpos approach survives env.step() ***
                        print(f"🔍 [PHYSICS] *** TESTING: Does qpos approach survive env.step()? ***")
                        
                        # Check qpos after env.step()
                        cube_dofadr = sim.model.body_dofadr[cube_body_id]
                        cube_dofnum = sim.model.body_dofnum[cube_body_id]
                        qpos_after_step = sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum].copy()
                        print(f"🔍 [PHYSICS]   qpos after env.step(): {qpos_after_step}")
                        
                        # Extract position from qpos (format: [?, ?, x, y, z, ?])
                        qpos_position = qpos_after_step[2:5]  # [x, y, z]
                        print(f"🔍 [PHYSICS]   Position from qpos[2:5]: {qpos_position}")
                        print(f"🔍 [PHYSICS]   Position from body_xpos: {cube_pos_after_step}")
                        
                        # Check if qpos and body_xpos are consistent
                        if np.allclose(qpos_position, cube_pos_after_step, atol=1e-6):
                            print(f"🔍 [PHYSICS] ✅ qpos and body_xpos are consistent")
                        else:
                            print(f"🔍 [PHYSICS] ❌ qpos and body_xpos are INCONSISTENT!")
                            print(f"🔍 [PHYSICS]     qpos says: {qpos_position}")
                            print(f"🔍 [PHYSICS]     body_xpos says: {cube_pos_after_step}")
                        
                        # Compare with expected position from AffordanceCube
                        expected_pos = np.array([0.00571801, 0.18519657, 0.89])  # Updated target from debug
                        if np.allclose(cube_pos_after_step, expected_pos, atol=0.01):
                            print(f"🔍 [PHYSICS] ✅ SUCCESS! Cube position survived env.step()!")
                            print(f"🔍 [PHYSICS] ✅ qpos approach is WORKING!")
                        else:
                            print(f"🔍 [PHYSICS] ❌ FAILED! Cube position was reset during env.step()")
                            print(f"🔍 [PHYSICS] ❌ Expected: ~{expected_pos}")
                            print(f"🔍 [PHYSICS] ❌ Got:      {cube_pos_after_step}")
                            
                            # Check if it's just physics simulation (small movement)
                            distance_from_expected = np.linalg.norm(cube_pos_after_step - expected_pos)
                            if distance_from_expected < 0.05:  # Within 5cm
                                print(f"🔍 [PHYSICS] ⚠️  Small movement detected - likely physics simulation")
                                print(f"🔍 [PHYSICS] ⚠️  Distance: {distance_from_expected:.4f}m")
                            else:
                                print(f"🔍 [PHYSICS] ❌ Large movement - likely being reset by something else")
                                print(f"🔍 [PHYSICS] ❌ Distance: {distance_from_expected:.4f}m")
                        
                        # Check distance from nut
                        try:
                            obj_body_id = env.env.env.env.env.obj_body_id
                            nut_pos_after = sim.data.body_xpos[obj_body_id['SquareNut']].copy()
                            distance_after = np.linalg.norm(nut_pos_after[:2] - cube_pos_after_step[:2])
                            print(f"🔍 [PHYSICS]   Distance from nut after env.step(): {distance_after:.4f}m")
                            
                            if distance_after >= 0.1:
                                print(f"🔍 [PHYSICS] ✅ Distance is good (>= 0.1m)")
                            else:
                                print(f"🔍 [PHYSICS] ❌ Distance too small (< 0.1m)")
                        except Exception as e:
                            print(f"🔍 [PHYSICS] Could not check distance: {e}")
                        
                    except Exception as e:
                        print(f"🔍 [PHYSICS] Could not check cube after step {i}: {e}")
        except Exception:
            pass
        print(f"🔄 [LIFECYCLE] Calling policy.reset()")
        policy.reset()
        print(f"🔄 [LIFECYCLE] policy.reset() COMPLETE")
        
        # Check cube position immediately after policy.reset()
        try:
            sim = env.env.env.env.env.sim
            cube_body_id = sim.model.body_name2id('extra_cube_main')
            cube_pos_after_policy_reset = sim.data.body_xpos[cube_body_id].copy()
            obj_body_id = env.env.env.env.env.obj_body_id
            nut_pos_after_policy_reset = sim.data.body_xpos[obj_body_id['SquareNut']].copy()
            distance = np.linalg.norm(nut_pos_after_policy_reset - cube_pos_after_policy_reset)
            print(f"🔍 [LIFECYCLE] AFTER policy.reset() - Nut: {nut_pos_after_policy_reset}")
            print(f"🔍 [LIFECYCLE] AFTER policy.reset() - Cube: {cube_pos_after_policy_reset}")
            print(f"🔍 [LIFECYCLE] AFTER policy.reset() - Distance: {distance:.4f}m")
            
            if distance < 0.1:
                print(f"❌ [LIFECYCLE] WARNING: Cube too close after policy.reset()!")
            else:
                print(f"✅ [LIFECYCLE] Cube position looks good after policy.reset()")
        except Exception as e:
            print(f"🔍 [LIFECYCLE] Could not check positions after policy.reset(): {e}")
        
        episode_trajectory = {"obs": [], "actions": []}
        success = False
        attempt = 0
        
        # Try up to 5 attempts within the same episode
        while not success and attempt < 5:
            print(f"🎬 Episode {ep_num}, Attempt {attempt + 1}/5")
            print(f"🔍 Current robot position: {env.env.env.env.get_observation()['robot0_eef_pos']}")
            
            # Update debug info for attempt start
            if hasattr(env.env, 'set_debug_info'):
                env.env.set_debug_info(
                    mode="Grasping",
                    grasp_position=getattr(policy, '_current_grasp_location', 'Unknown'),
                    attempt=f"{attempt + 1}/5"
                )
            
            # Generate trajectory for this attempt
            if attempt > 0:
                print(f"🔄 Attempt {attempt + 1}: Trying new strategy...")
                # Try new strategy without resetting environment
                if not policy.try_new_strategy():
                    print("❌ No more attempts available")
                    break
                print(f"🔄 New strategy set: {getattr(policy, '_current_grasp_location', 'Unknown')}")
            else:
                # First attempt - already set up in policy.reset()
                print(f"🎯 First attempt: {getattr(policy, '_current_grasp_location', 'Unknown')}")
                pass
            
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
                    print(f"🔄 Breaking out of attempt {attempt + 1} - will restart with new attempt")
                    policy._should_break = False  # Reset the flag
                    break
                
                # The original predict_action already returns the correct format
                obs, reward, done, info = env.step(action)
                
                episode_trajectory["obs"].append(obs.copy())
                episode_trajectory["actions"].append(action.copy())
                
                step_count += 1
                
                # Check for success using environment reward (same as expert_demo.py)
                if reward >= 1.0:
                    print(f"✅ SUCCESS - Attempt {attempt + 1} completed")
                    success = True
                    break
                
                # Old failure detection logic removed - now handled by _should_break_after_lift() method
                
                # Check if we've completed the trajectory (both recovery and main)
                # Exit the execution loop when the main trajectory is complete
                if len(policy.trajectory) == 0:
                    print(f"🎯 Main trajectory completed for attempt {attempt + 1}")
                    break
            
            if not success:
                print(f"❌ FAILED - Attempt {attempt + 1} completed")
                print("🔄 Retrying with new strategy...")
            
            attempt += 1
        
        if success:
            print(f"🎉 Episode {ep_num} completed successfully!")
        else:
            print(f"💥 Episode {ep_num} failed after {attempt} attempts")
        
        # Save episode trajectory
        trajectories.append(episode_trajectory)
        
        # Save GIF
        if hasattr(env.env, 'gif_recorder') and env.env.gif_recorder is not None:
            env.env.gif_recorder.stop()
            print(f"✅ GIF saved: {filename}")

    # Save trajectories
    output_path = output_dir / "trajectories.hdf5"
    with h5py.File(output_path, 'w') as f:
        for i, traj in enumerate(trajectories):
            grp = f.create_group(f"traj_{i}")
            grp.create_dataset("obs", data=np.array(traj["obs"]))
            grp.create_dataset("actions", data=np.array(traj["actions"]))

    print(f"\n🎯 Collected {len(trajectories)} trajectories")
    print(f"📁 Saved to: {output_path}")

if __name__ == '__main__':
    main()
