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


NUM_EPISODES = 5

# Demo: 0.032 and 0.07
SIDE_OFFSET = 0.032
HANDLE_OFFSET = 0.07

# Fix imports by adding root directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
from diffusion_policy.gym_util.sync_vector_env import SyncVectorEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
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

# from custom_tasks.patch_square_environment import *  # noqa: F401,F403

def create_env():
    # create a single environment using the same approach as expert_demo.py
    dev = True
    cam_h = 84 if not dev else 640
    cam_w = 84 if not dev else 640

    env_meta = {'env_name': 'NutAssemblySquare', 'type': 1, 'env_kwargs': {'has_renderer': True, 'has_offscreen_renderer': True, 'ignore_done': True, 'use_object_obs': True, 'use_camera_obs': False, 'control_freq': 20, 'controller_configs': {'type': 'OSC_POSE', 'input_max': 1, 'input_min': -1, 'output_max': [0.05, 0.05, 0.05, 0.5, 0.5, 0.5], 'output_min': [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5], 'kp': 150, 'damping': 1, 'impedance_mode': 'fixed', 'kp_limits': [0, 300], 'damping_limits': [0, 10], 'position_limits': None, 'orientation_limits': None, 'uncouple_pos_ori': True, 'control_delta': False, 'interpolation': None, 'ramp_ratio': 0.0059}, 'robots': ['Panda'], 'camera_depths': False, 'camera_heights': 84, 'camera_widths': 84, 'reward_shaping': False}}
    obs_keys = ['object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos']

    env = robomimic_lowdim_create_env(env_meta, obs_keys)

    fps = 10
    crf = 22
    robosuite_fps = 20
    steps_per_render = max(robosuite_fps // fps, 1)
    env_n_obs_steps = 1
    env_n_action_steps = 1
    max_steps = 1000

    env = MultiStepWrapper(
            VideoRecordingWrapper(
                RobomimicLowdimWrapper(
                    env=env,
                    obs_keys=obs_keys,
                    init_state=None,
                    render_hw=[cam_h, cam_w],
                    render_camera_name='agentview'
                ),
                video_recoder=VideoRecorder.create_h264(
                    fps=fps,
                    codec='h264',
                    input_pix_fmt='rgb24',
                    crf=crf,
                    thread_type='FRAME',
                    thread_count=1
                ),
                file_path=None,
                steps_per_render=steps_per_render
            ),
            n_obs_steps=env_n_obs_steps,
            n_action_steps=env_n_action_steps,
            max_episode_steps=max_steps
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
        self._failed_strategies = set()  # Reset failed strategies for new episode
        
        # Get cube/cylinder placement side to ensure first attempt fails
        self._cube_placement_side = None
        try:
            # Try to get cube/cylinder placement side from environment
            if hasattr(self.env, 'env') and hasattr(self.env.env, 'env') and hasattr(self.env.env.env, 'env'):
                base_env = self.env.env.env.env.env
                if hasattr(base_env, 'get_cube_placement_side'):
                    self._cube_placement_side = base_env.get_cube_placement_side()
                    print(f"🎯 CUBE PLACEMENT: Cube placed on '{self._cube_placement_side}' side - will force this strategy for first attempt")
                elif hasattr(base_env, 'get_cylinder_placement_side'):
                    self._cube_placement_side = base_env.get_cylinder_placement_side()
                    print(f"🎯 CYLINDER PLACEMENT: Cylinder placed on '{self._cube_placement_side}' side - will force this strategy for first attempt")
                else:
                    print(f"⚠️ No placement side method found in environment")
        except Exception as e:
            print(f"⚠️ Could not get obstacle placement side: {e}")
        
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
        # Use the unified trajectory generation function
        return self.generate_trajectory(is_initial=True, forced_grasp_location=self._cube_placement_side)

    def generate_recovery_behavior(self, *, warmup_steps: int = 20, next_strategy: str = None):
        """
        Rebuild the whole expert plan and splice a short 'bridge' from the current EEF pose
        to the first approach waypoint. No separate recovery queue needed.
        """
        
        # 1) Read current EEF pose from sim
        obs = self.env.env.env.env.get_observation()
        cur_pos = obs['robot0_eef_pos'].copy()
        cur_quat = obs['robot0_eef_quat'].copy()
        # cur_euler = R.from_quat(cur_quat).as_euler('xyz')
        # cur_euler = np.array([cur_euler[0], cur_euler[1], cur_euler[2]])

        # safety: clamp Z up a bit if under the table; optional
        cur_pos[2] = max(cur_pos[2], 0.05)

        # 2) Optionally force a specific grasp strategy (or leave your random logic)
        if next_strategy is not None:
            self.grasp_location = next_strategy
            self._current_strategy = next_strategy

        # 3) Rebuild the canonical main trajectory starting at t=0 (your existing method)
        self.generate_subsequent_trajectory()

        # 4) Adjust timing! Since the bridge already handles the approach phase
        if not self.trajectory:
            print(f"⚠️ [RECOVERY] No trajectory found - cannot generate recovery behavior")
            return False

        t_first_wp = self.trajectory[0]['t'] # shoud be 50
        assert t_first_wp == 50, f"⚠️ [RECOVERY] First waypoint should be at t=50, but is at t={t_first_wp}"
        # print(f"First waypoint is at t={t_first_wp}")

        first_wp_action = self.trajectory[0]['action'].copy()

        self.trajectory.pop(0)
        # print(f"Popped first waypoint.")

        t_second_wp = self.trajectory[0]['t'] # should be 100
        # print(f"Second waypoint is at t={t_second_wp}")
        time_adjusted_trajectory = []
        for item in self.trajectory:
            new_time = item['t'] - t_first_wp
            if new_time < 0:
                new_time = 0
            time_adjusted_trajectory.append({"t": new_time, "action": item['action']})

        # if time_adjusted_trajectory:
        #     print(f"Time adjusted trajectory: {time_adjusted_trajectory}")
        # else:
        #     print(f"No time adjusted trajectory found")


        # 5) Build a 2-point bridge in front:
        #    wp0 = current pose (open gripper), wp1 = first approach (open gripper) at t=warmup_steps
        perfect_ori = np.array([0., 3.14159, 3.14159/2])
        bridge_start = np.concatenate([cur_pos, perfect_ori, np.array([-1.0])])
        bridge_goal  = first_wp_action
        bridge_goal[6] = -1.0  # open during approach

        bridge = [
            {"t": 0,                 "action": bridge_start},
            {"t": warmup_steps,      "action": bridge_goal  }
        ]
        
        # Ensure we have a proper time difference for interpolation
        if warmup_steps <= 1:
            warmup_steps = 2
            bridge[1]["t"] = warmup_steps

        # print(f"Self trajectory before: {self.trajectory}")

        # # Pop the first waypoint since the bridge already goes there
        # self.trajectory.pop(0)

        # print(f"Removed first waypoint from self trajectory: {self.trajectory}")

        # 5) Shift all your existing waypoints by +warmup_steps
        shifted = []
        for item in time_adjusted_trajectory:
            shifted.append({"t": item["t"] + warmup_steps, "action": item["action"]})

        # 6) Replace trajectory with bridge + shifted original
        self.trajectory = bridge + shifted

        # print(f"DEBUG PAUSE: Final trajectory constructed. Length = {len(self.trajectory)}")
        # print(f"DEBUG PAUSE: Final trajectory waypoints (first 5):")
        # for i in range(min(5, len(self.trajectory))):
        #      print(f"  [{i}] t={self.trajectory[i]['t']}")


        # 7) Fix segments: Pop the first segment label *BEFORE* prepending the bridge
        # print(f"DEBUG PAUSE: Segments before pop: len={len(self.trajectory_segments)}, first={self.trajectory_segments[0] if self.trajectory_segments else 'N/A'}")        # Fix segments: prepend two 'approach' labels, then keep yours
        if self.trajectory_segments:
            self.trajectory_segments.pop(0)
        # print(f"DEBUG PAUSE: Segments after pop: len={len(self.trajectory_segments)}, first={self.trajectory_segments[0] if self.trajectory_segments else 'N/A'}")


        self.trajectory_segments = (["approach", "approach"] + self.trajectory_segments)
        # print(f"DEBUG PAUSE: Final segments list: len={len(self.trajectory_segments)}, first={self.trajectory_segments[0] if self.trajectory_segments else 'N/A'}")

        # 8) Reset interpolator & noise state so parent.predict_action() smoothly interpolates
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
        
        # Remove failed strategies from available strategies
        available_strategies = [s for s in available_strategies if s not in self._failed_strategies]
        print(f"🔍 [STRATEGY] Available strategies: {available_strategies}")
        print(f"🔍 [STRATEGY] Failed strategies: {list(self._failed_strategies)}")

        if len(available_strategies) == 0:
            print(f"⚠️ [STRATEGY] All strategies have failed, resetting failed strategies")
            available_strategies = ["handle", "right", "left"] # reset to all strategies
            self._failed_strategies.clear()
        
        next_strategy = random.choice(available_strategies)
        print(f"🔍 [TRAJECTORY] Next strategy: {next_strategy}")
        
        # Soft restart with recovery behavior right here — no environment reset
        return self.generate_recovery_behavior(warmup_steps=20, next_strategy=next_strategy)
    
    def generate_trajectory(self, is_initial=False, forced_grasp_location=None):
        """Unified trajectory generation function based on generate_subsequent_trajectory() logic."""
        # print(f"🔍 [TRAJECTORY] ===== TRAJECTORY GENERATION START =====")
        print(f"🔍 [TRAJECTORY] is_initial: {is_initial}, forced_grasp_location: {forced_grasp_location}")
        
        # Use sim state like the original (robust and unambiguous)
        nut_pos = self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.obj_body_id['SquareNut']]
        nut_ori = self.env.env.env.env.env.sim.data.body_xmat[self.env.env.env.env.env.obj_body_id['SquareNut']].reshape(3, 3)
        nut_rot = R.from_matrix(nut_ori).as_euler('xyz')[2]
        
        # print(f"🔍 [TRAJECTORY] Nut position: {nut_pos}, rotation: {nut_rot}")
        
        # Get peg position
        peg_pos = np.array(self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.peg1_body_id])
        # print(f"🔍 [TRAJECTORY] Peg position: {peg_pos}")
        
        # Determine grasp location based on context
        if is_initial and forced_grasp_location:
            # For initial trajectory, use forced location (cube/cylinder placement side)
            grasp_location = forced_grasp_location
            print(f"🎯 [TRAJECTORY] Using forced grasp location: {grasp_location}")
            print(f"🎯 [TRAJECTORY] This matches the obstacle placement side - first attempt will use this strategy")
        elif is_initial:
            # For initial trajectory, use random selection
            if self.enable_modes:
                grasp_location = random.choice(['handle', 'right', 'left'])
            else:
                grasp_location = 'handle'
            print(f"🎯 [TRAJECTORY] Random initial grasp location: {grasp_location}")
        else:
            # For subsequent trajectories, use strategy selection logic
            grasp_location = getattr(self, 'grasp_location', 'right')  # Default to 'right' if not set
            
            # If this strategy has failed before, try a different one
            if grasp_location in self._failed_strategies:
                print(f"🔄 [TRAJECTORY] Strategy '{grasp_location}' has failed before, trying a different approach...")
                # Try different strategies in order of preference
                available_strategies = ['handle', 'right', 'left']
                for strategy in available_strategies:
                    if strategy not in self._failed_strategies:
                        grasp_location = strategy
                        print(f"🔄 [TRAJECTORY] Switching to strategy: {grasp_location}")
                        break
                else:
                    print(f"⚠️ [TRAJECTORY] All strategies have been tried, using original: {grasp_location}")
        
        # Store the current strategy for potential failure tracking
        self._current_strategy = grasp_location
        self.grasp_location = grasp_location
        
        print(f"🔍 [TRAJECTORY] Grasp location: {grasp_location}")
        
        # Calculate grasp rotation (exact same logic as expert_demo.py)
        # print(f"🔍 [TRAJECTORY] Nut rotation details:")
        # print(f"🔍 [TRAJECTORY]   nut_rot: {nut_rot:.4f} rad ({np.degrees(nut_rot):.1f}°)")
        # print(f"🔍 [TRAJECTORY]   nut_pos: {nut_pos}")
        

        ########
        # Pick Rot calculation
        ########

        swap_side = False
        
        if -np.pi/2 < nut_rot < np.pi/2:
            pick_rot = nut_rot
            angle = 0
            # Case where left/right need to be swapped!
            swap_side = True
            print(f"[🐞 BUG HUNT] Swapping side because nut_rot is between -pi/2 and pi/2")
        elif nut_rot > np.pi/2:
            pick_rot = nut_rot - np.pi
            angle = np.pi
        else:
            pick_rot = nut_rot + np.pi
            angle = np.pi

        if swap_side:
            if grasp_location == 'left':
                grasp_location = 'right'
            elif grasp_location == 'right':
                grasp_location = 'left'
            # print(f"[🐞 BUG HUNT] After swap, GRASP LOCATION is now {grasp_location}, but strategy is still {self._current_strategy}")

        
        # print(f"🔍 [TRAJECTORY] Calculated pick_rot: {pick_rot:.4f} rad ({np.degrees(pick_rot):.1f}°)")
        # print(f"🔍 [TRAJECTORY] Calculated angle: {angle:.4f} rad ({np.degrees(angle):.1f}°)")
        
        # Calculate grasp position (exact same as expert_demo.py)
        grasp_pos = nut_pos.copy()
        grasp_pos[2] -= 0.062
        
        # FORCE FIRST ATTEMPT TO FAIL: Add large offset to initial grasp
        # if is_initial:
        #     print(f"🎯 [TRAJECTORY] FORCING FIRST ATTEMPT TO FAIL - Adding large offset!")
        #     # Add a large offset to make the grasp miss completely
        #     grasp_pos[0] += 0.15  # 15cm offset in X direction
        #     grasp_pos[1] += 0.15  # 15cm offset in Y direction
        #     print(f"🎯 [TRAJECTORY] Original grasp_pos: {nut_pos - np.array([0, 0, 0.062])}")
        #     print(f"🎯 [TRAJECTORY] Modified grasp_pos: {grasp_pos}")
        
        # DO NOT calculate above_nut_pos here; do it after grasp_pos is final
        # above_nut_pos = grasp_pos.copy()
        # above_nut_pos[2] += .2
        
        above_peg_pos = peg_pos.copy()
        above_peg_pos[2] += .25
        
        offset1 = SIDE_OFFSET
        offset2 = HANDLE_OFFSET

        # print(f"🔍 [PEG DEBUG]   Base peg position: {peg_pos}")
        
        # *** DEBUG: Show grasp position calculations ***
        # print(f"🔍 [TRAJECTORY] Grasp position calculations for '{grasp_location}':")
        # print(f"🔍 [TRAJECTORY]   Base nut_pos: {nut_pos}")
        # print(f"🔍 [TRAJECTORY]   offset1 (SIDE_OFFSET): {offset1}")
        # print(f"🔍 [TRAJECTORY]   offset2 (HANDLE_OFFSET): {offset2}")
        # print(f"🔍 [TRAJECTORY]   pick_rot: {pick_rot:.4f} rad ({np.degrees(pick_rot):.1f}°)")
        
        if grasp_location == 'handle':
            above_peg_pos[0] += 0.02 # Drop the peg closer to the end
            above_peg_pos[1] += offset2
            grasp_pos[1] += offset2 * np.sin(nut_rot)  # Use fresh nut_rot, not self.nut_rot
            grasp_pos[0] += offset2 * np.cos(nut_rot)  # Use fresh nut_rot, not self.nut_rot
            # print(f"🔍 [PEG DEBUG]   Handle calculation:")
            # print(f"🔍 [PEG DEBUG]   Above peg position: {above_peg_pos}")
        elif grasp_location == 'left':
            grasp_pos[1] -= offset1 * np.cos(pick_rot)
            grasp_pos[0] += offset1 * np.sin(pick_rot)
            # print(f"🔍 [TRAJECTORY]   Left calculation:")
            # print(f"🔍 [TRAJECTORY]     Y offset: -{offset1 * np.cos(pick_rot):.4f} = -{offset1:.4f} * {np.cos(pick_rot):.4f}")
            # print(f"🔍 [TRAJECTORY]     X offset: +{offset1 * np.sin(pick_rot):.4f} = +{offset1:.4f} * {np.sin(pick_rot):.4f}")
        elif grasp_location == 'right':
            grasp_pos[1] += offset1 * np.cos(pick_rot)
            grasp_pos[0] -= offset1 * np.sin(pick_rot)
            # print(f"🔍 [TRAJECTORY]   Right calculation:")
            # print(f"🔍 [TRAJECTORY]     Y offset: +{offset1 * np.cos(pick_rot):.4f} = +{offset1:.4f} * {np.cos(pick_rot):.4f}")
            # print(f"🔍 [TRAJECTORY]     X offset: -{offset1 * np.sin(pick_rot):.4f} = -{offset1:.4f} * {np.sin(pick_rot):.4f}")

        # print(f"🔍 [TRAJECTORY] Final grasp_pos: {grasp_pos}")
        # print(f"🔍 [TRAJECTORY] Above peg_pos: {above_peg_pos}")
        
        if (grasp_location == 'right' and angle == 0) or (grasp_location == 'left' and angle == np.pi):
            # print(f"🔍 [PEG DEBUG]   Right/Left calculation:")
            # print(f"🔍 [PEG DEBUG]   Above peg position: {above_peg_pos}")
            above_peg_pos[0] -= offset1
        elif (grasp_location == 'left' and angle == 0) or (grasp_location == 'right' and angle == np.pi):
            # print(f"🔍 [PEG DEBUG]   Right/Left calculation:")
            # print(f"🔍 [PEG DEBUG]   Above peg position: {above_peg_pos}")
            above_peg_pos[0] += offset2

        print(f"🐞 BUG HUNT (is_initial: {is_initial}) 🐞")
        print(f"  Current Strategy: {self._current_strategy}")
        print(f"  Grasp location:   {grasp_location}")
        print(f"  Nut Rotation:     nut_rot={nut_rot:.4f} rad")
        print(f"  Grasp Angle:      pick_rot={pick_rot:.4f} rad")
        print(f"  Base Grasp Pos:   {nut_pos - np.array([0, 0, 0.062])}")
        print(f"  Final Grasp Pos:  {grasp_pos}")
        print(f"🐞" + "="*30 + "🐞")
        
        # Calculate above nut pos after grasp pos is final!
        above_nut_pos = grasp_pos.copy()
        above_nut_pos[2] += .2

        # When to release the peg, just 10cm lower than above_peg_pos
        top_peg_pos = above_peg_pos.copy()
        top_peg_pos[2] -= 0.10
        # print(f"🔍 [PEG DEBUG]   Top peg position: {top_peg_pos}")

        
        # print(f"🔍 [TRAJECTORY] Final positions calculated:")
        # print(f"🔍 [TRAJECTORY]   grasp_pos: {grasp_pos}")
        # print(f"🔍 [TRAJECTORY]   above_nut_pos: {above_nut_pos}")
        # print(f"🔍 [TRAJECTORY]   above_peg_pos: {above_peg_pos}")
        
        # Generate trajectories starting from t=50 (same as expert_demo)
        self.trajectory = []
        self.trajectory_segments = []
        
        t = 50  # Matches expert_demo.py starting time
        # print(f"🔍 [TRAJECTORY] Starting trajectory at t={t} (matches expert_demo)")
        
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
        
        # # This will show the raw, un-bridged trajectory
        # print(f"  Trajectory Waypoint 0: t={self.trajectory[0]['t']}, pos={self.trajectory[0]['action'][:3]}")
        # print(f"  Trajectory Waypoint 1: t={self.trajectory[1]['t']}, pos={self.trajectory[1]['action'][:3]}")
        # print(f"\n")

        # Set interpolation bookkeeping
        if is_initial:
            # For initial trajectory, start interpolating from the CURRENT EEF pose at t=0
            cur = self.env.env.env.env.get_observation()
            cur_xyz = cur['robot0_eef_pos']
            self.last_t = 0
            self.last_action = np.concatenate([cur_xyz, np.array([0., 3.14159, 3.14159/2, 0.])])
            self.step_num = 0
        else:
            # For subsequent trajectories, keep starting at the first waypoint (soft-restart may prepend a bridge)
            if len(self.trajectory) > 0:
                self.last_t = self.trajectory[0]['t']
                self.last_action = self.trajectory[0]['action'].copy()
        
        # Store trajectory waypoints for noise injection
        self.trajectory_waypoints = [item["action"] for item in self.trajectory]
        
        # Initialize missing attributes from parent's reset method
        self.noise_injector.reset()
        self.actions_history = []
        
        # step_num already set appropriately above for initial; ensure defined
        if not is_initial:
            self.step_num = 0

    def generate_subsequent_trajectory(self):
        """Generate a fresh trajectory starting from t=0 instead of t=50."""
        return self.generate_trajectory(is_initial=False)
    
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

        # if self.step_num <= 5 or (self.step_num >= 48 and self.step_num <= 52) or (self.step_num >= 18 and self.step_num <= 22):
        #     print(f"🔍🔍🔍🔍🔍🔍🔍🔍🔍 EXECUTING TRAJECTORY 🔍🔍🔍🔍🔍🔍🔍🔍🔍")
        #     print(f"[EXECUTE att={self._attempt_count+1} t={self.step_num}] last_t={self.last_t} | next_t={self.trajectory[0]['t']} | time_diff={self.trajectory[0]['t'] - self.last_t}")
        #     print(f"    Interpolating from: {self.last_action[:3]}")
        #     print(f"    Interpolating to:   {self.trajectory[0]['action'][:3]}")
        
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
        time_diff = self.trajectory[0]["t"] - self.last_t
        if time_diff == 0:
            # If time difference is zero, use the next waypoint directly
            action = self.trajectory[0]['action']
        else:
            action = self.last_action + (self.trajectory[0]['action'] - self.last_action)*(self.step_num - self.last_t)/time_diff
        
        # Apply noise if enabled (exact same as expert_demo.py)
        if self.noise_injector.enabled and len(self.actions_history) > 0:
            max_steps = 1050  # Maximum steps from the environment setup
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
            print(f"🔄 [STRATEGY] Marking strategy '{self._current_strategy}' as failed")
            print(f"🔄 [STRATEGY] Failed strategies now: {list(self._failed_strategies)}")
        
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
    
@click.command()
@click.option('-o', '--output_dir', default=f'eval/recovery/{datetime.now().strftime("%m%d_%H%M%S")}')
@click.option('-d', '--device', default='cuda:0')
@click.option('-n', '--num_episodes', type=int, default=NUM_EPISODES)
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
        
        # Set up video recording for the entire episode
        filename = pathlib.Path(output_dir).joinpath(f"vids/episode{ep_num}_recovery.mp4")
        filename.parent.mkdir(parents=False, exist_ok=True)
        filename = str(filename)
        env.env.file_path = filename
        assert isinstance(env.env, VideoRecordingWrapper)
        env.env.video_recoder.stop()
        
        # Reset environment and policy
        env_seed = seed + ep_num
        env.seed(env_seed)
        obs = env.reset()
        policy.reset()
        
        episode_trajectory = {"obs": [], "actions": []}
        success = False
        attempt = 0
        
        # Try up to 5 attempts within the same episode
        while not success and attempt < 5:
            print(f"\n🚀 [ATTEMPT {attempt + 1}/5] Starting new attempt...")
            
            # Generate trajectory for this attempt
            if attempt > 0:
                print(f"🔄 [ATTEMPT {attempt + 1}] Trying new strategy without resetting environment...")
                # Try new strategy without resetting environment
                if not policy.try_new_strategy():
                    print(f"❌ [ATTEMPT {attempt + 1}] No more strategies available, breaking...")
                    break
                print(f"✅ [ATTEMPT {attempt + 1}] New strategy selected: {policy._current_strategy}")
                print(f"🎯 [STRATEGY] Attempting to grasp from '{policy._current_strategy}' side")
            else:
                print(f"🎯 [ATTEMPT {attempt + 1}] Using initial trajectory")
                if hasattr(policy, '_cube_placement_side') and policy._cube_placement_side:
                    print(f"🎯 [STRATEGY] First attempt will use '{policy._cube_placement_side}' strategy (matches obstacle placement)")
                else:
                    print(f"🎯 [STRATEGY] First attempt using random strategy")
            
            # Execute the trajectory
            step_count = 0
            max_steps = 1000  # Same as expert_demo.py to allow for full trajectory
            
            for step in range(max_steps):
                # Print progress every 50 steps
                if step % 50 == 0:
                    current_segment = policy.get_current_segment()
                    print(f"📊 [ATTEMPT {attempt + 1}] Step {step}/{max_steps}, Segment: {current_segment}")
                
                action = policy.predict_action(obs)
                
                # Check if we should break out and restart with new attempt
                if hasattr(policy, '_should_break') and policy._should_break:
                    print(f"🔄 [ATTEMPT {attempt + 1}] Breaking out at step {step} - strategy failed, trying new approach...")
                    policy._should_break = False  # Reset the flag
                    break
                
                # The original predict_action already returns the correct format
                obs, reward, done, info = env.step(action)
                
                episode_trajectory["obs"].append(obs.copy())
                episode_trajectory["actions"].append(action.copy())
                
                step_count += 1
                
                # Check for success using environment reward (same as expert_demo.py)
                if reward >= 1.0:
                    print(f"🎉 [ATTEMPT {attempt + 1}] SUCCESS! Reward: {reward}")
                    success = True
                    break
                
                # Check if we've completed the trajectory (both recovery and main)
                # Exit the execution loop when the main trajectory is complete
                if len(policy.trajectory) == 0:
                    print(f"📋 [ATTEMPT {attempt + 1}] Trajectory completed at step {step}")
                    break
            
            attempt += 1
        
        if success:
            print(f"✅ Episode {ep_num} completed successfully in {attempt} attempts!")
        else:
            print(f"❌ Episode {ep_num} failed after {attempt} attempts")
            print(f"📊 Failed strategies: {list(policy._failed_strategies)}")
        
        # Save episode trajectory
        trajectories.append(episode_trajectory)
        
        # Save video
        if hasattr(env.env, 'video_recoder') and env.env.video_recoder is not None:
            env.env.video_recoder.stop()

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