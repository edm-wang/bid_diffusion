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

from diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
from diffusion_policy.gym_util.sync_vector_env import SyncVectorEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
from diffusion_policy.gym_util.gif_recording_wrapper import GIFRecordingWrapper
from diffusion_policy.gym_util.debug_gif_recording_wrapper import DebugGIFRecordingWrapper
from diffusion_policy.real_world.gif_recorder import GIFRecorder
from diffusion_policy.real_world.debug_gif_recorder import DebugGIFRecorder
from diffusion_policy.model.common.rotation_transformer import RotationTransformer

from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper

from scipy.spatial.transform import Rotation as R

from diffusion_policy.env_runner.robomimic_lowdim_runner import create_env as robomimic_lowdim_create_env

# Import exact classes from expert_demo.py
from expert_demo import NoiseInjector, SquareSideScriptedPolicy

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
        
        # Initialize with same parameters as original
        super().__init__(env, enable_modes=enable_modes, enable_noise=enable_noise, **kwargs)

    def reset(self):
        """Reset for new episode - use original reset logic."""
        self._attempt_count = 0
        # Call parent reset to get original trajectory generation
        super().reset()
        
        # Store the initial gripper position for recovery
        initial_obs = self.env.env.env.env.get_observation()
        self.initial_gripper_pos = initial_obs['robot0_eef_pos'].copy()
        self.initial_gripper_quat = initial_obs['robot0_eef_quat'].copy()
        self.initial_gripper_rot = R.from_quat(self.initial_gripper_quat).as_euler('xyz')[2]
        
        print(f"🔄 Stored initial gripper position: {self.initial_gripper_pos}")
        
        # Update debug info
        self._update_debug_info()

    def try_new_strategy(self):
        """Try a new grasping strategy without resetting the environment"""
        self._attempt_count += 1
        
        if self._attempt_count >= self._max_attempts:
            return False  # No more attempts allowed
            
        print(f"🔄 Retrying with new strategy...")
        print(f"🔍 DEBUG: Before reset - step_num: {getattr(self, 'step_num', 'NOT_SET')}, trajectory length: {len(getattr(self, 'trajectory', []))}")
        
        # Reset the main trajectory completely (like the original reset)
        # Reset the trajectory and step counter manually
        print(f"🔍 DEBUG: Resetting trajectory and step_num...")
        self.trajectory = []
        self.trajectory_segments = []
        self.step_num = 0
        self.last_t = 0
        
        print(f"🔍 DEBUG: After reset - step_num: {self.step_num}, trajectory length: {len(self.trajectory)}")
        
        # Reset noise injector
        if hasattr(self, 'noise_injector'):
            print(f"🔍 DEBUG: Resetting noise injector...")
            self.noise_injector.reset()
        
        # Reset actions history
        if hasattr(self, 'actions_history'):
            print(f"🔍 DEBUG: Resetting actions history...")
            self.actions_history = []
        
        # Then generate the new strategy trajectory
        print(f"🔍 DEBUG: About to call generate_trajectory()...")
        self.generate_trajectory_from_scratch()
        print(f"🔍 DEBUG: After generate_trajectory() - step_num: {self.step_num}, trajectory length: {len(self.trajectory)}")
        
        # Print first few trajectory waypoints for debugging
        if len(self.trajectory) > 0:
            print(f"🔍 DEBUG: First 3 trajectory waypoints:")
            for i, waypoint in enumerate(self.trajectory[:3]):
                print(f"  Waypoint {i}: t={waypoint['t']}, action={waypoint['action'][:3]}")
        
        # Set trajectory waypoints like the parent does
        if hasattr(self, 'trajectory'):
            self.trajectory_waypoints = [item['action'] for item in self.trajectory]
            print(f"🔍 DEBUG: Set trajectory_waypoints with {len(self.trajectory_waypoints)} waypoints")
        
        # Update debug info
        self._update_debug_info()
        return True
    
    def generate_trajectory_from_scratch(self):
        """Generate a fresh trajectory starting from t=0 instead of t=50."""
        print(f"🔍 DEBUG: Generating trajectory from scratch starting at t=0...")
        
        # Use sim state like the original (robust and unambiguous)
        nut_pos = self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.obj_body_id['SquareNut']]
        nut_ori = self.env.env.env.env.env.sim.data.body_xmat[self.env.env.env.env.env.obj_body_id['SquareNut']].reshape(3, 3)
        nut_rot = R.from_matrix(nut_ori).as_euler('xyz')[2]
        
        # Get peg position
        peg_pos = np.array(self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.peg1_body_id])
        
        # Get current grasp location and angle from parent class
        grasp_location = getattr(self, 'grasp_location', 'right')  # Default to 'right' if not set
        angle = getattr(self, 'angle', 0.0)  # Default to 0.0 if not set
        
        # Calculate positions (same as original)
        pick_rot = nut_rot
        grasp_pos = nut_pos.copy()
        grasp_pos[2] -= 0.02
        
        above_nut_pos = nut_pos.copy()
        above_nut_pos[2] += .15
        
        above_peg_pos = peg_pos.copy()
        above_peg_pos[2] += .25
        
        offset1 = 0.032
        offset2 = 0.07
        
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
        self.trajectory.append({"t": t+1, "action": np.concatenate([top_peg_pos, np.array([0., 3.14159, angle, -1.])])})
        self.trajectory_segments.append('release')
        self.trajectory.append({"t": t+50, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, angle, -1.])])})
        self.trajectory_segments.append('retract')
        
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
        """Enhanced predict_action that handles break-out logic."""
        print(f"🔍 DEBUG: predict_action called - step_num: {getattr(self, 'step_num', 'NOT_SET')}, trajectory length: {len(getattr(self, 'trajectory', []))}")
        
        # Check if we should break out before transport phase
        if self._should_break_before_transport():
            print("🔄 Breaking out before transport phase - attempt failed")
            return self._break_out_of_loop()
        
        # Use the parent's interpolation logic (this handles everything correctly)
        return super().predict_action(obs)
    
    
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
        
        current_segment = self._segment_for_time(self.step_num)
        
        # Break out after lift and reorient, before transport
        if current_segment == 'transport':
            print(f"🔄 Detected transport phase - breaking out to restart attempt")
            return True
        
        return False
    
    def _break_out_of_loop(self):
        """Break out of the current loop and signal for a new attempt."""
        # Set a special flag to indicate we should break out
        self._should_break = True
        print("🔄 Setting break flag - will restart with new attempt")
        
        # Return a zero action to stop execution
        return np.zeros((1, 7))
    
    
    def _update_debug_info(self):
        """Update debug information in the environment wrapper."""
        if hasattr(self.env, 'set_debug_info'):
            mode = "Recovery" if self._in_recovery else "Grasping"
            grasp_position = getattr(self, '_current_grasp_location', 'Unknown')
            
            # Get current robot position
            try:
                robot_pos = self.env.env.env.env.get_observation()['robot0_eef_pos']
                robot_pos_str = f"[{robot_pos[0]:.2f},{robot_pos[1]:.2f},{robot_pos[2]:.2f}]"
            except:
                robot_pos_str = "Unknown"
            
            # Get trajectory information
            if self._in_recovery:
                trajectory_info = f"Recovery: {len(self.recovery_trajectory) if hasattr(self, 'recovery_trajectory') else 0} waypoints"
            else:
                # Get current segment and waypoint info
                current_segment = "Unknown"
                if hasattr(self, 'get_current_segment'):
                    current_segment = self.get_current_segment()
                
                waypoint_info = "Unknown"
                if hasattr(self, 'trajectory') and len(self.trajectory) > 0:
                    current_t = getattr(self, 'step_num', 0)
                    for i, waypoint in enumerate(self.trajectory):
                        if current_t <= waypoint['t']:
                            target_pos = waypoint['action'][:3]
                            waypoint_info = f"wp{i+1}: [{target_pos[0]:.2f},{target_pos[1]:.2f},{target_pos[2]:.2f}]"
                            break
                
                trajectory_info = f"{current_segment}: {waypoint_info}"
            
            # Get step count
            step_count = getattr(self, 'step_num', 0)
            
            self.env.set_debug_info(
                mode=mode,
                grasp_position=grasp_position,
                attempt=f"{self._attempt_count + 1}/5",
                step_count=str(step_count),
                trajectory_info=trajectory_info,
                robot_position=robot_pos_str
            )

@click.command()
@click.option('-o', '--output_dir', default=f'eval/expert_recovery/{datetime.now().strftime("%H%M%S")}')
@click.option('-d', '--device', default='cuda:0')
@click.option('-n', '--num_episodes', type=int, default=1)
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
    policy = RecoverySquareSideScriptedPolicy(env, enable_modes=True, enable_noise=True)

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
        policy.reset()
        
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
            max_steps = 200  # Increased to allow for recovery + main trajectory
            
            for step in range(max_steps):
                # Update debug info before each step
                policy._update_debug_info()
                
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
                
                # Check if we've completed the trajectory (both recovery and main)
                # Exit the execution loop when the main trajectory is complete
                if len(policy.trajectory) == 0:
                    print(f"🎯 Main trajectory completed for attempt {attempt + 1}")
                    break
            
            if not success:
                print(f"❌ FAILED - Attempt {attempt + 1} completed")
                print(f"🔄 Retrying with new strategy...")
            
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
