"""
Usage:
python eval.py --checkpoint data/image/pusht/diffusion_policy_cnn/train_0/checkpoints/latest.ckpt -o data/pusht_eval_output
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

import ipdb

from diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
from diffusion_policy.gym_util.sync_vector_env import SyncVectorEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
from diffusion_policy.gym_util.gif_recording_wrapper import GIFRecordingWrapper
from diffusion_policy.real_world.gif_recorder import GIFRecorder
from diffusion_policy.model.common.rotation_transformer import RotationTransformer

from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper

from scipy.spatial.transform import Rotation as R

from diffusion_policy.env_runner.robomimic_lowdim_runner import create_env as robomimic_lowdim_create_env

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.ndimage import gaussian_filter1d

class NoiseInjector:
    """Uses the following noise injection strategies:
    1. Waypoint-based noise decay: Less noise near critical waypoints
    2. Velocity-dependent noise: More noise during faster movements
    3. Phase-aware noise: Different noise levels for different manipulation phases
    4. Temporally correlated noise: Smooth, realistic movement variations
    5. Tremor simulation: High-frequency noise mimicking human hand tremor
    """
    
    def __init__(self, 
                 enabled: bool = True, position_noise_std: float = 0.005, orientation_noise_std: float = 0.005, gripper_noise_std: float = 0.005, waypoint_influence_radius: float = 0.08,
                 min_noise_factor: float = 0.301, max_noise_factor: float = 3.30, velocity_noise_scaling: float = 3.30, max_velocity_threshold: float = 0.005, temporal_correlation: float = 0.7,
                 tremor_frequency: float = 8.0, tremor_amplitude: float = 0.0005, segment_noise_multipliers: Optional[Dict[str, float]] = None):
        
        # Store configuration
        self.enabled = enabled
        self.position_noise_std = position_noise_std
        self.orientation_noise_std = orientation_noise_std
        self.gripper_noise_std = gripper_noise_std
        self.waypoint_influence_radius = waypoint_influence_radius
        self.min_noise_factor = min_noise_factor
        self.max_noise_factor = max_noise_factor
        self.velocity_noise_scaling = velocity_noise_scaling
        self.max_velocity_threshold = max_velocity_threshold
        self.temporal_correlation = temporal_correlation
        self.tremor_frequency = tremor_frequency
        self.tremor_amplitude = tremor_amplitude
        
        # Set default segment multipliers if not provided
        if segment_noise_multipliers is None:
            self.segment_noise_multipliers = {
                'approach': 1,
                'grasp_descent': 0.8,
                'grasp': 0.301,
                'lift': 0.8,
                'reorient': 1.0,
                'transport': 3,
                'place_descent': 0.35,
                'release': 0.25,
                'retract': 1.2
            }
        else:
            self.segment_noise_multipliers = segment_noise_multipliers
            
        self.reset()
        
    def reset(self):
        """Reset the noise injector for a new trajectory."""
        self.previous_noise = np.zeros(7)  # [x, y, z, rx, ry, rz, gripper]
        self.time_step = 0
        self.trajectory_length = 0
            
    def compute_distance_to_nearest_waypoint(self, current_pos: np.ndarray, 
                                           waypoints: List[np.ndarray]) -> float:
        """Compute distance to the nearest waypoint."""
        if not waypoints:
            return float('inf')
        distances = [np.linalg.norm(current_pos - wp[:3]) for wp in waypoints]
        return min(distances)
        
    def compute_velocity(self, current_action: np.ndarray, 
                        previous_action: np.ndarray, dt: float = 0.05) -> float:
        """Compute velocity magnitude from consecutive actions."""
        if previous_action is None:
            return 0.0
        velocity = np.linalg.norm(current_action[:3] - previous_action[:3]) / dt
        return min(velocity, self.max_velocity_threshold)
        
    def generate_tremor_noise(self, time_step: int, dt: float = 0.05) -> np.ndarray:
        """Generate high-frequency tremor noise."""
        t = time_step * dt
        tremor = self.tremor_amplitude * np.sin(2 * np.pi * self.tremor_frequency * t)
        # Apply tremor mainly to position, less to orientation
        tremor_vector = np.zeros(7)
        tremor_vector[:3] = tremor * np.random.randn(3)
        tremor_vector[3:6] = tremor * 0.5 * np.random.randn(3)
        return tremor_vector
        
    def inject_noise(self, action: np.ndarray, 
                    waypoints: List[np.ndarray] = None,
                    trajectory_progress: float = 0.0,
                    previous_action: np.ndarray = None,
                    previous_gripper: float = 0.0,
                    segment_name: str = 'default') -> np.ndarray:
        """Inject human-like noise into a single action.
        
        Args:
            action: Original action [x, y, z, rx, ry, rz, gripper]
            waypoints: List of trajectory waypoints for distance calculation
            trajectory_progress: Progress through trajectory (0.0 to 1.0)
            previous_action: Previous action for velocity calculation
            previous_gripper: Previous gripper state for phase detection
            segment_name: Current trajectory segment name for noise scaling
            
        Returns:
            Noisy action with human-like characteristics
        """
        if not self.enabled:
            return action.copy()
            
        noisy_action = action.copy()
        
        # 1. Base noise generation
        base_noise = np.zeros(7)
        base_noise[:3] = np.random.normal(0, self.position_noise_std, 3)
        base_noise[3:6] = np.random.normal(0, self.orientation_noise_std, 3)
        base_noise[6] = np.random.normal(0, self.gripper_noise_std)
        
        # 2. Waypoint-based noise modulation (Gaussian distribution)
        if waypoints:
            distance_to_waypoint = self.compute_distance_to_nearest_waypoint(action[:3], waypoints)
            
            # Use Gaussian distribution for noise modulation. Distance to waypoint correlates with noise factor.
            sigma = self.waypoint_influence_radius / 3.0
            
            gaussian_weight = np.exp(-0.5 * (distance_to_waypoint / sigma) ** 2)
            
            # Interpolate between min and max noise factors
            waypoint_factor = (
                self.min_noise_factor * gaussian_weight + 
                self.max_noise_factor * (1 - gaussian_weight)
            )
            
            base_noise *= waypoint_factor
        else:
            base_noise *= self.max_noise_factor
            
        # 3. Velocity-dependent noise
        if previous_action is not None:
            velocity = self.compute_velocity(action, previous_action)
            velocity_factor = 1.0 + (velocity / self.max_velocity_threshold) * self.velocity_noise_scaling
            base_noise[:3] *= velocity_factor
            
        # 4. Segment-based noise scaling
        segment_multiplier = self.segment_noise_multipliers.get(segment_name, 1.0)
        base_noise *= segment_multiplier
        
        # 5. Temporal correlation
        correlated_noise = (
            self.temporal_correlation * self.previous_noise + 
            (1 - self.temporal_correlation) * base_noise
        )
        
        tremor_noise = self.generate_tremor_noise(self.time_step)
        
        total_noise = correlated_noise + tremor_noise
        noisy_action += total_noise
        noisy_action[6] = np.clip(noisy_action[6], -1.0, 1.0)
        
        self.previous_noise = total_noise
        self.time_step += 1
        
        return noisy_action


class ScriptedPolicy:

    def __init__(self, env=None):
        self.env = env
        self.rotation_transformer = RotationTransformer('euler_angles', 'axis_angle', from_convention='XYZ')
        self.reset()

    def predict_action(self, obs_dict):

        #pose = self.env.env.env.env.get_observation()

        if self.start is None:
            self.start = obs_dict[-1][14:14+6]

        action = np.zeros((1,7))

        action[0][:3] = self.start[:3]
        action[0][2] -= self.step_num*.001

        action[0][4] = 3.14
        action[0][5] = 1.5

        action[0][3:6] = self.rotation_transformer.forward(action[:,3:6].reshape((1,3)))

        self.step_num += 1

        return action

    def reset(self):
        self.step_num = 0
        self.start = None

def get_body_euler_angles_from_matrix(sim, body_name, axes='xyz', degrees=False):

    # Get the body ID
    body_id = sim.model.body_name2id(body_name)
    
    # Retrieve and reshape the rotation matrix
    orientation_mat = sim.data.body_xmat[body_id].reshape(3, 3)
    
    # Create a Rotation object
    rotation = R.from_matrix(orientation_mat)
    
    # Convert to Euler angles
    euler_angles = rotation.as_euler(axes, degrees=degrees)
    
    return euler_angles

class TestPosScriptedPolicy(ScriptedPolicy):

    def __init__(self, env=None):
        super().__init__(env)

    def reset(self):
        super().reset()
        self.nut_pos = self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.obj_body_id['SquareNut']]
        self.nut_ori = self.env.env.env.env.env.sim.data.body_xmat[self.env.env.env.env.env.obj_body_id['SquareNut']].reshape(3,3)
        self.nut_ori = R.from_matrix(self.nut_ori).as_euler('xyz')

        self.nut_rot = self.nut_ori[2]

        print("nut pose", self.nut_pos, self.nut_ori)

    def predict_action(self, obs_dict):
        action = np.zeros((1,7))

        action[0][:3] = self.nut_pos
        action[0][2] += 0.08

        action[0][4] = 3.14159
        if self.nut_rot > 0 and self.nut_rot < 1.:
            action[0][5] = 3.14159/2 - self.nut_rot

        action[0][3:6] = self.rotation_transformer.forward(action[:,3:6].reshape((1,3)))

        return action
    
class SmoothScriptedPolicy(ScriptedPolicy):

    def __init__(self, env=None):
        super().__init__(env)

        self.last_action = None

    def generate_trajectory(self, mode='middle'):
        self.nut_pos = self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.obj_body_id['SquareNut']]
        self.nut_ori = self.env.env.env.env.env.sim.data.body_xmat[self.env.env.env.env.env.obj_body_id['SquareNut']].reshape(3,3)
        self.nut_ori = R.from_matrix(self.nut_ori).as_euler('xyz')

        self.nut_rot = self.nut_ori[2]

        print("nut pose", self.nut_pos, self.nut_ori)

        peg_pos = np.array(self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.peg1_body_id])

        above_peg_pos = peg_pos.copy()
        above_peg_pos[2] += .25
        above_peg_pos[1] -= offset1

        if self.nut_rot > np.pi/2:
            pick_rot = self.nut_rot - np.pi
            drop_rot = 0.
        elif self.nut_rot < -np.pi/2:
            pick_rot = np.pi + self.nut_rot
        else:
            pick_rot = self.nut_rot

        grasp_pos = self.nut_pos.copy()
        grasp_pos[2] -= 0.062

        if np.abs(self.nut_rot) < 4.:
            grasp_pos[1] -= 0.029*np.cos(pick_rot)
            grasp_pos[0] += 0.029*np.sin(pick_rot)

        above_nut_pos = grasp_pos.copy()
        above_nut_pos[2] += .2

        self.trajectory = [{"t":30, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, 3.14159/2 - pick_rot, 0.])])},
                           {"t":60, "action": np.concatenate([grasp_pos, np.array([0., 3.14159, 3.14159/2 - pick_rot, 0.])])},
                           {"t":90, "action": np.concatenate([grasp_pos, np.array([0., 3.14159, 3.14159/2 - pick_rot, 1.])])},
                           {"t":120, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, 3.14159/2 - pick_rot, 1.])])},
                           {"t":140, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, 3.14159/2, 1.])])},
                           {"t":180, "action": np.concatenate([above_peg_pos, np.array([0., 3.14159, 3.14159/2, 1.])])},
                           {"t":185, "action": np.concatenate([above_peg_pos, np.array([0., 3.14159, 3.14159/2, 1.])])},
                           {"t":190, "action": np.concatenate([above_peg_pos, np.array([0., 3.14159, 3.14159/2, -1.])])},
                           {"t":500, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, 3.14159/2, -1.])])}]

    def reset(self):
        super().reset()
        self.generate_trajectory()
        
        self.noise_injector.reset()
        self.actions_history = []
        
        self.trajectory_waypoints = [item['action'] for item in self.trajectory]
        
        # self.trajectory_bkp = copy.deepcopy(self.trajectory)
        cur_xyz = self.env.env.env.env.get_observation()['robot0_eef_pos']

        self.last_t = 0
        self.last_action = np.concatenate([cur_xyz, np.array([0., 3.14159, 3.14159/2, 0.])])

    def get_current_segment(self) -> str:
        """Get the current trajectory segment name based on step number."""
        current_segment_idx = 0
        for i, traj_point in enumerate(self.trajectory):
            if self.step_num <= traj_point['t']:
                current_segment_idx = i
                break
        
        if current_segment_idx < len(self.trajectory_segments):
            return self.trajectory_segments[current_segment_idx]
        else:
            return self.trajectory_segments[-1] if self.trajectory_segments else 'default'

    def predict_action(self, obs_dict):

        if self.step_num == self.trajectory[0]["t"]:
            self.last_action = self.trajectory[0]['action']
            self.last_t = self.trajectory[0]['t']
            self.trajectory.pop(0)
            if self.trajectory_segments:
                self.trajectory_segments.pop(0)
        
        action = self.last_action + (self.trajectory[0]['action'] - self.last_action)*(self.step_num - self.last_t)/(self.trajectory[0]["t"] - self.last_t)
        
        if self.noise_injector.enabled and len(self.actions_history) > 0:
            max_steps = 300  # Maximum steps from the environment setup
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
        
        action = action.reshape((1,7))
        action[0][3:6] = self.rotation_transformer.forward(action[:,3:6].reshape((1,3)))

        self.step_num += 1
        return action

class SquareSideScriptedPolicy(SmoothScriptedPolicy):

    def __init__(self, env=None, 
                 enable_modes: bool = True,
                 enable_noise: bool = False,
                 position_noise_std: float = 0.005,
                 orientation_noise_std: float = 0.005,
                 waypoint_influence_radius: float = 0.08,
                 min_noise_factor: float = 0.301,
                 max_noise_factor: float = 3.30,
                 temporal_correlation: float = 0.7):
        
        self.noise_injector = NoiseInjector(
            enabled=enable_noise,
            position_noise_std=position_noise_std,
            orientation_noise_std=orientation_noise_std,
            waypoint_influence_radius=waypoint_influence_radius,
            min_noise_factor=min_noise_factor,
            max_noise_factor=max_noise_factor,
            temporal_correlation=temporal_correlation
        )
        self.trajectory_waypoints = []
        self.trajectory_segments = [] 
        self.actions_history = []

        self.enable_modes = enable_modes

        super().__init__(env)

    def generate_curved_trajectory(self, start, end, control_coeff, vmax=0.0, num_points=30):
        """
        Generates a curved trajectory between two points.
        :param start: Starting position (x, y, z).
        :param end: Ending position (x, y, z).
        :return: List of trajectory waypoints.
        """
        control_point = start * control_coeff + end * (1 - control_coeff)
        offset = np.random.uniform(low=-vmax, high=vmax, size=3)
        offset[2] = 0.0

        # if self.enable_modes:
        #     mode = random.choice(['left', 'right'])

        # if mode == 'left':
        #     control_point += offset
        # elif mode == 'right':
        #     control_point -= offset

        # Generate intermediate points (e.g., quadratic bezier curve)
        t_values = np.linspace(0, 1, num=num_points)  # Adjust number of points as needed
        trajectory = [
            (1 - t) ** 2 * start + 2 * (1 - t) * t * control_point + t ** 2 * end
            for t in t_values
        ]
        return np.array(trajectory)

    def generate_trajectory(self):
        self.nut_pos = self.env.env.env.env.env.sim.data.body_xpos[self.env.env.env.env.env.obj_body_id['SquareNut']]
        self.nut_ori = self.env.env.env.env.env.sim.data.body_xmat[self.env.env.env.env.env.obj_body_id['SquareNut']].reshape(3, 3)
        quat = R.from_matrix(self.nut_ori).as_quat()
        self.nut_ori = R.from_matrix(self.nut_ori).as_euler('xyz')
        self.nut_rot = self.nut_ori[2]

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

        # Generate trajectories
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
        self.trajectory.append({"t": 600, "action": np.concatenate([above_nut_pos, np.array([0., 3.14159, angle, -1.])])})
        self.trajectory_segments.append('retract')    

def create_robomimic_env():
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
    max_steps = 500

    # hard reset doesn't influence lowdim env
    # robomimic_env.env.hard_reset = False
    env = MultiStepWrapper(
            GIFRecordingWrapper(
                RobomimicLowdimWrapper(
                    env=env,
                    obs_keys=obs_keys,
                    init_state=None,
                    render_hw=[cam_h, cam_w],
                    render_camera_name='agentview'
                ),
                gif_recorder=GIFRecorder(
                    fps=fps,
                    scale=320  # GIF width
                ),
                file_path=None,
                steps_per_render=steps_per_render
            ),
            n_obs_steps=env_n_obs_steps,
            n_action_steps=env_n_action_steps,
            max_episode_steps=max_steps
        )
    
    return env, env_meta

def create_policy(env, mode='both', 
                    enable_modes: bool = True,
                 enable_noise: bool = False,
                 position_noise_std: float = 0.005,
                 orientation_noise_std: float = 0.005,
                 waypoint_influence_radius: float = 0.08,
                 min_noise_factor: float = 0.301,
                 max_noise_factor: float = 3.30,
                 temporal_correlation: float = 0.7):
    return SquareSideScriptedPolicy(
        env, 
        enable_modes=enable_modes,
        enable_noise=enable_noise,
        position_noise_std=position_noise_std,
        orientation_noise_std=orientation_noise_std,
        waypoint_influence_radius=waypoint_influence_radius,
        min_noise_factor=min_noise_factor,
        max_noise_factor=max_noise_factor,
        temporal_correlation=temporal_correlation
    ), "side"

@click.command()
# @click.option('-o', '--output_dir', default='data/uniform')
@click.option('-o', '--output_dir', default='data/diverse')
@click.option('-d', '--device', default='cuda:0')
@click.option('-n', '--num_episodes', type=int, default=3)
@click.option('-s', '--num_side', type=int, default=5)
@click.option('--seed', type=int, default=0)
@click.option('--num_trajectories', type=int, default=1)
# Noise injection options
@click.option('--enable_modes', is_flag=True, default=True, help='Enable multiple trajectory modes (left, middle, right)')
@click.option('--enable_noise', is_flag=True, default=True, help='Enable human-like noise injection')
@click.option('--position_noise', type=float, default=0.005, help='Position noise standard deviation (m)')
@click.option('--orientation_noise', type=float, default=0.005, help='Orientation noise standard deviation (rad)')
@click.option('--waypoint_radius', type=float, default=0.08, help='Waypoint influence radius for Gaussian noise modulation (m)')
@click.option('--min_noise_factor', type=float, default=0.301, help='Minimum noise factor near waypoints')
@click.option('--max_noise_factor', type=float, default=3.30, help='Maximum noise factor far from waypoints')
@click.option('--temporal_correlation', type=float, default=0.7, help='Temporal correlation factor (0-1)')
def main(output_dir, device, num_episodes, num_side, seed, num_trajectories, enable_modes, enable_noise, position_noise, orientation_noise, waypoint_radius, 
         min_noise_factor, max_noise_factor, temporal_correlation):
    # Set up seed for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"Seed set to: {seed}")
    
    if enable_noise:
        print(f"Human-like noise injection enabled:")
    else:
        print("Noise injection disabled - generating clean trajectories")

    # if os.path.exists(output_dir):
    #     click.confirm(f"Output path {output_dir} already exists! Overwrite?", abort=True)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    env, env_cfg = create_robomimic_env()

    dataset_file = h5py.File(pathlib.Path(output_dir).joinpath("demos.hdf5"), 'w')
    dataset_data_group = dataset_file.create_group('data')

    dataset_data_group.attrs['env_args'] = json.dumps(env_cfg.copy())

    total_rollouts = 0
    successful_rollouts = 0

    modes = ['side']*num_side + ['corner']*(num_episodes - num_side)
    random.shuffle(modes)

    for ep_num in range(num_episodes):

        policy, policy_type = create_policy(
            env, mode='side', enable_modes=enable_modes, enable_noise=enable_noise, position_noise_std=position_noise, orientation_noise_std=orientation_noise, waypoint_influence_radius=waypoint_radius,
            min_noise_factor=min_noise_factor, max_noise_factor=max_noise_factor, temporal_correlation=temporal_correlation
        )

        print('policy_type:', policy_type)

        env_seed = np.random.randint(0, 10000000)
        save_seed = False
        for traj_num in range(num_trajectories):
            success = False
            attempt = 0
            
            while not success and attempt < 5:
                #NOTE Dataloader in this repo only needs obs and actions to train (see diffusion_policy/dataset/robomimic_replay_lowdim_dataset.py)
                trajectory = {"obs": [],
                            "actions": [],}

                print(f"🎬 Episode {ep_num}, Attempt {attempt + 1}/5")
                
                # Set up GIF recording for this specific attempt
                if ep_num < 999:
                    filename = pathlib.Path(output_dir).joinpath(
                            f"vids/episode{ep_num}_{traj_num}_attempt{attempt + 1}.gif")
                    filename.parent.mkdir(parents=False, exist_ok=True)
                    filename = str(filename)
                    env.env.file_path = filename
                    # Stop any previous recording to start fresh
                    assert isinstance(env.env, GIFRecordingWrapper)
                    env.env.gif_recorder.stop()
                else:
                    env.env.file_path = None
                
                #reset env with seed
                assert isinstance(env.env.env, RobomimicLowdimWrapper)
                env.env.env.init_state = None
                env.seed(env_seed)

                obs = env.reset()
                policy.reset()

                rews = []
                attempt += 1
                for step in range(300):

                    obs_dict = {"object": obs[0,:14],
                            'robot0_eef_pos':obs[0,14:17],
                            'robot0_eef_quat': obs[0,17:21],
                            'robot0_gripper_qpos': obs[0, 21:]}

                    action = policy.predict_action(obs)

                    trajectory['obs'].append(obs_dict)
                    trajectory['actions'].append(action[0].copy())

                    #TODO: why do two methods of getting raw_obs disagree slightly?
                    #raw_obs = env.env.env.env.get_observation()
                    obs, reward, done, info = env.step(action)
                    rews.append(reward)
                    
                    if reward >= 1.0:
                        save_seed = True
                        success = True
                        break
                
                if success:
                    successful_rollouts += 1
                    print(f"✅ SUCCESS! {successful_rollouts} of {total_rollouts + 1} total rollouts successful")
                else:
                    print(f"❌ FAILED - Attempt {attempt} completed")
                total_rollouts += 1
                
                # Add a visual pause between attempts (if not the last attempt)
                if not success and attempt < 5:
                    print(f"🔄 Retrying with new strategy...")
                    # Add some frames of the robot in a neutral position
                    for _ in range(10):  # 10 frames of pause
                        obs, _, _, _ = env.step(np.array([[0, 0, 0, 0, 0, 0, 0]]))  # Neutral action

            print(f"Episode {ep_num}, trajectory {traj_num} complete", max(rews), policy_type)

            # trajectory['actions'] list n x 7 
            # trajectory['actions'] list n x dict {'object', 'robot0_eef_pos''}

            if save_seed:
                ep_group = dataset_data_group.create_group(f'demo_{ep_num}_{traj_num}')
                obs_group = ep_group.create_group('obs')
                for obs_kwrd in trajectory['obs'][0].keys():
                    obs_kwrd = str(obs_kwrd)
                    obs_array = np.stack([od[obs_kwrd] for od in trajectory['obs']], axis=0)
                    obs_group.create_dataset(obs_kwrd, data=obs_array)
                action_array = np.stack([a for a in trajectory['actions']], axis=0)
                ep_group.create_dataset('actions', data=action_array)
                ep_group.attrs['scripted_policy_type'] = policy_type
                ep_group.attrs['env_seed'] = env_seed  # Store the environment seed

    dataset_data_group.attrs['data collection'] = f"{successful_rollouts} of {total_rollouts} total rollouts successful"
    dataset_data_group.attrs['noise_injection_enabled'] = enable_noise
    if enable_noise:
        dataset_data_group.attrs['noise_position_std'] = position_noise
        dataset_data_group.attrs['noise_orientation_std'] = orientation_noise
        dataset_data_group.attrs['noise_waypoint_influence_radius'] = waypoint_radius
        dataset_data_group.attrs['noise_min_noise_factor'] = min_noise_factor
        dataset_data_group.attrs['noise_max_noise_factor'] = max_noise_factor
        dataset_data_group.attrs['noise_temporal_correlation'] = temporal_correlation
    dataset_file.close()
    print(f"{successful_rollouts} of {total_rollouts} total rollouts successful")


if __name__ == '__main__':
    main()