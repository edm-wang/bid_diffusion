"""
Enhanced GIF recording wrapper with debug overlay capabilities.
"""

import gym
import numpy as np
from diffusion_policy.gym_util.debug_gif_recorder import DebugGIFRecorder


class DebugGIFRecordingWrapper(gym.Wrapper):
    def __init__(self, 
            env, 
            gif_recorder: DebugGIFRecorder,
            mode='rgb_array',
            file_path=None,
            steps_per_render=1,
            **kwargs
        ):
        """
        Enhanced GIF recording wrapper with debug overlay capabilities.
        When file_path is None, don't record.
        """
        super().__init__(env)
        
        self.mode = mode
        self.render_kwargs = kwargs
        self.steps_per_render = steps_per_render
        self.file_path = file_path
        self.gif_recorder = gif_recorder

        self.step_count = 0
        
        # Debug information tracking
        self.current_mode = 'Grasping'
        self.current_grasp_position = 'Unknown'
        self.current_attempt = '0/5'

    def set_debug_info(self, mode=None, grasp_position=None, segment=None, attempt=None, step_count=None, trajectory_info=None, robot_position=None, nut_position=None, cube_position=None, grasp_position_xyz=None, **kwargs):
        """Set debug information for the next frame."""
        if mode is not None:
            self.current_mode = mode
        if grasp_position is not None:
            self.current_grasp_position = grasp_position
        if segment is not None:
            self.current_segment = segment
        if attempt is not None:
            self.current_attempt = attempt
        if step_count is not None:
            self.current_step_count = step_count
        if trajectory_info is not None:
            self.current_trajectory_info = trajectory_info
        if robot_position is not None:
            self.current_robot_position = robot_position
        
        # Store position data
        if nut_position is not None:
            self.current_nut_position = nut_position
        if cube_position is not None:
            self.current_cube_position = cube_position
        if grasp_position_xyz is not None:
            self.current_grasp_position_xyz = grasp_position_xyz
            
        # Debug print to see what we're receiving
        # print(f"🔍 WRAPPER: nut_position={nut_position}, cube_position={cube_position}, grasp_position_xyz={grasp_position_xyz}")
            
        # Update the recorder with current debug info - only pass position data if we have it
        debug_kwargs = {
            'mode': getattr(self, 'current_mode', 'Grasping'),
            'grasp_position': self.current_grasp_position,
            'segment': getattr(self, 'current_segment', 'Unknown'),
            'attempt': self.current_attempt,
            'step_count': getattr(self, 'current_step_count', '0'),
            'trajectory_info': getattr(self, 'current_trajectory_info', 'Unknown'),
            'robot_position': getattr(self, 'current_robot_position', 'Unknown'),
        }
        
        # Only add position data if we have valid values
        if nut_position is not None:
            debug_kwargs['nut_position'] = nut_position
        if cube_position is not None:
            debug_kwargs['cube_position'] = cube_position
        if grasp_position_xyz is not None:
            debug_kwargs['grasp_position_xyz'] = grasp_position_xyz
            
        self.gif_recorder.set_debug_info(**debug_kwargs)

    def reset(self, **kwargs):
        obs = super().reset(**kwargs)
        self.step_count = 1
        self.gif_recorder.stop()
        
        # Reset debug info
        self.set_debug_info(
            mode='Grasping',
            grasp_position='Unknown',
            attempt='0/5'
        )
        return obs
    
    def step(self, action):
        result = super().step(action)
        self.step_count += 1
        if self.file_path is not None \
            and ((self.step_count % self.steps_per_render) == 0):
            if not self.gif_recorder.is_ready():
                self.gif_recorder.start(self.file_path)

            frame = self.env.render(
                mode=self.mode, **self.render_kwargs)
            assert frame.dtype == np.uint8
            self.gif_recorder.write_frame(frame)
        return result
    
    def render(self, mode='rgb_array', **kwargs):
        if self.gif_recorder.is_ready():
            self.gif_recorder.stop()
        return super().render(mode, **kwargs)

