"""
Enhanced MP4 recording wrapper with debug overlay capabilities.
"""

import gym
import numpy as np
from diffusion_policy.real_world.debug_mp4_recorder import DebugMP4Recorder


class DebugMP4RecordingWrapper(gym.Wrapper):
    def __init__(self, 
            env, 
            mp4_recorder: DebugMP4Recorder,
            mode='rgb_array',
            file_path=None,
            steps_per_render=1,
            **kwargs
        ):
        """
        Enhanced MP4 recording wrapper with debug overlay capabilities.
        When file_path is None, don't record.
        """
        super().__init__(env)
        
        self.mode = mode
        self.render_kwargs = kwargs
        self.steps_per_render = steps_per_render
        self.file_path = file_path
        self.mp4_recorder = mp4_recorder

        self.step_count = 0
        
        # Debug information tracking
        self.current_grasp_position = 'Unknown'
        self.current_attempt = '0/5'

    def set_debug_info(self, grasp_position=None, attempt=None):
        """Set debug information for the next frame."""
        if grasp_position is not None:
            self.current_grasp_position = grasp_position
        if attempt is not None:
            self.current_attempt = attempt
            
        # Update the recorder with current debug info
        self.mp4_recorder.set_debug_info(
            grasp_position=self.current_grasp_position,
            attempt=self.current_attempt
        )

    def reset(self, **kwargs):
        obs = super().reset(**kwargs)
        self.step_count = 1
        self.mp4_recorder.stop()
        
        # Reset debug info
        self.set_debug_info(
            grasp_position='Unknown',
            attempt='0/5'
        )
        return obs
    
    def step(self, action):
        result = super().step(action)
        self.step_count += 1
        if self.file_path is not None \
            and ((self.step_count % self.steps_per_render) == 0):
            if not self.mp4_recorder.is_ready():
                self.mp4_recorder.start(self.file_path)

            frame = self.env.render(
                mode=self.mode, **self.render_kwargs)
            assert frame.dtype == np.uint8
            self.mp4_recorder.write_frame(frame)
        return result
    
    def render(self, mode='rgb_array', **kwargs):
        if self.mp4_recorder.is_ready():
            self.mp4_recorder.stop()
        return super().render(mode, **kwargs)

