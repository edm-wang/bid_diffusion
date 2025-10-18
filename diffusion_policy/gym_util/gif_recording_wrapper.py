"""
GIF recording wrapper for gym environments.
"""

import gym
import numpy as np
from diffusion_policy.real_world.gif_recorder import GIFRecorder


class GIFRecordingWrapper(gym.Wrapper):
    def __init__(self, 
            env, 
            gif_recorder: GIFRecorder,
            mode='rgb_array',
            file_path=None,
            steps_per_render=1,
            **kwargs
        ):
        """
        When file_path is None, don't record.
        """
        super().__init__(env)
        
        self.mode = mode
        self.render_kwargs = kwargs
        self.steps_per_render = steps_per_render
        self.file_path = file_path
        self.gif_recorder = gif_recorder

        self.step_count = 0

    def reset(self, **kwargs):
        obs = super().reset(**kwargs)
        self.step_count = 1
        self.gif_recorder.stop()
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



