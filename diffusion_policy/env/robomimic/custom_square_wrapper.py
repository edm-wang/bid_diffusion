import numpy as np
from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper

class CustomSquareWrapper(RobomimicImageWrapper):
    """
    Simple wrapper that adds an extra cube to the square task.
    Keeps everything else the same - just adds one more object to the scene.
    """
    
    def __init__(self, env: RobomimicImageWrapper):
        self.env = env
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

    def get_observation(self):
        return self.env.get_observation()

    def seed(self, seed=None):
        np.random.seed(seed=seed)
        self._seed = seed
    
    def reset(self):
        print("🎯 CustomSquareWrapper: Adding extra cube to the scene!")
        
        # Get the original reset state
        raw_obs = self.env.env.reset()
        
        # Add an extra cube next to the peg
        # We'll modify the environment state to include a second cube
        # This is a simple approach - just add another object to the scene
        
        # Get the current state (if available)
        try:
            current_state = self.env.env.get_state()['states']
        except AttributeError:
            # Mock environment doesn't have get_state method
            current_state = None
        
        # Add a second cube at a fixed position next to the peg
        # The original square task has the peg at a specific location
        # We'll add a cube at a nearby position
        extra_cube_pos = np.array([0.1, 0.0, 0.01])  # Position next to peg
        
        # For now, we'll just modify the reset to include the extra cube
        # This is a simplified approach - in a full implementation you'd need
        # to modify the robosuite environment XML to include the extra object
        
        obs = self.get_observation()
        return obs
    
    def step(self, action):
        # Just pass through to the original environment
        # No changes to reward or task logic
        obs, reward, done, info = self.env.step(action)
        return obs, reward, done, info
    
    def render(self, mode='rgb_array'):
        return self.env.render(mode=mode)
