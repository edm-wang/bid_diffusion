"""
Consolidated environment for NutAssemblySquare with an extra cube.
This environment adds a cube that can be positioned at different locations
(handle, left, right) relative to the square nut.

This replaces the previous AffordanceSquare/RandomSquare inheritance chain
with a single, clean implementation.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.nut_assembly import NutAssemblySquare
from robosuite.models.objects import BoxObject

HANDLE_OFFSET = 0.08
SIDE_OFFSET = 0.06
MIN_CLEARANCE = 0.05

# Version-safe registration
try:
    from robosuite.utils.registration import register_env
except ImportError:
    from robosuite.environments.base import register_env


class AffordanceCube(NutAssemblySquare):
    """
    NutAssemblySquare environment with an extra cube positioned beside the nut.
    
    The cube can be placed at configurable distances from the nut on different sides:
    - 'handle': Along the nut's handle direction
    - 'left': To the left of the nut
    - 'right': To the right of the nut
    - 'random': Randomly chooses one of the above each reset
    """
    
    def __init__(self, *args,
                 add_cube=True,
                 cube_pos=(-0.11337562, 0.16326553, 0.92),
                 cube_size=(0.02, 0.02, 0.02),
                 cube_xy_jitter=0.0,
                 cube_size_scale_range=(1.0, 1.0),
                 rng_seed=None,
                 cube_side="random",
                 handle_offset=HANDLE_OFFSET,  # distance from nut center to handle side (m)
                 side_offset=SIDE_OFFSET,    # distance from nut center to left/right sides (m)
                 min_clearance=MIN_CLEARANCE,   # minimum clearance from nut center (m)
                 **kwargs):
        """
        Args:
            add_cube: Whether to add the cube to the scene
            cube_pos: Initial cube position (x, y, z)
            cube_size: Cube half-sizes (x, y, z)
            cube_xy_jitter: Random XY jitter radius (m)
            cube_size_scale_range: (min, max) scale factors for cube size
            rng_seed: Random seed for reproducibility
            cube_side: Which side to place cube on ('handle', 'left', 'right', 'random')
            handle_offset: Distance from nut center along handle direction (m)
            side_offset: Distance from nut center along left/right directions (m)
            min_clearance: Minimum distance from nut center (m)
        """
        # Store cube configuration
        self._add_cube_flag = add_cube
        self._cube_pos = cube_pos
        self._cube_size = cube_size
        self._cube_xy_jitter = float(cube_xy_jitter)
        self._cube_size_scale_range = tuple(cube_size_scale_range)
        self._rng = np.random.RandomState(rng_seed)
        
        # Store placement configuration
        self._cube_side = cube_side
        self._handle_offset = handle_offset
        self._side_offset = side_offset
        self._min_clearance = min_clearance
        
        # Ensure renderer is enabled if requested
        if kwargs.get('has_renderer', False):
            kwargs['has_offscreen_renderer'] = True
        
        # Call parent constructor
        super().__init__(*args, **kwargs)
    
    def _postprocess_model(self):
        """
        Add the cube to the model after load but before sim creation.
        This is the proper hook for adding objects to the scene.
        """
        # Call parent postprocess first
        super()._postprocess_model()
        
        # Add the cube if requested
        if self._add_cube_flag:
            # Create the cube object
            cube = BoxObject(
                name="extra_cube",
                size=self._cube_size,  # half-sizes (x,y,z)
                rgba=[0.8, 0.2, 0.2, 1.0],  # Red color
                density=2000,  # kg/m^3
                friction=(1.0, 0.005, 0.0001),
            )
            
            # Set initial cube position
            cube_obj = cube.get_obj()
            cube_obj.set('pos', f"{self._cube_pos[0]} {self._cube_pos[1]} {self._cube_pos[2]}")
            
            # Merge the cube into the model BEFORE sim creation
            self.model.merge_objects([cube])
    
    def _setup_references(self):
        """Setup references after simulation is created."""
        # Call parent setup first
        super()._setup_references()
        # Note: We don't place the cube here, we do it in reset()
    
    def reset(self):
        """Reset the environment and position the cube beside the square nut."""
        # Call parent reset
        obs = super().reset()
        
        # Place the cube beside the nut
        if self._add_cube_flag:
            self._place_cube_beside_nut()
        
        return obs
    
    # -------- CUBE PLACEMENT LOGIC --------
    
    def _rot2d(self, theta):
        """2D rotation matrix."""
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]])
    
    def _choose_side(self):
        """Choose which side to place the cube on."""
        if self._cube_side == "random":
            return self._rng.choice(["left", "right", "handle"])
        else:
            return self._cube_side
    
    def _target_xy_for_side(self, nut_xy, nut_yaw, side):
        """
        Calculate target XY position for cube based on nut position and side.
        
        Args:
            nut_xy: Nut center position in world XY (2D)
            nut_yaw: Nut yaw angle in radians
            side: 'left', 'right', or 'handle'
            
        Returns:
            target_xy: Target XY position in world coordinates (2D)
        """
        R = self._rot2d(nut_yaw)
        
        if side == "handle":
            local = np.array([self._handle_offset, 0.0])  # +X in nut frame
        elif side == "left":
            local = np.array([0.0, self._side_offset])  # +Y in nut frame
        elif side == "right":
            local = np.array([0.0, -self._side_offset])  # -Y in nut frame
        else:
            local = np.array([self._handle_offset, 0.0])  # Default to handle
        
        return nut_xy + R @ local
    
    def _randomize_cube_size(self):
        """Randomize the cube size between 1.2 and 1.8 times the current size."""
        try:
            # Get current cube size from the model
            geom_id = self.sim.model.geom_name2id('extra_cube_g0')
            current_size = self.sim.model.geom_size[geom_id].copy()
            
            # Generate random scale factor between 1.2 and 1.8
            scale_factor = self._rng.uniform(1.2, 1.8)
            
            # Apply scale to all dimensions
            new_size = current_size * scale_factor
            
            # Update the geometry size in the model
            self.sim.model.geom_size[geom_id] = new_size
            
            print(f"🎲 Cube size randomized: {current_size} -> {new_size} (scale: {scale_factor:.3f})")
            
        except Exception as e:
            print(f"⚠️ Error randomizing cube size: {e}")

    def _place_cube_beside_nut(self):
        """Place the cube beside the nut at the configured offset."""
        try:
            # Randomize cube size first
            # self._randomize_cube_size()
            
            # Get nut position and orientation
            nut_pose = self.sim.data.body_xpos[self.obj_body_id['SquareNut']].copy()
            nut_mat = self.sim.data.body_xmat[self.obj_body_id['SquareNut']].copy()
            nut_yaw = R.from_matrix(nut_mat.reshape(3, 3)).as_euler('xyz')[2]
            
            # Choose which side to place cube on
            side = self._choose_side()
            
            # Store the cube placement side for strategy selection
            self._cube_placement_side = side
            print(f"🎲 CUBE PLACEMENT: Cube placed on '{side}' side of the nut")
            
            # Calculate target position in world XY
            nut_xy = nut_pose[:2]
            target_xy = self._target_xy_for_side(nut_xy, nut_yaw, side)
            
            # Add jitter if configured
            if self._cube_xy_jitter > 0.0:
                jitter = self._rng.uniform(-self._cube_xy_jitter, self._cube_xy_jitter, size=2)
                target_xy += jitter
            
            # Ensure minimum clearance from nut center
            delta = target_xy - nut_xy
            dist = np.linalg.norm(delta)
            if dist < self._min_clearance:
                if dist < 1e-6:  # If too close, move along +X
                    delta = np.array([1.0, 0.0])
                    dist = 1.0
                # Scale delta to meet minimum clearance
                delta = delta / dist * self._min_clearance
                target_xy = nut_xy + delta
            
            # Final 3D position: match nut height
            new_pos = np.array([target_xy[0], target_xy[1], nut_pose[2]])
            
            # Update cube position using qpos (correct approach for free joints)
            body_id = self.sim.model.body_name2id('extra_cube_main')
            cube_dofadr = self.sim.model.body_dofadr[body_id]
            cube_dofnum = self.sim.model.body_dofnum[body_id]
            
            if cube_dofnum == 6:  # 6-DOF free joint format: [?, ?, x, y, z, ?]
                current_qpos = self.sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum].copy()
                new_qpos = current_qpos.copy()
                new_qpos[2:5] = new_pos  # Update position at indices [2, 3, 4]
                self.sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum] = new_qpos
            elif cube_dofnum == 7:  # 7-DOF free joint format: [qw, qx, qy, qz, x, y, z]
                current_qpos = self.sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum].copy()
                new_qpos = current_qpos.copy()
                new_qpos[4:7] = new_pos  # Update position at indices [4, 5, 6]
                self.sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum] = new_qpos
            
            # Update simulation to apply changes
            self.sim.forward()
                
        except Exception as e:
            print(f"⚠️ Error placing cube beside nut: {e}")
    
    # -------- UTILITY METHODS --------
    
    def get_extra_cube_position(self):
        """Get the current position of the extra cube."""
        try:
            if hasattr(self, 'sim') and self.sim is not None:
                for body_name in ['extra_cube_main', 'extra_cube']:
                    try:
                        cube_body_id = self.sim.model.body_name2id(body_name)
                        return np.array(self.sim.data.body_xpos[cube_body_id])
                    except:
                        continue
        except Exception as e:
            print(f"⚠️ Error getting cube position: {e}")
        return None
    
    def set_extra_cube_position(self, pos):
        """Set the position of the extra cube."""
        try:
            if hasattr(self, 'sim') and self.sim is not None:
                # Update model
                try:
                    body_id = self.sim.model.body_name2id('extra_cube_main')
                    self.sim.model.body_pos[body_id] = pos
                except:
                    pass
                
                # Update data
                try:
                    cube_body_id = self.sim.model.body_name2id('extra_cube_main')
                    self.sim.data.body_xpos[cube_body_id] = pos
                except:
                    pass
                
                self.sim.forward()
        except Exception as e:
            print(f"⚠️ Could not set cube position: {e}")
    
    def get_cube_placement_side(self):
        """Get which side the cube was placed on."""
        return getattr(self, '_cube_placement_side', 'handle')


# Register the environment
try:
    register_env(AffordanceCube)
    print("✅ AffordanceCube environment registered!")
except Exception as e:
    print(f"⚠️ Could not register AffordanceCube: {e}")
    # Manual registration as fallback
    try:
        from robosuite.environments.base import REGISTERED_ENVS
        REGISTERED_ENVS["AffordanceCube"] = AffordanceCube
        print("✅ AffordanceCube manually registered!")
    except:
        pass

