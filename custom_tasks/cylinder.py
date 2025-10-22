"""
Consolidated environment for NutAssemblySquare with an extra cylinder.
This environment adds a hard, unmovable cylinder that can be positioned at different locations
(handle, left, right) relative to the square nut.

This replaces the previous AffordanceSquare/RandomSquare inheritance chain
with a single, clean implementation using a fixed cylinder instead of a free cube.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.nut_assembly import NutAssemblySquare
from robosuite.models.objects import CylinderObject

HANDLE_OFFSET = 0.08
SIDE_OFFSET = 0.06
MIN_CLEARANCE = 0.05

# Version-safe registration
try:
    from robosuite.utils.registration import register_env
except ImportError:
    from robosuite.environments.base import register_env


class AffordanceCylinder(NutAssemblySquare):
    """
    NutAssemblySquare environment with an extra hard, unmovable cylinder positioned beside the nut.
    
    The cylinder can be placed at configurable distances from the nut on different sides:
    - 'handle': Along the nut's handle direction
    - 'left': To the left of the nut
    - 'right': To the right of the nut
    - 'random': Randomly chooses one of the above each reset
    
    Unlike the cube version, this cylinder is fixed to the table and cannot be moved.
    """
    
    def __init__(self, *args,
                 add_cylinder=True,
                 cylinder_pos=(-0.11337562, 0.16326553, 0.92),
                 cylinder_radius=0.01,
                 cylinder_height=0.04,
                 cylinder_xy_jitter=0.0,
                 cylinder_size_scale_range=(1.5, 3.0),
                 rng_seed=None,
                 cylinder_side="random",
                 handle_offset=HANDLE_OFFSET,  # distance from nut center to handle side (m)
                 side_offset=SIDE_OFFSET,    # distance from nut center to left/right sides (m)
                 min_clearance=MIN_CLEARANCE,   # minimum clearance from nut center (m)
                 **kwargs):
        """
        Args:
            add_cylinder: Whether to add the cylinder to the scene
            cylinder_pos: Initial cylinder position (x, y, z)
            cylinder_radius: Cylinder radius (m)
            cylinder_height: Cylinder height (m)
            cylinder_xy_jitter: Random XY jitter radius (m)
            cylinder_size_scale_range: (min, max) scale factors for cylinder size
            rng_seed: Random seed for reproducibility
            cylinder_side: Which side to place cylinder on ('handle', 'left', 'right', 'random')
            handle_offset: Distance from nut center along handle direction (m)
            side_offset: Distance from nut center along left/right directions (m)
            min_clearance: Minimum distance from nut center (m)
        """
        # Store cylinder configuration
        self._add_cylinder_flag = add_cylinder
        self._cylinder_pos = cylinder_pos
        self._cylinder_radius = cylinder_radius
        self._cylinder_height = cylinder_height
        self._cylinder_xy_jitter = float(cylinder_xy_jitter)
        self._cylinder_size_scale_range = tuple(cylinder_size_scale_range)
        self._rng = np.random.RandomState(rng_seed)
        
        # Store placement configuration
        self._cylinder_side = cylinder_side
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
        Add the cylinder to the model after load but before sim creation.
        This is the proper hook for adding objects to the scene.
        """
        # Call parent postprocess first
        super()._postprocess_model()
        
        # Add the cylinder if requested
        if self._add_cylinder_flag:
            # Create the cylinder object - this will be a fixed body
            # CylinderObject size is (radius, half_length)
            cylinder = CylinderObject(
                name="extra_cylinder",
                size=(self._cylinder_radius, self._cylinder_height / 2.0),  # (radius, half_length)
                rgba=[0.2, 0.8, 0.2, 1.0],  # Green color
                density=2000,  # kg/m^3
                friction=(1.0, 0.005, 0.0001),
                joints=[],  # No joints = fixed body
            )
            
            # Set initial cylinder position
            cylinder_obj = cylinder.get_obj()
            cylinder_obj.set('pos', f"{self._cylinder_pos[0]} {self._cylinder_pos[1]} {self._cylinder_pos[2]}")
            
            # Merge the cylinder into the model BEFORE sim creation
            self.model.merge_objects([cylinder])
    
    def _setup_references(self):
        """Setup references after simulation is created."""
        # Call parent setup first
        super()._setup_references()
        # Note: We don't place the cylinder here, we do it in reset()
    
    def reset(self):
        """Reset the environment and position the cylinder beside the square nut."""
        # Call parent reset
        obs = super().reset()
        
        # Let the nut settle with physics steps before placing cylinder
        # This prevents collisions that would push the nut away from its intended position
        settle_steps = 25  # Enough for nut to settle, not too many to slow down reset
        for _ in range(settle_steps):
            self.sim.step()
        
        # Now place the cylinder beside the settled nut
        if self._add_cylinder_flag:
            self._place_cylinder_beside_nut()
        
        return obs
    
    # -------- CYLINDER PLACEMENT LOGIC --------
    
    def _rot2d(self, theta):
        """2D rotation matrix."""
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]])
    
    def _choose_side(self):
        """Choose which side to place the cylinder on."""
        if self._cylinder_side == "random":
            return self._rng.choice(["left", "right", "handle"])
        else:
            return self._cylinder_side
    
    def _target_xy_for_side(self, nut_xy, nut_yaw, side):
        """
        Calculate target XY position for cylinder based on nut position and side.
        
        Args:
            nut_xy: Nut center position in world XY (2D)
            nut_yaw: Nut yaw angle in radians
            side: 'left', 'right', or 'handle'
            
        Returns:
            target_xy: Target XY position in world coordinates (2D)
        """
        R = self._rot2d(nut_yaw)
        
        if side == "handle":
            local = np.array([self._handle_offset, self._handle_offset])  # +X +Y
        elif side == "left":
            local = np.array([0.0, self._side_offset])  # +Y in nut frame
        elif side == "right":
            local = np.array([0.0, -self._side_offset])  # -Y in nut frame
        else:
            local = np.array([self._handle_offset, 0.0])  # Default to handle
        
        return nut_xy + R @ local
    
    def _randomize_cylinder_size(self):
        """Randomize the cylinder size between 1.2 and 1.8 times the current size."""
        try:
            # Get current cylinder size from the model
            geom_id = self.sim.model.geom_name2id('extra_cylinder_g0')
            current_radius = self.sim.model.geom_size[geom_id][0]  # radius is first element
            current_half_length = self.sim.model.geom_size[geom_id][1]  # half_length is second element
            
            # Generate random scale factor between 1.2 and 1.8
            scale_factor = self._rng.uniform(self._cylinder_size_scale_range[0], self._cylinder_size_scale_range[1])
            
            # Apply scale to both radius and half_length
            new_radius = current_radius * scale_factor
            new_half_length = current_half_length * scale_factor
            
            # Update the geometry size in the model
            self.sim.model.geom_size[geom_id] = [new_radius, new_half_length, 0.0]  # Add third dimension for cylinder
            
            print(f"🎲 Cylinder size randomized: radius {current_radius:.3f}->{new_radius:.3f}, half_length {current_half_length:.3f}->{new_half_length:.3f} (scale: {scale_factor:.3f})")
            
        except Exception as e:
            print(f"⚠️ Error randomizing cylinder size: {e}")

    def _place_cylinder_beside_nut(self):
        """Place the cylinder beside the nut at the configured offset."""
        try:
            # Randomize cylinder size first
            self._randomize_cylinder_size()
            
            # Get nut position and orientation
            nut_pose = self.sim.data.body_xpos[self.obj_body_id['SquareNut']].copy()
            nut_mat = self.sim.data.body_xmat[self.obj_body_id['SquareNut']].copy()
            nut_yaw = R.from_matrix(nut_mat.reshape(3, 3)).as_euler('xyz')[2]
            
            # Choose which side to place cylinder on
            side = self._choose_side()

            # Just test handle placing
            # side = 'handle'
            
            # Store the cylinder placement side for strategy selection
            self._cylinder_placement_side = side
            print(f"🎲 CYLINDER PLACEMENT: Cylinder placed on '{side}' side of the nut")
            
            # Calculate target position in world XY
            nut_xy = nut_pose[:2]
            target_xy = self._target_xy_for_side(nut_xy, nut_yaw, side)
            
            # Add jitter if configured
            if self._cylinder_xy_jitter > 0.0:
                jitter = self._rng.uniform(-self._cylinder_xy_jitter, self._cylinder_xy_jitter, size=2)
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
            
            # Final 3D position: place on table surface (like pegs)
            # Table surface is at 0.85, and we need to account for cylinder half-height
            table_height = 0.85
            cylinder_half_height = self._cylinder_height / 2.0
            new_pos = np.array([target_xy[0], target_xy[1], table_height + cylinder_half_height])
            
            # Update cylinder position in the model (fixed body, so we update model directly)
            try:
                body_id = self.sim.model.body_name2id('extra_cylinder_main')
                # Update the body position in the model
                self.sim.model.body_pos[body_id] = new_pos
                # Update the data to reflect the change
                self.sim.data.body_xpos[body_id] = new_pos
                # Forward the simulation to apply changes
                self.sim.forward()
            except Exception as e:
                print(f"⚠️ Error updating cylinder position: {e}")
                
        except Exception as e:
            print(f"⚠️ Error placing cylinder beside nut: {e}")
    
    # -------- UTILITY METHODS --------
    
    def get_extra_cylinder_position(self):
        """Get the current position of the extra cylinder."""
        try:
            if hasattr(self, 'sim') and self.sim is not None:
                for body_name in ['extra_cylinder_main', 'extra_cylinder']:
                    try:
                        cylinder_body_id = self.sim.model.body_name2id(body_name)
                        return np.array(self.sim.data.body_xpos[cylinder_body_id])
                    except:
                        continue
        except Exception as e:
            print(f"⚠️ Error getting cylinder position: {e}")
        return None
    
    def set_extra_cylinder_position(self, pos):
        """Set the position of the extra cylinder (fixed body)."""
        try:
            if hasattr(self, 'sim') and self.sim is not None:
                # Update model
                try:
                    body_id = self.sim.model.body_name2id('extra_cylinder_main')
                    self.sim.model.body_pos[body_id] = pos
                except:
                    pass
                
                # Update data
                try:
                    cylinder_body_id = self.sim.model.body_name2id('extra_cylinder_main')
                    self.sim.data.body_xpos[cylinder_body_id] = pos
                except:
                    pass
                
                self.sim.forward()
        except Exception as e:
            print(f"⚠️ Could not set cylinder position: {e}")
    
    def get_cylinder_placement_side(self):
        """Get which side the cylinder was placed on."""
        return getattr(self, '_cylinder_placement_side', 'handle')
    
    def get_cube_placement_side(self):
        """Get which side the cylinder was placed on (for compatibility with expert recovery)."""
        return self.get_cylinder_placement_side()


# Register the environment
try:
    register_env(AffordanceCylinder)
    print("✅ AffordanceCylinder environment registered!")
except Exception as e:
    print(f"⚠️ Could not register AffordanceCylinder: {e}")
    # Manual registration as fallback
    try:
        from robosuite.environments.base import REGISTERED_ENVS
        REGISTERED_ENVS["AffordanceCylinder"] = AffordanceCylinder
        print("✅ AffordanceCylinder manually registered!")
    except:
        pass
