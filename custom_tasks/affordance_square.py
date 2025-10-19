"""
Proper subclass approach for adding a cube to the square task.
This uses the correct model build hook to add the cube before sim creation.
"""

import numpy as np
from robosuite.environments.manipulation.nut_assembly import NutAssemblySquare
from robosuite.models.objects import BoxObject

# Version-safe registration
try:
    from robosuite.utils.registration import register_env
except ImportError:
    # Fallback for older versions
    from robosuite.environments.base import register_env


class AffordanceSquare(NutAssemblySquare):
    """
    Custom Square task that adds an extra cube to the scene.
    Uses the proper model build hook to add the cube before sim creation.
    """
    
    def __init__(self, *args, add_cube=True, cube_pos=(-0.11337562, 0.16326553, 0.92),
                 cube_size=(0.02, 0.02, 0.02), **kwargs):
        # Store cube parameters for use in model build
        self._add_cube_flag = add_cube
        self._cube_pos = cube_pos
        self._cube_size = cube_size

        # Ensure renderer is enabled if requested
        if kwargs.get('has_renderer', False):
            kwargs['has_offscreen_renderer'] = True

        # Call parent constructor
        super().__init__(*args, **kwargs)
    
    def _postprocess_model(self):
        """
        Override the postprocess hook to add the cube after model load but before sim creation.
        This is the correct timing - after the model is loaded but before the simulator is built.
        """
        # Call parent postprocess first
        super()._postprocess_model()
        
        # Add the cube if requested
        if self._add_cube_flag:
            # debug logging removed
            
            # Create the cube object (we will remove joints to keep it static)
            cube = BoxObject(
                name="extra_cube",
                size=self._cube_size,  # half-sizes (x,y,z)
                rgba=[0.8, 0.2, 0.2, 1.0],  # Red color
                density=2000,  # kg/m^3
                friction=(1.0, 0.005, 0.0001),
            )
            
            # Set the cube position (will be updated in reset() to be on top of square nut)
            cube_obj = cube.get_obj()
            cube_obj.set('pos', f"{self._cube_pos[0]} {self._cube_pos[1]} {self._cube_pos[2]}")
            # Ensure the cube does NOT add DOFs: remove any joints so it is welded/static
            # joint stripping attempt removed (unsupported via ElementTree)
            
            # Merge the cube into the model BEFORE sim creation
            self.model.merge_objects([cube])
            
            # debug logging removed
    
    def _setup_references(self):
        """Setup references after simulation is created - position cube for first episode."""
        # Call parent setup first
        super()._setup_references()
        
        # Position the cube beside the square nut for the first episode
        if self._add_cube_flag and hasattr(self, 'sim') and self.sim is not None:
            try:
                # Get square nut position
                nut_pos = self.sim.data.body_xpos[self.obj_body_id['SquareNut']].copy()
                
                # Place cube beside the square nut (to the right side)
                cube_pos = np.array([
                    nut_pos[0] + 0.03,  # 3cm to the right of the square nut
                    nut_pos[1], 
                    nut_pos[2]  # Same height as the square nut
                ])
                
                # Apply to body and geom
                try:
                    body_id = self.sim.model.body_name2id('extra_cube_main')
                    self.sim.model.body_pos[body_id] = cube_pos
                    
                    # Also update geom position
                    geom_id = self.sim.model.geom_name2id('extra_cube_g0')
                    self.sim.model.geom_pos[geom_id] = cube_pos
                    
                    self.sim.forward()
                except Exception:
                    pass
            except Exception:
                pass
    
    def reset(self):
        """Reset the environment and position the cube beside the square nut."""
        obs = super().reset()
        
        # Position the cube beside the square nut
        try:
            # Get square nut position
            nut_pos = self.sim.data.body_xpos[self.obj_body_id['SquareNut']].copy()
            
            # Place cube beside the square nut (to the right side)
            cube_pos = np.array([
                nut_pos[0] + 0.03,  # 3cm to the right of the square nut
                nut_pos[1], 
                nut_pos[2]  # Same height as the square nut
            ])
            
            # Apply to body and geom
            try:
                body_id = self.sim.model.body_name2id('extra_cube_main')
                self.sim.model.body_pos[body_id] = cube_pos
                
                # Also update geom position
                geom_id = self.sim.model.geom_name2id('extra_cube_g0')
                self.sim.model.geom_pos[geom_id] = cube_pos
                
                self.sim.forward()
            except Exception:
                pass
        except Exception:
            pass
            
        return obs
    
    def get_extra_cube_position(self):
        """Get the position of the extra cube."""
        try:
            if hasattr(self, 'sim') and self.sim is not None:
                # Try different possible body names
                for body_name in ['extra_cube', 'extra_cube_main']:
                    try:
                        cube_body_id = self.sim.model.body_name2id(body_name)
                        # Use model position which is updated in reset()
                        return np.array(self.sim.model.body_pos[cube_body_id])
                    except:
                        continue
        except Exception as e:
            print(f"Error getting cube position: {e}")
        return None
    
    def set_extra_cube_position(self, pos):
        """Set the position of the extra cube."""
        try:
            if hasattr(self, 'sim') and self.sim is not None:
                cube_body_id = self.sim.model.body_name2id('extra_cube')
                self.sim.data.body_xpos[cube_body_id] = pos
                self.sim.forward()
        except Exception as e:
            print(f"⚠️ Could not set cube position: {e}")


# Register the environment
try:
    register_env(AffordanceSquare)
    print("✅ AffordanceSquare environment registered!")
except Exception as e:
    print(f"⚠️ Could not register environment: {e}")
    # Manual registration as fallback
    from robosuite.environments.base import REGISTERED_ENVS
    REGISTERED_ENVS["AffordanceSquare"] = AffordanceSquare
    print("✅ AffordanceSquare manually registered!")
