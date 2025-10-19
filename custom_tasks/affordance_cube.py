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
                 handle_offset=0.12,  # distance from nut center to handle side (m)
                 side_offset=0.12,    # distance from nut center to left/right sides (m)
                 min_clearance=0.1,   # minimum clearance from nut center (m)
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
        print(f"🎲 [AffordanceCube] reset() START")
        
        # Check cube position BEFORE parent reset
        try:
            cube_body_id = self.sim.model.body_name2id('extra_cube_main')
            cube_pos_before = self.sim.data.body_xpos[cube_body_id].copy()
            print(f"🎲 [AffordanceCube] BEFORE super().reset() - Cube: {cube_pos_before}")
        except Exception as e:
            print(f"🎲 [AffordanceCube] Could not get cube position before reset: {e}")
        
        # Call parent reset
        print(f"🎲 [AffordanceCube] Calling super().reset()")
        obs = super().reset()
        print(f"🎲 [AffordanceCube] super().reset() COMPLETE")
        
        # Check cube position AFTER parent reset
        try:
            cube_body_id = self.sim.model.body_name2id('extra_cube_main')
            cube_pos_after = self.sim.data.body_xpos[cube_body_id].copy()
            print(f"🎲 [AffordanceCube] AFTER super().reset() - Cube: {cube_pos_after}")
        except Exception as e:
            print(f"🎲 [AffordanceCube] Could not get cube position after reset: {e}")
        
        # Place the cube beside the nut
        if self._add_cube_flag:
            print(f"🎲 [AffordanceCube] Calling _place_cube_beside_nut()")
            self._place_cube_beside_nut()
            print(f"🎲 [AffordanceCube] _place_cube_beside_nut() COMPLETE")
        
        # Check final cube position
        try:
            cube_body_id = self.sim.model.body_name2id('extra_cube_main')
            cube_pos_final = self.sim.data.body_xpos[cube_body_id].copy()
            print(f"🎲 [AffordanceCube] FINAL position - Cube: {cube_pos_final}")
        except Exception as e:
            print(f"🎲 [AffordanceCube] Could not get final cube position: {e}")
        
        print(f"🎲 [AffordanceCube] reset() END")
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
    
    def _place_cube_beside_nut(self):
        """Place the cube beside the nut at the configured offset."""
        print(f"🎲 [AffordanceCube] _place_cube_beside_nut() START")
        try:
            # Get nut position and orientation
            nut_pose = self.sim.data.body_xpos[self.obj_body_id['SquareNut']].copy()
            nut_mat = self.sim.data.body_xmat[self.obj_body_id['SquareNut']].copy()
            nut_yaw = R.from_matrix(nut_mat.reshape(3, 3)).as_euler('xyz')[2]
            
            print(f"🎲 [AffordanceCube] Nut position: {nut_pose}")
            print(f"🎲 [AffordanceCube] Nut yaw: {nut_yaw}")
            
            # Choose which side to place cube on
            side = self._choose_side()
            print(f"🎲 [AffordanceCube] Placing cube on side: {side}")
            
            # Calculate target position in world XY
            nut_xy = nut_pose[:2]
            target_xy = self._target_xy_for_side(nut_xy, nut_yaw, side)
            print(f"🎲 [AffordanceCube] Target XY: {target_xy} (offset from nut: {target_xy - nut_xy})")
            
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
            print(f"🎲 [AffordanceCube] Final cube position: {new_pos}")
            
            # Check current cube position before update
            try:
                cube_body_id = self.sim.model.body_name2id('extra_cube_main')
                current_pos = self.sim.data.body_xpos[cube_body_id].copy()
                print(f"🎲 [AffordanceCube] Current cube position before update: {current_pos}")
            except Exception as e:
                print(f"🎲 [AffordanceCube] Could not get current cube position: {e}")
            
            # DETAILED COORDINATE DEBUGGING
            print(f"🔍 [COORDINATE DEBUG] ==========================================")
            print(f"🔍 [COORDINATE DEBUG] About to apply position: {new_pos}")
            
            # Check what's in the model before we change it
            try:
                body_id = self.sim.model.body_name2id('extra_cube_main')
                original_model_pos = self.sim.model.body_pos[body_id].copy()
                original_data_pos = self.sim.data.body_xpos[body_id].copy()
                print(f"🔍 [COORDINATE DEBUG] BEFORE update:")
                print(f"🔍 [COORDINATE DEBUG]   sim.model.body_pos[{body_id}] = {original_model_pos}")
                print(f"🔍 [COORDINATE DEBUG]   sim.data.body_xpos[{body_id}] = {original_data_pos}")
                
                # Check if cube has a parent body
                parent_id = self.sim.model.body_parentid[body_id]
                if parent_id != 0:  # 0 is world body
                    parent_name = self.sim.model.body_id2name(parent_id)
                    parent_pos = self.sim.data.body_xpos[parent_id].copy()
                    print(f"🔍 [COORDINATE DEBUG] Cube has parent body {parent_id} ({parent_name}) at: {parent_pos}")
                    
                    # Calculate what the relative position should be
                    relative_pos = new_pos - parent_pos
                    print(f"🔍 [COORDINATE DEBUG] Relative position should be: {relative_pos}")
                    print(f"🔍 [COORDINATE DEBUG] (target_pos - parent_pos = {new_pos} - {parent_pos})")
                else:
                    print(f"🔍 [COORDINATE DEBUG] Cube has no parent (parent_id=0), should use absolute coordinates")
                
                # Check for joints affecting this body
                print(f"🔍 [COORDINATE DEBUG] Checking for joints affecting cube body {body_id}...")
                for jnt_id in range(self.sim.model.njnt):
                    jnt_bodyid = self.sim.model.jnt_bodyid[jnt_id]
                    if jnt_bodyid == body_id:
                        jnt_name = self.sim.model.joint_id2name(jnt_id)
                        jnt_type = self.sim.model.jnt_type[jnt_id]
                        jnt_pos = self.sim.data.qpos[self.sim.model.jnt_qposadr[jnt_id]:self.sim.model.jnt_qposadr[jnt_id] + self.sim.model.jnt_dofadr[jnt_id]]
                        print(f"🔍 [COORDINATE DEBUG] Found joint {jnt_id} ({jnt_name}) type={jnt_type} affecting cube, qpos={jnt_pos}")
                
                # COMPARE WITH SQUARE NUT: Check how the square nut is configured
                print(f"🔍 [COORDINATE DEBUG] ========== COMPARING WITH SQUARE NUT ==========")
                try:
                    nut_body_id = self.obj_body_id['SquareNut']
                    print(f"🔍 [COORDINATE DEBUG] Square nut body ID: {nut_body_id}")
                    
                    # Check nut's parent
                    nut_parent_id = self.sim.model.body_parentid[nut_body_id]
                    print(f"🔍 [COORDINATE DEBUG] Square nut parent ID: {nut_parent_id}")
                    
                    # Check nut's DOFs
                    nut_dofadr = self.sim.model.body_dofadr[nut_body_id]
                    nut_dofnum = self.sim.model.body_dofnum[nut_body_id]
                    print(f"🔍 [COORDINATE DEBUG] Square nut dofadr={nut_dofadr}, dofnum={nut_dofnum}")
                    
                    if nut_dofnum > 0:
                        nut_qpos = self.sim.data.qpos[nut_dofadr:nut_dofadr + nut_dofnum]
                        print(f"🔍 [COORDINATE DEBUG] Square nut qpos: {nut_qpos}")
                        print(f"🔍 [COORDINATE DEBUG] Square nut has {nut_dofnum} DOFs - SAME AS CUBE!")
                    else:
                        print(f"🔍 [COORDINATE DEBUG] Square nut has NO DOFs - DIFFERENT FROM CUBE!")
                    
                    # Check nut's joints
                    print(f"🔍 [COORDINATE DEBUG] Checking joints affecting square nut...")
                    for jnt_id in range(self.sim.model.njnt):
                        jnt_bodyid = self.sim.model.jnt_bodyid[jnt_id]
                        if jnt_bodyid == nut_body_id:
                            jnt_name = self.sim.model.joint_id2name(jnt_id)
                            jnt_type = self.sim.model.jnt_type[jnt_id]
                            print(f"🔍 [COORDINATE DEBUG] Square nut joint: {jnt_id} ({jnt_name}) type={jnt_type}")
                            
                except Exception as e:
                    print(f"🔍 [COORDINATE DEBUG] Error checking square nut: {e}")
                print(f"🔍 [COORDINATE DEBUG] ==================================================")
                
                # Check if cube body is free (has free joint)
                cube_dofadr = self.sim.model.body_dofadr[body_id]
                cube_dofnum = self.sim.model.body_dofnum[body_id]
                print(f"🔍 [COORDINATE DEBUG] Cube body dofadr={cube_dofadr}, dofnum={cube_dofnum}")
                if cube_dofnum > 0:
                    print(f"🔍 [COORDINATE DEBUG] Cube has {cube_dofnum} DOFs starting at {cube_dofadr}")
                    cube_qpos = self.sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum]
                    print(f"🔍 [COORDINATE DEBUG] Current cube qpos: {cube_qpos}")
                    
                    if cube_dofnum == 7:  # Free joint: [qw, qx, qy, qz, x, y, z]
                        print(f"🔍 [COORDINATE DEBUG] FREE JOINT detected!")
                        print(f"🔍 [COORDINATE DEBUG] Current position from qpos: [{cube_qpos[4]}, {cube_qpos[5]}, {cube_qpos[6]}]")
                        print(f"🔍 [COORDINATE DEBUG] Target position: {new_pos}")
                        print(f"🔍 [COORDINATE DEBUG] *** SOLUTION: Need to update qpos[4:7], not body_pos! ***")
                    elif cube_dofnum == 6:  # Free joint without quaternion: [x, y, z, rx, ry, rz]
                        print(f"🔍 [COORDINATE DEBUG] 6-DOF FREE JOINT detected!")
                        print(f"🔍 [COORDINATE DEBUG] Current position from qpos: [{cube_qpos[0]}, {cube_qpos[1]}, {cube_qpos[2]}]")
                        print(f"🔍 [COORDINATE DEBUG] Target position: {new_pos}")
                        print(f"🔍 [COORDINATE DEBUG] *** SOLUTION: Need to update qpos[0:3], not body_pos! ***")
                else:
                    print(f"🔍 [COORDINATE DEBUG] Cube has no DOFs (fixed body)")
                
            except Exception as e:
                print(f"🔍 [COORDINATE DEBUG] Error checking parent: {e}")
            
            # *** CORRECT APPROACH: Update qpos instead of body_pos ***
            print(f"🔍 [QPOS UPDATE] ==========================================")
            print(f"🔍 [QPOS UPDATE] Applying CORRECT method: updating qpos instead of body_pos")
            
            try:
                body_id = self.sim.model.body_name2id('extra_cube_main')
                
                # Get cube's DOF information
                cube_dofadr = self.sim.model.body_dofadr[body_id]
                cube_dofnum = self.sim.model.body_dofnum[body_id]
                print(f"🔍 [QPOS UPDATE] Cube DOF address: {cube_dofadr}, DOF count: {cube_dofnum}")
                
                # Get current qpos for the cube
                current_qpos = self.sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum].copy()
                print(f"🔍 [QPOS UPDATE] Current cube qpos: {current_qpos}")
                
                if cube_dofnum == 6:  # 6-DOF free joint: Need to figure out the format!
                    print(f"🔍 [QPOS UPDATE] 6-DOF free joint detected")
                    print(f"🔍 [QPOS UPDATE] Current qpos: {current_qpos}")
                    print(f"🔍 [QPOS UPDATE] Current body_xpos: {self.sim.data.body_xpos[body_id]}")
                    print(f"🔍 [QPOS UPDATE] Target position: {new_pos}")
                    
                    # *** DEBUG: Try to understand the qpos format ***
                    print(f"🔍 [QPOS FORMAT DEBUG] Analyzing 6-DOF qpos format...")
                    print(f"🔍 [QPOS FORMAT DEBUG] qpos[0] = {current_qpos[0]}")
                    print(f"🔍 [QPOS FORMAT DEBUG] qpos[1] = {current_qpos[1]}")  
                    print(f"🔍 [QPOS FORMAT DEBUG] qpos[2] = {current_qpos[2]}")
                    print(f"🔍 [QPOS FORMAT DEBUG] qpos[3] = {current_qpos[3]}")
                    print(f"🔍 [QPOS FORMAT DEBUG] qpos[4] = {current_qpos[4]}")
                    print(f"🔍 [QPOS FORMAT DEBUG] qpos[5] = {current_qpos[5]}")
                    
                    # Check if any of these match the actual position
                    actual_pos = self.sim.data.body_xpos[body_id]
                    print(f"🔍 [QPOS FORMAT DEBUG] Actual position: {actual_pos}")
                    
                    # Test different interpretations
                    if np.allclose(current_qpos[0:3], actual_pos, atol=1e-3):
                        print(f"🔍 [QPOS FORMAT DEBUG] ✅ Format is [x, y, z, rx, ry, rz]")
                        pos_indices = [0, 1, 2]
                    elif np.allclose(current_qpos[3:6], actual_pos, atol=1e-3):
                        print(f"🔍 [QPOS FORMAT DEBUG] ✅ Format is [rx, ry, rz, x, y, z]")
                        pos_indices = [3, 4, 5]
                    elif np.allclose([current_qpos[2], current_qpos[3], current_qpos[4]], actual_pos, atol=1e-3):
                        print(f"🔍 [QPOS FORMAT DEBUG] ✅ Format is [?, ?, x, y, z, ?]")
                        pos_indices = [2, 3, 4]
                    else:
                        print(f"🔍 [QPOS FORMAT DEBUG] ❌ Cannot determine qpos format!")
                        print(f"🔍 [QPOS FORMAT DEBUG] Trying all combinations...")
                        for i in range(4):  # Try different starting positions
                            test_pos = current_qpos[i:i+3]
                            if len(test_pos) == 3:
                                dist = np.linalg.norm(test_pos - actual_pos)
                                print(f"🔍 [QPOS FORMAT DEBUG] qpos[{i}:{i+3}] = {test_pos}, distance = {dist:.6f}")
                        pos_indices = [0, 1, 2]  # Default fallback
                    
                    # Update position using the determined indices
                    new_qpos = current_qpos.copy()
                    new_qpos[pos_indices[0]] = new_pos[0]
                    new_qpos[pos_indices[1]] = new_pos[1] 
                    new_qpos[pos_indices[2]] = new_pos[2]
                    print(f"🔍 [QPOS UPDATE] Using indices {pos_indices} for position")
                    print(f"🔍 [QPOS UPDATE] New qpos: {new_qpos}")
                    
                    # Apply the update
                    self.sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum] = new_qpos
                    print(f"🔍 [QPOS UPDATE] ✅ Updated sim.data.qpos[{cube_dofadr}:{cube_dofadr + cube_dofnum}] = {new_qpos}")
                    
                elif cube_dofnum == 7:  # 7-DOF free joint: [qw, qx, qy, qz, x, y, z]
                    print(f"🔍 [QPOS UPDATE] 7-DOF free joint detected")
                    print(f"🔍 [QPOS UPDATE] Current quaternion from qpos[0:4]: {current_qpos[0:4]}")
                    print(f"🔍 [QPOS UPDATE] Current position from qpos[4:7]: {current_qpos[4:7]}")
                    print(f"🔍 [QPOS UPDATE] Target position: {new_pos}")
                    
                    # Update position (keep existing quaternion)
                    new_qpos = current_qpos.copy()
                    new_qpos[4:7] = new_pos
                    print(f"🔍 [QPOS UPDATE] New qpos: {new_qpos}")
                    
                    # Apply the update
                    self.sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum] = new_qpos
                    print(f"🔍 [QPOS UPDATE] ✅ Updated sim.data.qpos[{cube_dofadr}:{cube_dofadr + cube_dofnum}] = {new_qpos}")
                    
                else:
                    print(f"🔍 [QPOS UPDATE] ❌ Unexpected DOF count: {cube_dofnum}")
                    
            except Exception as e:
                print(f"⚠️ [QPOS UPDATE] Error updating qpos: {e}")
            
            # LEGACY: Also update body_pos for comparison (should be overridden)
            print(f"🔍 [QPOS UPDATE] Also updating body_pos (for comparison - should be overridden)")
            try:
                body_id = self.sim.model.body_name2id('extra_cube_main')
                old_body_pos = self.sim.model.body_pos[body_id].copy()
                self.sim.model.body_pos[body_id] = new_pos
                print(f"🔍 [QPOS UPDATE] Updated sim.model.body_pos[{body_id}]: {old_body_pos} -> {new_pos}")
            except Exception as e:
                print(f"⚠️ Could not update cube body position: {e}")
            
            # Update geom position as well
            try:
                geom_id = self.sim.model.geom_name2id('extra_cube_g0')
                original_geom_pos = self.sim.model.geom_pos[geom_id].copy()
                self.sim.model.geom_pos[geom_id] = new_pos
                print(f"🔍 [QPOS UPDATE] Updated sim.model.geom_pos[{geom_id}]: {original_geom_pos} -> {new_pos}")
            except Exception as e:
                print(f"⚠️ Could not update cube geom position: {e}")
            
            print(f"🔍 [QPOS UPDATE] ==========================================")
            
            # Update simulation and see what happens
            print(f"🔍 [QPOS VERIFICATION] Calling sim.forward()...")
            self.sim.forward()
            print(f"🔍 [QPOS VERIFICATION] sim.forward() COMPLETE")
            
            # *** CRITICAL TEST: Check if qpos approach worked ***
            print(f"🔍 [QPOS VERIFICATION] ==========================================")
            print(f"🔍 [QPOS VERIFICATION] Testing if qpos approach WORKED...")
            
            try:
                cube_body_id = self.sim.model.body_name2id('extra_cube_main')
                
                # Check qpos after sim.forward()
                cube_dofadr = self.sim.model.body_dofadr[cube_body_id]
                cube_dofnum = self.sim.model.body_dofnum[cube_body_id]
                qpos_after_forward = self.sim.data.qpos[cube_dofadr:cube_dofadr + cube_dofnum].copy()
                print(f"🔍 [QPOS VERIFICATION] qpos after sim.forward(): {qpos_after_forward}")
                
                # Check body positions after sim.forward()
                model_pos_after = self.sim.model.body_pos[cube_body_id].copy()
                data_pos_after = self.sim.data.body_xpos[cube_body_id].copy()
                print(f"🔍 [QPOS VERIFICATION] sim.model.body_pos after: {model_pos_after}")
                print(f"🔍 [QPOS VERIFICATION] sim.data.body_xpos after: {data_pos_after}")
                
                # *** KEY TEST: Does data position match our target? ***
                if np.allclose(data_pos_after, new_pos, atol=1e-3):
                    print(f"🔍 [QPOS VERIFICATION] ✅ SUCCESS! Data position matches target!")
                    print(f"🔍 [QPOS VERIFICATION] ✅ qpos approach WORKED!")
                    distance_from_target = np.linalg.norm(data_pos_after - new_pos)
                    print(f"🔍 [QPOS VERIFICATION] ✅ Distance from target: {distance_from_target:.6f}m")
                else:
                    print(f"🔍 [QPOS VERIFICATION] ❌ FAILED! Data position does NOT match target!")
                    print(f"🔍 [QPOS VERIFICATION] ❌ Expected: {new_pos}")
                    print(f"🔍 [QPOS VERIFICATION] ❌ Got:      {data_pos_after}")
                    distance_from_target = np.linalg.norm(data_pos_after - new_pos)
                    print(f"🔍 [QPOS VERIFICATION] ❌ Distance from target: {distance_from_target:.6f}m")
                
                # Check if qpos stayed consistent
                if cube_dofnum == 6:
                    qpos_position = qpos_after_forward[0:3]
                elif cube_dofnum == 7:
                    qpos_position = qpos_after_forward[4:7]
                else:
                    qpos_position = None
                
                if qpos_position is not None:
                    if np.allclose(qpos_position, new_pos, atol=1e-6):
                        print(f"🔍 [QPOS VERIFICATION] ✅ qpos position stayed consistent: {qpos_position}")
                    else:
                        print(f"🔍 [QPOS VERIFICATION] ❌ qpos position changed!")
                        print(f"🔍 [QPOS VERIFICATION] ❌ Expected: {new_pos}")
                        print(f"🔍 [QPOS VERIFICATION] ❌ qpos shows: {qpos_position}")
                
                # Check if data position matches qpos position
                if qpos_position is not None and np.allclose(data_pos_after, qpos_position, atol=1e-6):
                    print(f"🔍 [QPOS VERIFICATION] ✅ data_pos matches qpos_pos - system is consistent!")
                else:
                    print(f"🔍 [QPOS VERIFICATION] ❌ data_pos does NOT match qpos_pos - system inconsistent!")
                
            except Exception as e:
                print(f"🔍 [QPOS VERIFICATION] Error during verification: {e}")
            
            print(f"🔍 [QPOS VERIFICATION] ==========================================")
            
            # Force update data directly and see if it sticks
            try:
                cube_body_id = self.sim.model.body_name2id('extra_cube_main')
                print(f"🔍 [COORDINATE DEBUG] Force updating sim.data.body_xpos[{cube_body_id}] = {new_pos}")
                self.sim.data.body_xpos[cube_body_id] = new_pos
                
                # Final verification
                actual_pos = self.sim.data.body_xpos[cube_body_id].copy()
                distance = np.linalg.norm(nut_pose - actual_pos)
                print(f"🔍 [COORDINATE DEBUG] FINAL VERIFICATION:")
                print(f"🔍 [COORDINATE DEBUG]   Actual cube pos: {actual_pos}")
                print(f"🔍 [COORDINATE DEBUG]   Distance from nut: {distance:.4f}m")
                print(f"🔍 [COORDINATE DEBUG] ==========================================")
            except Exception as e:
                print(f"⚠️ Could not update cube data position: {e}")
                
        except Exception as e:
            print(f"⚠️ Error placing cube beside nut: {e}")
        
        print(f"🎲 [AffordanceCube] _place_cube_beside_nut() END")
    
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

