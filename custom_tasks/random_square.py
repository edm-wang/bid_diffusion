"""
Randomized variant of AffordanceSquare that jitters the cube position each reset
and can optionally scale its size to increase difficulty.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

from .affordance_square import AffordanceSquare

try:
    from robosuite.utils.registration import register_env
except ImportError:
    from robosuite.environments.base import register_env


class RandomSquare(AffordanceSquare):
    """
    On every reset, randomly repositions the extra cube within a configurable
    XY jitter radius around the base position, and optionally rescales it.
    """

    def __init__(self, *args,
                 cube_pos=(-0.11337562, 0.16326553, 0.92),
                 cube_size=(0.02, 0.02, 0.02),
                 cube_xy_jitter=0.0,  # DISABLED: No jitter for consistent debugging
                 cube_size_scale_range=(1.0, 1.0),  # DISABLED: No size scaling for consistent debugging
                 rng_seed=None,
                 cube_side="random",
                 handle_offset=0.08, # distance from center to handle
                 side_offset=0.06, # distance from center
                 min_clearance=0.03, # not to be too close to the nut
                 **kwargs):
        # print(f"🎲 RandomSquare: Initializing with cube_size={cube_size}, jitter={cube_xy_jitter}, scale_range={cube_size_scale_range}")
        self._base_cube_pos = np.array(cube_pos, dtype=float)
        self._base_cube_size = np.array(cube_size, dtype=float)
        self._cube_xy_jitter = float(cube_xy_jitter)
        self._cube_size_scale_range = tuple(cube_size_scale_range)
        self._rng = np.random.RandomState(rng_seed)

        self._cube_side = cube_side
        self._handle_offset = handle_offset
        self._side_offset = side_offset
        self._min_clearance = min_clearance

        super().__init__(*args,
                         add_cube=True,
                         cube_pos=tuple(self._base_cube_pos.tolist()),
                         cube_size=tuple(self._base_cube_size.tolist()),
                         **kwargs)

    # -------- HELPERS --------
    def _rot2d(self, theta):
        # rotation matrix for 2D rotation
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]])

    def _choose_side(self):
        if self._cube_side == "random":
            return self._rng.choice(["left", "right", "handle"])
        else:
            return self._cube_side

    def _target_xy_for_side(self, nut_xy, nut_yaw, side):
        """
        nut_xy: world XY of nut center
        nut_yaw: scalar yaw (rad) of nut in world
        side: 'left', 'right', or 'handle'
        returns world XY where the cube should do
        """
        R = self._rot2d(nut_yaw) # rotation matrix from nut yaw

        if side == "handle":
            local = np.array([self._handle_offset, 0.0]) # +X
        elif side == "left":
            local = np.array([0.0, self._side_offset]) # +Y
        elif side == "right":
            local = np.array([0.0, -self._side_offset]) # -Y
        else:
            local = np.array([self._handle_offset, 0.0])

        return nut_xy + R @ local

    def _place_cube_beside_nut(self):
        # Get nut position and rotation
        nut_pose = self.sim.data.body_xpos[self.obj_body_id['SquareNut']].copy()
        nut_mat = self.sim.data.body_xmat[self.obj_body_id['SquareNut']].copy()
        nut_yaw = R.from_matrix(nut_mat.reshape(3, 3)).as_euler('xyz')[2]

        # Decide which side
        side = self._choose_side()
        print(f"🎲 RandomSquare._place_cube_beside_nut: Placing cube on side: {side}")

        # Base target (without jitter) in world XY
        nut_xy = nut_pose[:2]
        target_xy = self._target_xy_for_side(nut_xy, nut_yaw, side)
        print(f"🎲 RandomSquare._place_cube_beside_nut: Nut XY: {nut_xy}, Nut Yaw: {nut_yaw}, Target XY: {target_xy}")

        # Add small jitter in the side's local tangent plane (XY only)
        if self._cube_xy_jitter > 0.0:
            jitter_local = self._rng.uniform(-self._cube_xy_jitter, self._cube_xy_jitter)
            target_xy += self._rot2d(nut_yaw) @ jitter_local # convert to world coordinates

        # Ensure minimum XY clearance from nut center
        delta = target_xy - nut_xy
        dist = np.linalg.norm(delta)
        if dist < self._min_clearance:
            if dist < 1e-6: # If too close, just move along the +X axis
                delta = np.array([1.0, 0.0])
            # shrink delta to meet minimum
            delta = delta / dist * self._min_clearance
            target_xy = nut_xy + delta
        
        # Final 3D placement: match nut height
        new_pos = np.array([target_xy[0], target_xy[1], nut_pose[2]])
        print(f"🎲 RandomSquare - Final cube position: {new_pos}")

        # Apply to body and (optionally) the geom
        try:
            body_id = self.sim.model.body_name2id('extra_cube_main')
            self.sim.model.body_pos[body_id] = new_pos
        except Exception:
            pass

        try:
            geom_id = self.sim.model.geom_name2id('extra_cube_g0')
            self.sim.model.geom_pos[geom_id] = new_pos
        except Exception:
            pass

        self.sim.forward()


    def _setup_references(self):
        """Ensure first-episode placement happens (before any reset())."""
        super()._setup_references()
        try:
            nut_pos = self.sim.data.body_xpos[self.obj_body_id['SquareNut']].copy()

            # Random jitter in XY
            dx = self._rng.uniform(-self._cube_xy_jitter, self._cube_xy_jitter)
            dy = self._rng.uniform(-self._cube_xy_jitter, self._cube_xy_jitter)

            side_offset = 0.06  # 6 cm to the side of the nut
            new_pos = np.array([
                nut_pos[0] + side_offset + dx,
                nut_pos[1] + dy,
                nut_pos[2]
            ])

            try:
                body_id = self.sim.model.body_name2id('extra_cube_main')
                self.sim.model.body_pos[body_id] = new_pos
            except Exception:
                pass

            try:
                geom_id = self.sim.model.geom_name2id('extra_cube_g0')
                self.sim.model.geom_pos[geom_id] = new_pos
            except Exception:
                pass

            self.sim.forward()
            print(f"🎲 RandomSquare._setup_references: Nut pos: {nut_pos}, Cube pos: {new_pos}")
        except Exception:
            pass

    def reset(self):
        print("🎲 RandomSquare.reset() called")
        obs = super().reset()

        try:
            self._place_cube_beside_nut()
        except Exception as e:
            print(f"🎲 RandomSquare.reset: Error placing cube: {e}")
            pass

        return obs
        
        # # Get the square nut's current position and place cube beside it
        # try:
        #     # Get square nut position
        #     nut_pos = self.sim.data.body_xpos[self.obj_body_id['SquareNut']].copy()

        #     # Random jitter in XY
        #     dx = self._rng.uniform(-self._cube_xy_jitter, self._cube_xy_jitter)
        #     dy = self._rng.uniform(-self._cube_xy_jitter, self._cube_xy_jitter)
            
        #     # Place cube beside the square nut (to the right side with jitter)
        #     side_offset = 0.06  # 6 cm to the side of the nut
        #     new_pos = np.array([
        #         nut_pos[0] + side_offset + dx,
        #         nut_pos[1] + dy, 
        #         nut_pos[2]  # Match nut height
        #     ])
            
        #     print(f"🎲 RandomSquare.reset: Nut pos: {nut_pos}, Cube pos: {new_pos}")

        #     # Apply to body and (optionally) the geom
        #     try:
        #         body_id = self.sim.model.body_name2id('extra_cube_main')
        #         # print(f"🎲 RandomSquare: Found body_id={body_id}")
        #         self.sim.model.body_pos[body_id] = new_pos
        #         # print(f"🎲 RandomSquare: Applied position to body {body_id}")
        #     except Exception as e:
        #         # print(f"🎲 RandomSquare: Failed to find/update body: {e}")
        #         # List available body names for debugging
        #         # body_names = [self.sim.model.body(i).name for i in range(self.sim.model.nbody)]
        #         # print(f"🎲 RandomSquare: Available bodies: {body_names}")
        #         pass

        #     # Optional: randomly scale cube size (half sizes)
        #     smin, smax = self._cube_size_scale_range
        #     if smax > smin and smax > 0.0:
        #         scale = float(self._rng.uniform(smin, smax))
        #         new_size = (self._base_cube_size * scale).astype(float)
        #         # print(f"🎲 RandomSquare: New cube size: {new_size} (scale: {scale:.2f})")
        #         # Set geom size for the cube's main geom
        #         try:
        #             geom_id = self.sim.model.geom_name2id('extra_cube_g0')
        #             self.sim.model.geom_size[geom_id] = new_size
        #             # print(f"🎲 RandomSquare: Applied size to geom {geom_id}")
        #         except Exception as e:
        #             # print(f"🎲 RandomSquare: Failed to set geom size: {e}")
        #             pass

        #     # Also update geom position if present (keep aligned with body)
        #     try:
        #         geom_id = self.sim.model.geom_name2id('extra_cube_g0')
        #         self.sim.model.geom_pos[geom_id] = new_pos
        #     except Exception:
        #         pass

        #     self.sim.forward()
        # except Exception as e:
        #     # If any name lookup fails, just proceed with base position
        #     # print(f"🎲 RandomSquare: Failed to position cube on nut: {e}")
        #     pass

        return obs


