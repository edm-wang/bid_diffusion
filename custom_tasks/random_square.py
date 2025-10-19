"""
Randomized variant of AffordanceSquare that jitters the cube position each reset
and can optionally scale its size to increase difficulty.
"""

import numpy as np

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
                 **kwargs):
        # print(f"🎲 RandomSquare: Initializing with cube_size={cube_size}, jitter={cube_xy_jitter}, scale_range={cube_size_scale_range}")
        self._base_cube_pos = np.array(cube_pos, dtype=float)
        self._base_cube_size = np.array(cube_size, dtype=float)
        self._cube_xy_jitter = float(cube_xy_jitter)
        self._cube_size_scale_range = tuple(cube_size_scale_range)
        self._rng = np.random.RandomState(rng_seed)

        super().__init__(*args,
                         add_cube=True,
                         cube_pos=tuple(self._base_cube_pos.tolist()),
                         cube_size=tuple(self._base_cube_size.tolist()),
                         **kwargs)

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
        
        # Get the square nut's current position and place cube beside it
        try:
            # Get square nut position
            nut_pos = self.sim.data.body_xpos[self.obj_body_id['SquareNut']].copy()

            # Random jitter in XY
            dx = self._rng.uniform(-self._cube_xy_jitter, self._cube_xy_jitter)
            dy = self._rng.uniform(-self._cube_xy_jitter, self._cube_xy_jitter)
            
            # Place cube beside the square nut (to the right side with jitter)
            side_offset = 0.06  # 6 cm to the side of the nut
            new_pos = np.array([
                nut_pos[0] + side_offset + dx,
                nut_pos[1] + dy, 
                nut_pos[2]  # Match nut height
            ])
            
            print(f"🎲 RandomSquare.reset: Nut pos: {nut_pos}, Cube pos: {new_pos}")

            # Apply to body and (optionally) the geom
            try:
                body_id = self.sim.model.body_name2id('extra_cube_main')
                # print(f"🎲 RandomSquare: Found body_id={body_id}")
                self.sim.model.body_pos[body_id] = new_pos
                # print(f"🎲 RandomSquare: Applied position to body {body_id}")
            except Exception as e:
                # print(f"🎲 RandomSquare: Failed to find/update body: {e}")
                # List available body names for debugging
                # body_names = [self.sim.model.body(i).name for i in range(self.sim.model.nbody)]
                # print(f"🎲 RandomSquare: Available bodies: {body_names}")
                pass

            # Optional: randomly scale cube size (half sizes)
            smin, smax = self._cube_size_scale_range
            if smax > smin and smax > 0.0:
                scale = float(self._rng.uniform(smin, smax))
                new_size = (self._base_cube_size * scale).astype(float)
                # print(f"🎲 RandomSquare: New cube size: {new_size} (scale: {scale:.2f})")
                # Set geom size for the cube's main geom
                try:
                    geom_id = self.sim.model.geom_name2id('extra_cube_g0')
                    self.sim.model.geom_size[geom_id] = new_size
                    # print(f"🎲 RandomSquare: Applied size to geom {geom_id}")
                except Exception as e:
                    # print(f"🎲 RandomSquare: Failed to set geom size: {e}")
                    pass

            # Also update geom position if present (keep aligned with body)
            try:
                geom_id = self.sim.model.geom_name2id('extra_cube_g0')
                self.sim.model.geom_pos[geom_id] = new_pos
            except Exception:
                pass

            self.sim.forward()
        except Exception as e:
            # If any name lookup fails, just proceed with base position
            # print(f"🎲 RandomSquare: Failed to position cube on nut: {e}")
            pass

        return obs


