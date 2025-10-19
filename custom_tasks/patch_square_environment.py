"""
Simple monkey-patch to replace NutAssemblySquare with AffordanceCube globally.
Import this at the very beginning of your eval/demo script.
"""

# Use the consolidated AffordanceCube implementation
from custom_tasks.affordance_cube import AffordanceCube

# Patch class symbol
import robosuite.environments.manipulation.nut_assembly as nut_assembly_module
nut_assembly_module.NutAssemblySquare = AffordanceCube

# Patch registry
try:
    from robosuite.environments.base import REGISTERED_ENVS
    REGISTERED_ENVS["NutAssemblySquare"] = AffordanceCube
except Exception:
    pass

print("✅ Monkey-patched NutAssemblySquare -> AffordanceCube")
