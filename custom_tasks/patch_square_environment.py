"""
Simple monkey-patch to replace NutAssemblySquare with AffordanceCube globally.
Import this at the very beginning of your eval/demo script.
"""

# Use the consolidated AffordanceCube implementation
from custom_tasks.cube import AffordanceCube
from custom_tasks.cylinder import AffordanceCylinder

# Patch class symbol
import robosuite.environments.manipulation.nut_assembly as nut_assembly_module
nut_assembly_module.NutAssemblySquare = AffordanceCylinder

# Patch registry
try:
    from robosuite.environments.base import REGISTERED_ENVS
    REGISTERED_ENVS["NutAssemblySquare"] = AffordanceCylinder
except Exception:
    pass

print("✅ Monkey-patched NutAssemblySquare -> AffordanceCylinder")