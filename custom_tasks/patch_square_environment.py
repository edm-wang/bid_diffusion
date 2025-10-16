"""
Simple monkey-patch to replace NutAssemblySquare with our custom env globally.
Import this at the very beginning of your eval/demo script.
"""

# Choose preferred env implementation
from custom_tasks.affordance_square import AffordanceSquare
try:
    from custom_tasks.random_square import RandomSquare as _PreferredSquare
except Exception:
    _PreferredSquare = AffordanceSquare

# Patch class symbol
import robosuite.environments.manipulation.nut_assembly as nut_assembly_module
nut_assembly_module.NutAssemblySquare = _PreferredSquare

# Patch registry
try:
    from robosuite.environments.base import REGISTERED_ENVS
    REGISTERED_ENVS["NutAssemblySquare"] = _PreferredSquare
except Exception:
    pass

print("✅ Monkey-patched NutAssemblySquare ->", _PreferredSquare.__name__)
