"""
Thin wrapper to run the existing expert demo sequence but with our custom
AffordanceSquare environment (via monkey patch). No policy inference involved.
"""

import sys
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import ipdb  # noqa: F401

# Ensure NutAssemblySquare resolves to AffordanceSquare
from custom_tasks.patch_square_environment import *  # noqa: F401,F403

# Reuse the original expert script’s CLI and logic
from expert_demo import main as expert_main

if __name__ == '__main__':
    expert_main()


