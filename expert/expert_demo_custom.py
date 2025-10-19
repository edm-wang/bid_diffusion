"""
Thin wrapper to run the existing expert demo sequence but with our custom
AffordanceSquare environment (via monkey patch). No policy inference involved.
"""

import sys
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import ipdb  # noqa: F401
import os
from datetime import datetime

# Ensure NutAssemblySquare resolves to AffordanceSquare
from custom_tasks.patch_square_environment import *  # noqa: F401,F403

# Reuse the original expert script's CLI and logic
from expert_demo import main as expert_main

if __name__ == '__main__':
    # Override output_dir with custom format if no -o/--output_dir provided
    has_o = any(arg in ('-o', '--output_dir') for arg in sys.argv)
    if not has_o:
        custom_output_dir = f'eval/expert/{datetime.now().strftime("%m%d_%H%M%S")}'
        print(f"🎲 ExpertDemoCustom: Custom output directory: {custom_output_dir}")
        sys.argv.extend(['-o', custom_output_dir])
        sys.argv.extend(['-n', 50])
    expert_main()


