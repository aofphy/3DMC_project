#!/usr/bin/env python3
print("Testing imports...")
try:
    import pmcxcl
    print("✓ pmcxcl imported")
except ImportError as e:
    print(f"✗ pmcxcl failed: {e}")

try:
    import numpy as np
    print("✓ numpy imported")
except ImportError as e:
    print(f"✗ numpy failed: {e}")

try:
    import shapely
    print("✓ shapely imported")
except ImportError as e:
    print(f"✗ shapely failed: {e}")

try:
    import trimesh
    print("✓ trimesh imported")
except ImportError as e:
    print(f"✗ trimesh failed: {e}")

print("All imports completed")
