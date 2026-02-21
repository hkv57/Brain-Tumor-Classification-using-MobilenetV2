import sys
import subprocess
import os

print("=" * 70)
print("DIAGNOSTIC REPORT: TensorFlow Import Issues in VS Code")
print("=" * 70)

# 1. Check Python executable VS Code is using
print("\n1. Python Paths:")
print(f"   sys.executable: {sys.executable}")
print(f"   sys.prefix: {sys.prefix}")
print(f"   sys.path:")
for p in sys.path[:5]:  # First 5 paths
    print(f"     - {p}")

# 2. Try to import tensorflow
print("\n2. Import Attempt:")
try:
    import tensorflow as tf
    print(f"   ✅ SUCCESS: TensorFlow {tf.__version__} imported")
    print(f"   Location: {tf.__file__}")
except ImportError as e:
    print(f"   ❌ FAILED: {e}")

# 3. Check pip list from this environment
print("\n3. Installed Packages (via pip):")
try:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "list"],
        capture_output=True,
        text=True
    )
    tf_installed = "tensorflow" in result.stdout.lower()
    print(f"   TensorFlow in pip list: {'✅ Yes' if tf_installed else '❌ No'}")
    if tf_installed:
        for line in result.stdout.split('\n'):
            if 'tensorflow' in line.lower():
                print(f"     Found: {line.strip()}")
except:
    print("   Could not run pip list")

# 4. VS Code specific paths
print("\n4. VS Code Python Extension Info:")
print("   Run 'Python: Select Interpreter' command (Ctrl+Shift+P)")
print("   Current interpreter should match: ", sys.executable)

# 5. Environment variables
print("\n5. Relevant Environment Variables:")
env_vars = ['VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONPATH', 'PATH']
for var in env_vars:
    value = os.environ.get(var, 'Not set')
    print(f"   {var}: {value[:100]}{'...' if len(value) > 100 else ''}")

print("\n" + "=" * 70)