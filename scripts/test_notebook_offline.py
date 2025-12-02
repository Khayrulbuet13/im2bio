#!/usr/bin/env python3.11
"""
Test SAM3 dependencies installation without internet access
Simulates the Kaggle offline environment using Python 3.11
"""

import sys
import os
import subprocess
import tempfile
import shutil
from pathlib import Path

# ANSI colors for output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'

def print_header(msg):
    print(f"\n{BLUE}{'='*60}{RESET}")
    print(f"{BLUE}{msg}{RESET}")
    print(f"{BLUE}{'='*60}{RESET}")

def print_success(msg):
    print(f"{GREEN}✓ {msg}{RESET}")

def print_error(msg):
    print(f"{RED}✗ {msg}{RESET}")

def print_warning(msg):
    print(f"{YELLOW}⚠ {msg}{RESET}")

def run_command(cmd, check=True, capture_output=True):
    """Run command and return result"""
    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=capture_output,
        text=True
    )
    if check and result.returncode != 0:
        print_error(f"Command failed: {cmd}")
        if result.stderr:
            print(f"  Error: {result.stderr}")
        return None
    return result

def main():
    print_header("SAM3 Dependencies Offline Test")
    
    # Get paths
    base_dir = Path(__file__).parent.absolute()
    dataset_dir = base_dir / "sam3_dependencies"
    wheels_dir = dataset_dir / "wheels"
    sam3_dir = dataset_dir / "sam3_package"
    
    # Check dataset exists
    print("\n[Step 1] Checking dataset location...")
    if not dataset_dir.exists():
        print_error(f"Dataset not found: {dataset_dir}")
        print("  Run: bash download_sam3_dependencies.sh")
        return False
    print_success(f"Dataset found: {dataset_dir}")
    
    # Create temporary virtual environment for testing
    print("\n[Step 2] Creating temporary test environment...")
    with tempfile.TemporaryDirectory() as tmpdir:
        venv_dir = Path(tmpdir) / "test_venv"
        
        print(f"  Creating venv with Python 3.11...")
        result = run_command(f"python3.11 -m venv {venv_dir}")
        if result is None:
            print_error("Failed to create virtual environment")
            return False
        
        # Get paths to venv executables
        if sys.platform == 'win32':
            pip_cmd = f"{venv_dir}/Scripts/pip.exe"
            python_cmd = f"{venv_dir}/Scripts/python.exe"
        else:
            pip_cmd = f"{venv_dir}/bin/pip"
            python_cmd = f"{venv_dir}/bin/python"
        
        print_success("Virtual environment created")
        
        # Install wheels WITHOUT internet
        print("\n[Step 3] Installing wheels (no internet)...")
        install_cmd = f"{pip_cmd} install --no-index --find-links {wheels_dir} {wheels_dir}/*.whl"
        print(f"  Command: {install_cmd}")
        
        result = run_command(install_cmd, capture_output=False)
        if result is None or result.returncode != 0:
            print_error("Failed to install wheels")
            return False
        print_success("Wheels installed successfully")
        
        # Install SAM3 package
        print("\n[Step 4] Installing SAM3 package...")
        sam3_install_cmd = f"cd {sam3_dir} && {pip_cmd} install -e ."
        print(f"  Command: {sam3_install_cmd}")
        
        result = run_command(sam3_install_cmd, capture_output=False)
        if result is None or result.returncode != 0:
            print_error("Failed to install SAM3 package")
            return False
        print_success("SAM3 package installed successfully")
        
        # Test imports
        print("\n[Step 5] Testing imports...")
        
        test_script = f"""
import sys
sys.path.insert(0, '{sam3_dir}')

print("Testing decord...")
try:
    import decord
    print("✓ decord imported successfully")
except Exception as e:
    print(f"✗ Failed to import decord: {{e}}")
    sys.exit(1)

print("\\nTesting pycocotools...")
try:
    import pycocotools
    print("✓ pycocotools imported successfully")
except Exception as e:
    print(f"✗ Failed to import pycocotools: {{e}}")
    sys.exit(1)

print("\\nTesting SAM3...")
try:
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    print("✓ SAM3 imports successful")
except Exception as e:
    print(f"✗ Failed to import SAM3: {{e}}")
    sys.exit(1)

print("\\nTesting BPE vocabulary file...")
import sam3
from pathlib import Path
bpe_path = Path(sam3.__file__).parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
if bpe_path.exists():
    print(f"✓ BPE vocabulary found: {{bpe_path}}")
    import gzip
    with gzip.open(bpe_path, 'rb') as f:
        content = f.read(100)
        print(f"  File size: {{bpe_path.stat().st_size / 1024 / 1024:.2f}} MB")
        print("✓ BPE vocabulary is readable")
else:
    print(f"✗ BPE vocabulary not found: {{bpe_path}}")
    sys.exit(1)

print("\\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
"""
        
        result = subprocess.run(
            [python_cmd, "-c", test_script],
            capture_output=False,
            text=True
        )
        
        if result.returncode != 0:
            print_error("Import tests failed")
            return False
    
    print_header("Test Summary")
    print_success("All dependency tests passed!")
    print("\nThe dataset is ready for Kaggle upload.")
    print("\nNext steps:")
    print("  1. Review UPLOAD_INSTRUCTIONS.md")
    print("  2. Upload to Kaggle using: kaggle datasets create")
    print("  3. Use submission_notebook_no_internet.ipynb on Kaggle")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

