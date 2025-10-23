#!/usr/bin/env python3
"""
Setup script for EGriDTBP Dynamics Package
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages."""
    print("🚀 Installing EGriDTBP Dynamics Package Dependencies...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing dependencies: {e}")
        return False

def verify_installation():
    """Verify that all required packages are installed."""
    print("\n🔍 Verifying installation...")
    
    required_packages = [
        "cv2", "numpy", "matplotlib", "mediapipe", "scipy"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == "cv2":
                import cv2
            elif package == "numpy":
                import numpy
            elif package == "matplotlib":
                import matplotlib
            elif package == "mediapipe":
                import mediapipe
            elif package == "scipy":
                import scipy
            print(f"✅ {package} - OK")
        except ImportError:
            print(f"❌ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        return False
    else:
        print("\n🎉 All packages installed successfully!")
        return True

def main():
    """Main setup function."""
    print("🏈 EGriDTBP Dynamics Package Setup")
    print("=" * 40)
    
    # Check if requirements.txt exists
    if not os.path.exists("requirements.txt"):
        print("❌ requirements.txt not found!")
        return False
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Verify installation
    if not verify_installation():
        return False
    
    print("\n🎯 Setup complete! You can now run the analysis files.")
    print("\nQuick start:")
    print("  python EGriDTBP_Dynamics_3_class.py  # Basic analysis")
    print("  python EGriDTBP_Dynamics_9_class.py  # Advanced analysis")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

