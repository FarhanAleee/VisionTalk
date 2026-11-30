"""
ONE-COMMAND INSTALLER
Installs everything with better timeout handling
"""
import subprocess
import sys
import time

def run_command(cmd, description):
    """Run a command with error handling"""
    print("\n" + "=" * 60)
    print(f"📦 {description}")
    print("=" * 60)
    print(f"Running: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n✅ {description} - SUCCESS")
        return True
    except subprocess.CalledProcessError:
        print(f"\n❌ {description} - FAILED")
        return False

def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║       AUTOMATED INSTALLATION SCRIPT                          ║
║       Installing all dependencies with timeout fixes         ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    steps = [
        {
            "cmd": [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
            "desc": "Updating pip",
            "required": False
        },
        {
            "cmd": [sys.executable, "-m", "pip", "install", "pillow", "numpy", 
                   "matplotlib", "nltk", "tqdm"],
            "desc": "Installing basic packages",
            "required": True
        },
        {
            "cmd": [sys.executable, "-m", "pip", "install", "torch", "torchvision",
                   "--index-url", "https://download.pytorch.org/whl/cpu",
                   "--timeout", "300"],
            "desc": "Installing PyTorch (CPU version)",
            "required": True
        }
    ]
    
    failed_steps = []
    
    for i, step in enumerate(steps, 1):
        print(f"\n{'='*60}")
        print(f"STEP {i}/{len(steps)}")
        print(f"{'='*60}")
        
        success = run_command(step["cmd"], step["desc"])
        
        if not success and step["required"]:
            failed_steps.append(step["desc"])
        
        time.sleep(1)
    
    # Summary
    print("\n\n" + "=" * 60)
    print("INSTALLATION SUMMARY")
    print("=" * 60)
    
    if not failed_steps:
        print("\n✅ ALL PACKAGES INSTALLED SUCCESSFULLY!\n")
        print("Next steps:")
        print("1. Run: python test_setup.py")
        print("2. Run: python download_data.py")
        print("=" * 60)
    else:
        print("\n❌ Some installations failed:")
        for step in failed_steps:
            print(f"   - {step}")
        
        print("\n💡 SOLUTIONS:")
        print("\n1. Check your internet connection")
        print("2. Run this script again (sometimes works on retry)")
        print("3. Try using a mobile hotspot or different network")
        print("\n4. Install PyTorch manually:")
        print("   Visit: https://pytorch.org/get-started/locally/")
        print("   Select: Stable, Windows, Pip, Python, CPU")
        print("   Run the command shown")
        print("=" * 60)

if __name__ == "__main__":
    main()
