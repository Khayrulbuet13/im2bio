#!/usr/bin/env python
"""
Helper script to authenticate with HuggingFace Hub
"""
import sys
from huggingface_hub import login

def main():
    print("="*60)
    print("HuggingFace Authentication Setup")
    print("="*60)
    print()
    print("You need a HuggingFace token to download the SAM3 model.")
    print()
    print("Steps:")
    print("1. Go to: https://huggingface.co/settings/tokens")
    print("2. Create a new token (Read access is sufficient)")
    print("3. Request access to facebook/sam3: https://huggingface.co/facebook/sam3")
    print("4. Paste your token below when prompted")
    print()
    print("="*60)
    print()
    
    try:
        # This will prompt for the token and save it
        login(add_to_git_credential=False)
        print()
        print("✓ Authentication successful!")
        print("Your token has been saved. You can now run feature extraction.")
        return 0
    except Exception as e:
        print(f"✗ Authentication failed: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())

