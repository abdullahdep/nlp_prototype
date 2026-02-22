#!/usr/bin/env python
"""
Setup script for NLP Preprocessing & Augmentation Tool
Installs required packages and sets up the environment
"""

import subprocess
import sys
import os


def install_requirements():
    """Install required packages from requirements.txt"""
    print("="*60)
    print("Installing required packages...")
    print("="*60)
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("\n✓ All packages installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error installing packages: {e}")
        return False
    
    return True


def download_nltk_data():
    """Download required NLTK data"""
    print("\n" + "="*60)
    print("Downloading NLTK data...")
    print("="*60)
    
    try:
        import nltk
        
        datasets = ['punkt', 'wordnet', 'stopwords', 'averaged_perceptron_tagger']
        
        for dataset in datasets:
            print(f"Downloading {dataset}...", end=" ")
            try:
                nltk.download(dataset, quiet=True)
                print("✓")
            except Exception as e:
                print(f"✗ ({str(e)})")
        
        print("\n✓ NLTK data setup complete!")
    except ImportError:
        print("✗ NLTK not installed. Please install requirements first.")
        return False
    
    return True


def create_sample_data():
    """Create sample dataset for testing"""
    print("\n" + "="*60)
    print("Creating sample dataset...")
    print("="*60)
    
    try:
        import pandas as pd
        
        # Create sample data
        data = {
            'text': [
                'This is a great product! I really love it.',
                'Terrible quality, very disappointed.',
                'Amazing service and fast delivery!',
                'Not worth the money. Poor quality.',
                'Best purchase ever! Highly recommended.',
                'Waste of time. Do not buy.',
                'Excellent product, exceeded expectations.',
                'Worst experience ever. Very frustrated.',
                'Love it! Five stars without hesitation.',
                'Completely useless. Avoid at all costs.'
            ],
            'label': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        }
        
        df = pd.DataFrame(data)
        
        # Save as CSV
        sample_file = 'sample_data.csv'
        df.to_csv(sample_file, index=False)
        
        print(f"✓ Sample dataset created: {sample_file}")
        print(f"  - 10 text samples")
        print(f"  - Binary classification (0=negative, 1=positive)")
    
    except Exception as e:
        print(f"✗ Error creating sample data: {str(e)}")
        return False
    
    return True


def verify_installation():
    """Verify that all packages are installed correctly"""
    print("\n" + "="*60)
    print("Verifying installation...")
    print("="*60)
    
    packages = [
        'pandas',
        'numpy',
        'nltk',
        'sklearn',
        'tensorflow',
        'transformers',
        'torch',
        'xgboost',
        'lightgbm'
    ]
    
    all_ok = True
    
    for package in packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - NOT INSTALLED")
            all_ok = False
    
    if all_ok:
        print("\n✓ All packages verified successfully!")
    else:
        print("\n✗ Some packages are missing. Please run: pip install -r requirements.txt")
    
    return all_ok


def main():
    """Main setup function"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*15 + "NLP TOOL SETUP SCRIPT" + " "*24 + "║")
    print("╚" + "="*58 + "╝")
    print()
    
    # Step 1: Install requirements
    if not install_requirements():
        print("\nSetup failed. Please install requirements manually.")
        return False
    
    # Step 2: Download NLTK data
    if not download_nltk_data():
        print("\nWarning: NLTK data setup failed. You may need to download manually.")
    
    # Step 3: Create sample data
    if not create_sample_data():
        print("\nWarning: Could not create sample data.")
    
    # Step 4: Verify installation
    if not verify_installation():
        print("\nSetup completed with some warnings.")
        return True
    
    print("\n" + "="*60)
    print("SETUP COMPLETE!")
    print("="*60)
    print("\nYou can now run the application:")
    print("  - Tkinter (recommended): python main.py")
    print("  - PyQt5: python -m gui_pyqt.app")
    print("  - wxPython: python -m gui_wxpython.app")
    print("  - Kivy: python -m gui_kivy.app")
    print("  - PySimpleGUI: python -m gui_pysimplegui.app")
    print("\nFor more information, see README.md")
    print()
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
