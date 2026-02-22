#!/usr/bin/env python
"""
NLP Preprocessing & Augmentation Tool
Main entry point for the application
"""

import tkinter as tk
import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui_tkinter.app import NLPApp


def main():
    """Main entry point"""
    print("="*60)
    print("NLP Preprocessing & Augmentation Tool")
    print("="*60)
    print("\nLaunching GUI...")
    
    root = tk.Tk()
    app = NLPApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
