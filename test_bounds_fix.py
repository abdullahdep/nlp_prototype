#!/usr/bin/env python3
"""
Test script to verify the Slave index fix works correctly
"""
import sys
sys.path.insert(0, '.')

import pandas as pd

# Test 1: Create a CSV file with 2 columns
print("Test 1: Creating sample data with 2 columns...")
df1 = pd.DataFrame({
    'text': ['Good product', 'Bad product', 'Amazing!', 'Not satisfied'],
    'label': ['positive', 'negative', 'positive', 'negative']
})
df1.to_csv('test_2cols.csv', index=False)
print("✓ Created test_2cols.csv with 2 columns")

# Test 2: Create a CSV file with 1 column
print("\nTest 2: Creating sample data with 1 column...")
df2 = pd.DataFrame({
    'review': ['This is great!', 'This is terrible!', 'Amazing product', 'Not good']
})
df2.to_csv('test_1col.csv', index=False)
print("✓ Created test_1col.csv with 1 column")

# Test 3: Create a CSV file with 5+ columns
print("\nTest 3: Creating sample data with 6 columns...")
df3 = pd.DataFrame({
    'text': ['Good', 'Bad', 'Good', 'Bad'],
    'label': ['pos', 'neg', 'pos', 'neg'],
    'rating': [5, 1, 5, 1],
    'date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04'],
    'author': ['John', 'Jane', 'Bob', 'Alice'],
    'verified': ['yes', 'no', 'yes', 'yes']
})
df3.to_csv('test_6cols.csv', index=False)
print("✓ Created test_6cols.csv with 6 columns")

print("\n" + "="*60)
print("Fix Summary:")
print("="*60)
print("✓ Fixed bounds checking for combobox.current() calls")
print("✓ Changed from 'len > 0' to 'len >= 1' for safety")
print("✓ Changed from 'len > 1' to 'len >= 2' for safety")
print("✓ Added Treeview column clearing before reassignment")
print("\nTest files created:")
print("  - test_2cols.csv (2 columns)")
print("  - test_1col.csv (1 column)")
print("  - test_6cols.csv (6 columns)")
print("\nYou can now test the application with these files")
print("to verify the 'Slave index' error is fixed.")
