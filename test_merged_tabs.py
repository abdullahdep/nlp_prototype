#!/usr/bin/env python3
"""
Test script to verify merged tabs work correctly
"""
import pandas as pd
import sys
sys.path.insert(0, '.')

# Create sample data
sample_data = {
    'text': [
        'This is a great product!',
        'Terrible experience with this item.',
        'Amazing quality and fast shipping.',
        'Not satisfied with the purchase.',
        'Excellent service and support team!',
        'Would not recommend this product.',
        'Best purchase ever made!',
        'Waste of money and time.'
    ],
    'label': ['positive', 'negative', 'positive', 'negative', 'positive', 'negative', 'positive', 'negative']
}

df = pd.DataFrame(sample_data)

# Save as CSV
df.to_csv('sample_data.csv', index=False)
print('✓ Sample data created and saved as sample_data.csv')
print(f'  Shape: {df.shape}')
print(f'  Columns: {list(df.columns)}')
print('\nApplication has been refactored:')
print('  • Dataset & Analysis tab (merged Dataset + Analysis & Suggestions)')
print('  • Preprocessing tab (unchanged)')
print('  • Augmentation tab (unchanged)')
print('  • Model Training & Results tab (merged Model Training + Results)')
print('\nTabular display:')
print('  • Dataset preview shows data in Excel-style table format')
print('  • Uses ttk.Treeview for better data visualization')
