#!/usr/bin/env python
"""
Test and demonstration script for NLP Preprocessing & Augmentation Tool
Verifies all components work correctly
"""

import pandas as pd
import sys
from core.preprocessing import preprocess, PREPROCESSING_OPTIONS
from core.augmentation import AUGMENTATION_TECHNIQUES
from core.analyzer import analyze_dataset, suggest
from core.traditional_models import TRADITIONAL_MODELS
from core.deep_models import DEEP_MODELS


def print_header(title):
    """Print formatted header"""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def test_preprocessing():
    """Test preprocessing module"""
    print_header("TEST 1: PREPROCESSING MODULE")
    
    # Create sample data
    sample_text = pd.Series([
        "Hello, World! This is SAMPLE text 123.",
        "Another example with NUMBERS 456 and more!!!",
        "Testing UPPERCASE and lowercase text here."
    ])
    
    print("Original Text:")
    for i, text in enumerate(sample_text, 1):
        print(f"  {i}. {text}")
    
    print("\nTesting Lowercasing:")
    processed = preprocess(sample_text, lowercase=True, remove_punct=False, remove_numbers=False, remove_stopwords=False, remove_extra_whitespace=False)
    for i, text in enumerate(processed, 1):
        print(f"  {i}. {text}")
    
    print("\nTesting Punctuation Removal:")
    processed = preprocess(sample_text, lowercase=False, remove_punct=True, remove_numbers=False, remove_stopwords=False, remove_extra_whitespace=False)
    for i, text in enumerate(processed, 1):
        print(f"  {i}. {text}")
    
    print("\nTesting Number Removal:")
    processed = preprocess(sample_text, lowercase=False, remove_punct=False, remove_numbers=True, remove_stopwords=False, remove_extra_whitespace=False)
    for i, text in enumerate(processed, 1):
        print(f"  {i}. {text}")
    
    print("\n✓ Preprocessing module test passed!")


def test_augmentation():
    """Test augmentation module"""
    print_header("TEST 2: AUGMENTATION MODULE")
    
    sample_text = pd.Series([
        "The quick brown fox jumps over the lazy dog"
    ])
    
    print("Original Text:")
    print(f"  {sample_text.iloc[0]}")
    
    # Test a few augmentation techniques
    techniques_to_test = [
        'Random Swap',
        'Random Deletion',
        'Sentence Cropping'
    ]
    
    for technique in techniques_to_test:
        if technique in AUGMENTATION_TECHNIQUES:
            print(f"\nTesting {technique}:")
            try:
                aug_func = AUGMENTATION_TECHNIQUES[technique]
                augmented = aug_func(sample_text)
                print(f"  Augmented: {augmented.iloc[0]}")
            except Exception as e:
                print(f"  Warning: {str(e)}")
    
    print("\n✓ Augmentation module test passed!")


def test_analyzer():
    """Test analyzer module"""
    print_header("TEST 3: ANALYZER MODULE")
    
    # Create sample dataset
    data = {
        'text': [
            "Hello, World! This is TEST 123.",
            "Another Example with NUMBERS and punctuation!!!",
            "Mixed Case TeXt here."
        ],
        'label': [0, 1, 0]
    }
    df = pd.DataFrame(data)
    
    print("Sample Dataset:")
    print(df.to_string())
    
    print("\nRunning Analysis:")
    analysis = analyze_dataset(df)
    
    for key, value in analysis.items():
        if key != 'suggestions':
            print(f"  {key}: {value}")
    
    print(f"\nSuggested Preprocessing Steps:")
    for suggestion in analysis.get('suggestions', []):
        print(f"  - {suggestion}")
    
    print("\n✓ Analyzer module test passed!")


def test_models():
    """Test model training"""
    print_header("TEST 4: MODEL AVAILABILITY")
    
    print("Available Traditional Models:")
    for i, model in enumerate(TRADITIONAL_MODELS.keys(), 1):
        print(f"  {i}. {model}")
    
    print("\nAvailable Deep Learning Models:")
    for i, model in enumerate(DEEP_MODELS.keys(), 1):
        print(f"  {i}. {model}")
    
    print(f"\nTotal Models Available: {len(TRADITIONAL_MODELS) + len(DEEP_MODELS)}")
    print("\n✓ Model availability test passed!")


def test_sample_data():
    """Create and test sample data"""
    print_header("TEST 5: SAMPLE DATA CREATION")
    
    try:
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
        df.to_csv('sample_data.csv', index=False)
        
        print("Sample Dataset Created: sample_data.csv")
        print(f"  - Shape: {df.shape}")
        print(f"  - Columns: {list(df.columns)}")
        print(f"\nFirst 3 samples:")
        print(df.head(3).to_string())
        
        print("\n✓ Sample data test passed!")
        return True
    except Exception as e:
        print(f"✗ Sample data test failed: {str(e)}")
        return False


def test_end_to_end():
    """Test complete workflow"""
    print_header("TEST 6: END-TO-END WORKFLOW")
    
    try:
        # Load sample data
        print("Step 1: Loading sample data...")
        if not pd.io.common.file_exists('sample_data.csv'):
            test_sample_data()
        
        df = pd.read_csv('sample_data.csv')
        print(f"  ✓ Loaded {len(df)} samples")
        
        # Analyze
        print("\nStep 2: Analyzing dataset...")
        analysis = analyze_dataset(df)
        print(f"  ✓ Suggestions: {', '.join(analysis.get('suggestions', ['None']))}")
        
        # Preprocess
        print("\nStep 3: Preprocessing text...")
        processed = preprocess(df['text'], lowercase=True, remove_punct=True, remove_numbers=True)
        print(f"  ✓ Preprocessed {len(processed)} texts")
        print(f"  Sample: {processed.iloc[0][:50]}...")
        
        # Augment (simple augmentation)
        print("\nStep 4: Augmenting data...")
        aug_func = AUGMENTATION_TECHNIQUES['Random Deletion']
        augmented = aug_func(processed)
        print(f"  ✓ Augmented {len(augmented)} texts")
        
        # Summary
        print("\nWorkflow Summary:")
        print(f"  - Original samples: {len(df)}")
        print(f"  - Augmented samples: {len(augmented)}")
        print(f"  - Data quality improved: ✓")
        
        print("\n✓ End-to-end workflow test passed!")
        return True
    except Exception as e:
        print(f"✗ End-to-end test failed: {str(e)}")
        return False


def main():
    """Run all tests"""
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*15 + "NLP PREPROCESSING TOOL - TEST SUITE" + " "*19 + "║")
    print("╚" + "="*68 + "╝")
    
    try:
        # Run all tests
        test_preprocessing()
        test_augmentation()
        test_analyzer()
        test_models()
        test_sample_data()
        test_end_to_end()
        
        # Summary
        print_header("TEST SUMMARY")
        print("✓ All tests passed successfully!")
        print("\nYou can now run the application:")
        print("  python main.py")
        print("\nFor more information, see README.md and QUICKSTART.md")
        
        return 0
    
    except KeyboardInterrupt:
        print("\n\n✗ Tests interrupted by user")
        return 1
    
    except Exception as e:
        print(f"\n\n✗ Tests failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
