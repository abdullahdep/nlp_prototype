import string
import re
import pandas as pd
from collections import Counter


def suggest(text_series):
    """Suggest preprocessing techniques based on dataset analysis"""
    suggestions = []
    
    # Check for uppercase letters
    if any(any(c.isupper() for c in str(t)) for t in text_series):
        suggestions.append("Lowercasing")
    
    # Check for punctuation
    if any(any(c in string.punctuation for c in str(t)) for t in text_series):
        suggestions.append("Remove Punctuation")
    
    # Check for numbers
    if any(any(c.isdigit() for c in str(t)) for t in text_series):
        suggestions.append("Remove Numbers")
    
    # Check for extra whitespace
    if any('  ' in str(t) for t in text_series):
        suggestions.append("Remove Extra Whitespace")
    
    return suggestions


def analyze_dataset(df):
    """Comprehensive dataset analysis"""
    analysis = {
        'total_samples': len(df),
        'missing_values': df.isnull().sum().to_dict(),
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'text_column': None,
        'text_candidates': []
    }
    
    # Find all object-type columns (potential text columns)
    text_candidates = []
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                avg_length = df[col].astype(str).str.len().mean()
                text_candidates.append((col, avg_length))
            except:
                pass
    
    # Sort by average text length (longer texts are more likely to be text columns)
    text_candidates.sort(key=lambda x: x[1], reverse=True)
    analysis['text_candidates'] = [col for col, _ in text_candidates]
    
    # Set the most likely text column (longest average text)
    if text_candidates:
        text_col = text_candidates[0][0]
        analysis['text_column'] = text_col
        try:
            analysis['avg_text_length'] = df[text_col].astype(str).str.len().mean()
            analysis['max_text_length'] = df[text_col].astype(str).str.len().max()
            analysis['min_text_length'] = df[text_col].astype(str).str.len().min()
            analysis['suggestions'] = suggest(df[text_col])
        except:
            pass
    
    return analysis


def get_statistics(text_series):
    """Get detailed statistics about text data"""
    stats = {
        'total_documents': len(text_series),
        'avg_length': text_series.str.len().mean(),
        'max_length': text_series.str.len().max(),
        'min_length': text_series.str.len().min(),
        'avg_words': text_series.str.split().apply(len).mean(),
        'avg_unique_words': text_series.apply(lambda x: len(set(str(x).split()))).mean()
    }
    return stats


def get_class_distribution(labels):
    """Get the distribution of classes"""
    dist = labels.value_counts().to_dict()
    return dist