# Quick Start Guide

## Installation

### Option 1: Automated Setup (Recommended)
```bash
python setup.py
```

This will:
- Install all required packages
- Download NLTK data
- Create a sample dataset
- Verify installation

### Option 2: Manual Setup

1. **Install Python 3.8+** from python.org

2. **Create virtual environment** (recommended):
```bash
python -m venv env
# Windows
env\Scripts\activate
# Linux/Mac
source env/bin/activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Download NLTK data**:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('stopwords')"
```

## Running the Application

### Start with Tkinter (Recommended - Most Stable)
```bash
python main.py
```

### Other GUI Options

**PyQt5** (Feature-rich, professional):
```bash
python -m gui_pyqt.app
```

**wxPython** (Native look & feel):
```bash
python -m gui_wxpython.app
```

**Kivy** (Mobile-friendly):
```bash
python -m gui_kivy.app
```

**PySimpleGUI** (Simple, lightweight):
```bash
python -m gui_pysimplegui.app
```

## First-Time Usage

1. **Launch the app**:
   ```bash
   python main.py
   ```

2. **Load Dataset**:
   - Go to "Dataset" tab
   - Click "Load CSV File"
   - Select your CSV file (must have a text column)

3. **Analyze** (Optional):
   - Go to "Analysis & Suggestions" tab
   - Click "Analyze Dataset"
   - View preprocessing suggestions

4. **Preprocess**:
   - Go to "Preprocessing" tab
   - Select desired techniques
   - Click "Preview" to see sample effects
   - Click "Apply Preprocessing" to apply to entire dataset

5. **Augment** (Optional):
   - Go to "Augmentation" tab
   - Select augmentation techniques
   - Click "Apply Augmentation" to expand dataset

6. **Train Model**:
   - Go to "Model Training" tab
   - Select a model (start with Logistic Regression for speed)
   - Click "Train Model"
   - Wait for training to complete

7. **View Results**:
   - Results automatically appear in "Results" tab
   - Export results if needed

## Using Sample Data

A sample dataset is created during setup (`sample_data.csv`):
- 10 text samples with binary labels (0=negative, 1=positive)
- Perfect for testing the workflow

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'core'"
**Solution**: Make sure you're running from the project root directory
```bash
cd c:\Users\Abdullah\Desktop\nlp_prototype
python main.py
```

### Issue: "NLTK Data Not Found"
**Solution**: Download NLTK data manually
```bash
python -c "import nltk; nltk.download('all')"
```

### Issue: GPU Not Detected
**Solution**: For deep learning on GPU, install TensorFlow with GPU support
```bash
pip install tensorflow[and-cuda]
```

### Issue: Memory Error with Large Dataset
**Solution**: 
- Process smaller batches
- Reduce `max_features` in model configuration
- Skip augmentation techniques

### Issue: "No module named 'PyQt5'" or other GUI library
**Solution**: Install the specific GUI framework
```bash
pip install pyqt5          # For PyQt5
pip install wxPython       # For wxPython
pip install kivy           # For Kivy
pip install pysimplegui    # For PySimpleGUI
```

## Performance Tips

1. **Preprocessing**: Always do this before augmentation
2. **Augmentation**: Use 2-3 techniques max to avoid overfitting
3. **Model Selection**: 
   - Small dataset: Traditional models
   - Large dataset: Deep learning
4. **Training**: Start with smaller models (Logistic Regression, Naive Bayes)
5. **GPU**: Enable GPU for faster deep learning training

## Keyboard Shortcuts (Tkinter GUI)

- **Ctrl+L**: Load dataset
- **Ctrl+P**: Apply preprocessing
- **Ctrl+A**: Apply augmentation
- **Ctrl+T**: Train model
- **Ctrl+E**: Export results

## Tips for Best Results

### Preprocessing
- Always remove punctuation if it's not meaningful
- Remove numbers unless they're important
- Remove stopwords for classification tasks
- Keep stopwords for sequence generation tasks

### Augmentation
- Use Synonym Replacement for small datasets
- Use Back Translation for high-quality augmentation
- Combine multiple techniques for diversity
- Don't over-augment (2-3x original size is usually enough)

### Model Selection
- **Binary Classification**: Logistic Regression, SVM
- **Multi-class**: Random Forest, XGBoost
- **Complex Patterns**: LSTM, BERT
- **Production Use**: Traditional models (faster, smaller)

### Features
- **Text Length**: Longer texts may need different preprocessing
- **Language**: Ensure stopwords match your text language
- **Domain**: Technical text may need custom preprocessing

## Creating Your Own Dataset

Your CSV file should have:
- A column with text (named 'text', 'content', 'review', etc.)
- A column with labels (named 'label', 'class', 'category', etc.)

Example format:
```csv
text,label
"Great product, highly recommended",1
"Terrible quality, waste of money",0
"Amazing! Will buy again",1
```

## Exporting Results

Results can be exported as:
- Text file (.txt) with metrics and classification report
- Copy/paste metrics to other applications

## Advanced Usage

### Custom Model Training
Edit `core/traditional_models.py` or `core/deep_models.py` to add custom models

### Custom Preprocessing
Edit `core/preprocessing.py` to add custom preprocessing steps

### Custom Augmentation
Edit `core/augmentation.py` to add augmentation techniques

## Support & Documentation

- Check [README.md](README.md) for full documentation
- Review code comments in `core/` modules
- Consult framework documentation:
  - Tkinter: https://docs.python.org/3/library/tkinter.html
  - PyQt5: https://www.riverbankcomputing.com/software/pyqt/
  - scikit-learn: https://scikit-learn.org/
  - TensorFlow/Keras: https://www.tensorflow.org/

## Common Workflows

### Sentiment Analysis
1. Load dataset with text and sentiment labels
2. Preprocess: Lowercase, Remove Punctuation, Remove Stopwords
3. Augment: Synonym Replacement, Back Translation
4. Train: Logistic Regression (fast) or LSTM (accurate)

### Text Classification
1. Load multi-class dataset
2. Preprocess: Lowercase, Remove Numbers, Remove Punctuation
3. Augment: Synonym Replacement, Random Insertion
4. Train: Random Forest or XGBoost

### Named Entity Recognition (Future)
1. Prepare dataset with tokens and labels
2. Keep case (don't lowercase)
3. Use LSTM or BERT models

---

**Happy NLP Processing!** 🚀
