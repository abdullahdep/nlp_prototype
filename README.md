# NLP Preprocessing & Augmentation Tool

A comprehensive Python application for NLP text preprocessing, data augmentation, and model training with multiple GUI framework options.

## Features

### 1. Dataset Management
- Load CSV/Excel files
- Automatic column detection for text and labels
- Dataset statistics and analysis
- Missing value detection

### 2. Preprocessing Techniques
- Lowercasing
- Punctuation removal
- Number removal
- Stopword removal
- Extra whitespace cleanup
- Live preview of preprocessing effects

### 3. Data Augmentation Techniques
- **Synonym Replacement**: Replace words with their synonyms
- **Random Insertion**: Insert random synonyms
- **Random Swap**: Swap words randomly
- **Random Deletion**: Delete words with probability
- **Back Translation**: Translate to another language and back
- **Paraphrasing**: Generate paraphrases
- **Sentence Shuffling**: Shuffle sentence order
- **Sentence Cropping/Truncation**: Crop lengthy texts
- **Noise Injection**: Add random character noise

### 4. Traditional Machine Learning Models
- Logistic Regression
- Naive Bayes
- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- XGBoost
- LightGBM

### 5. Deep Learning Models
- RNN (Recurrent Neural Networks)
- LSTM (Long Short-Term Memory)
- GRU (Gated Recurrent Units)
- CNN (Convolutional Neural Networks)
- Bidirectional LSTM
- BERT (via transformers)
- DistilBERT

### 6. Dataset Analysis
- Automatic preprocessing suggestions based on data inspection
- Text statistics (length, word count, unique words)
- Class distribution analysis
- Missing value detection

### 7. Model Evaluation
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Detailed Classification Report
- Result export to text file

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. Clone or download the project:
```bash
cd nlp_prototype
```

2. Create a virtual environment (recommended):
```bash
python -m venv env
# On Windows
env\Scripts\activate
# On Linux/Mac
source env/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download required NLTK data:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('stopwords')"
```

## Usage

### Run Tkinter GUI (Recommended)
```bash
python main.py
```

Or directly:
```bash
python -m gui_tkinter.app
```

### Run Other GUI Frameworks

**PyQt5:**
```bash
python -m gui_pyqt.app
```

**wxPython:**
```bash
python -m gui_wxpython.app
```

**Kivy:**
```bash
python -m gui_kivy.app
```

**PySimpleGUI:**
```bash
python -m gui_pysimplegui.app
```

## Workflow

1. **Load Dataset**: Click "Dataset" tab → "Load CSV File"
2. **Analyze**: Go to "Analysis & Suggestions" tab → "Analyze Dataset"
3. **Preprocess**: 
   - Go to "Preprocessing" tab
   - Select desired techniques
   - Click "Preview" to see effects
   - Click "Apply Preprocessing"
4. **Augment** (optional):
   - Go to "Augmentation" tab
   - Select augmentation techniques
   - Click "Preview" to see augmented samples
   - Click "Apply Augmentation"
5. **Train Model**:
   - Go to "Model Training" tab
   - Select model (Traditional or Deep Learning)
   - Click "Train Model"
6. **View Results**:
   - Go to "Results" tab
   - See evaluation metrics
   - Export results if needed

## Project Structure

```
nlp_prototype/
├── core/
│   ├── analyzer.py          # Dataset analysis & suggestions
│   ├── augmentation.py      # Data augmentation techniques
│   ├── deep_models.py       # Deep learning models
│   ├── metrics.py           # Evaluation metrics
│   ├── preprocessing.py     # Text preprocessing
│   └── traditional_models.py # Traditional ML models
├── gui_tkinter/
│   └── app.py               # Tkinter GUI (Main)
├── gui_pyqt/
│   └── app.py               # PyQt5 GUI
├── gui_wxpython/
│   └── app.py               # wxPython GUI
├── gui_kivy/
│   └── app.py               # Kivy GUI
├── gui_pysimplegui/
│   └── app.py               # PySimpleGUI GUI
├── notebooks/
│   ├── colab_version.ipynb  # Colab notebook
│   └── experimentation.ipynb # Experimentation notebook
├── main.py                  # Main entry point
├── requirements.txt         # Dependencies
└── README.md               # This file
```

## Supported Data Formats

- CSV (.csv)
- Excel (.xlsx)
- Other delimited files (with manual adjustment)

## Model Selection Guide

### Choose Traditional Models when:
- Dataset is small (<10K samples)
- You need fast training and inference
- You want simple, interpretable models
- Limited computational resources

### Choose Deep Learning when:
- Dataset is large (>50K samples)
- You need better accuracy
- You have GPU support
- Complex text patterns need to be learned

## Configuration

### Text Column Detection
The app automatically detects text columns. If detection fails, ensure your text column is named one of:
- `text`, `content`, `data`, `comment`, `review`, `message`

For other column names, you may need to manually specify in the code.

### Model Parameters
You can modify model parameters in the respective module files:
- `core/traditional_models.py`
- `core/deep_models.py`

## Troubleshooting

### NLTK Data Missing
```bash
python -c "import nltk; nltk.download('all')"
```

### Memory Error with Large Datasets
- Reduce `max_features` in TfidfVectorizer (default: 5000)
- Process data in batches
- Use deep learning with less augmentation

### GPU Not Detected
Ensure TensorFlow can access GPU:
```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Import Errors
Make sure all requirements are installed:
```bash
pip install -r requirements.txt --upgrade
```

## Performance Tips

1. **Preprocessing**: Apply before augmentation
2. **Augmentation**: Limit to 2-3 techniques to avoid overfitting
3. **Model Selection**: Use traditional models for baseline, then try deep learning
4. **Training**: Start with smaller datasets to test the pipeline
5. **GPU Training**: Enable GPU in TensorFlow for faster deep learning training

## Future Enhancements

- [ ] Support for multi-label classification
- [ ] Real-time metrics visualization
- [ ] Model comparison tool
- [ ] Hyperparameter tuning
- [ ] Advanced augmentation techniques
- [ ] PDF and text file input support
- [ ] Batch prediction mode
- [ ] Model saving/loading
- [ ] Cross-validation support

## Dependencies

See `requirements.txt` for complete dependencies. Key packages:
- **pandas**: Data manipulation
- **scikit-learn**: Traditional ML models
- **tensorflow/keras**: Deep learning
- **transformers**: BERT models
- **nltk**: Natural Language Toolkit
- **xgboost/lightgbm**: Gradient boosting
- **nlpaug**: Advanced augmentation

## License

MIT License - Feel free to use and modify

## Support

For issues or questions, refer to the documentation in each module or check the specific framework's documentation:
- Tkinter: https://docs.python.org/3/library/tkinter.html
- PyQt5: https://www.riverbankcomputing.com/software/pyqt/
- wxPython: https://wxpython.org/
- Kivy: https://kivy.org/
- PySimpleGUI: https://pysimplegui.readthedocs.io/

---

**Created**: 2026
**Version**: 1.0.0
