from PyQt5.QtWidgets import *
from PyQt5.QtCore import Qt, QThread, pyqtSignal
import pandas as pd
import threading
from core.preprocessing import preprocess, PREPROCESSING_OPTIONS
from core.augmentation import AUGMENTATION_TECHNIQUES
from core.analyzer import analyze_dataset, suggest
from core.traditional_models import TRADITIONAL_MODELS
from core.deep_models import DEEP_MODELS
from core.metrics import evaluate_detailed, get_metrics_summary


class TrainingThread(QThread):
    """Worker thread for model training"""
    progress = pyqtSignal(int)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    
    def __init__(self, model_name, text, labels, model_dict):
        super().__init__()
        self.model_name = model_name
        self.text = text
        self.labels = labels
        self.model_dict = model_dict
    
    def run(self):
        try:
            self.progress.emit(10)
            
            if self.model_name in TRADITIONAL_MODELS:
                train_func = TRADITIONAL_MODELS[self.model_name]
            else:
                train_func = DEEP_MODELS[self.model_name]
            
            result = train_func(self.text, self.labels)
            model = result[0]
            X_test = result[1]
            y_test = result[2]
            
            self.progress.emit(50)
            
            metrics = evaluate_detailed(model, X_test, y_test)
            self.progress.emit(100)
            
            self.finished.emit(metrics)
        except Exception as e:
            self.error.emit(str(e))


class PyQtNLPApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.df = None
        self.processed_df = None
        self.text_column = None
        self.label_column = None
        self.model = None
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize UI"""
        self.setWindowTitle("NLP Preprocessing & Augmentation Tool - PyQt5")
        self.setGeometry(100, 100, 1400, 900)
        
        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create tab widget
        self.tabs = QTabWidget()
        main_layout = QVBoxLayout(central_widget)
        main_layout.addWidget(self.tabs)
        
        # Create tabs
        self.create_dataset_tab()
        self.create_preprocessing_tab()
        self.create_augmentation_tab()
        self.create_analysis_tab()
        self.create_model_tab()
        self.create_results_tab()
    
    def create_dataset_tab(self):
        """Dataset tab"""
        tab = QWidget()
        layout = QVBoxLayout()
        
        # Button group
        button_layout = QHBoxLayout()
        load_btn = QPushButton("Load CSV File")
        load_btn.clicked.connect(self.load_dataset)
        button_layout.addWidget(load_btn)
        layout.addLayout(button_layout)
        
        # Info display
        self.dataset_info = QTextEdit()
        self.dataset_info.setReadOnly(True)
        layout.addWidget(self.dataset_info)
        
        tab.setLayout(layout)
        self.tabs.addTab(tab, "Dataset")
    
    def create_preprocessing_tab(self):
        """Preprocessing tab"""
        tab = QWidget()
        main_layout = QHBoxLayout()
        
        # Left panel
        left_panel = QVBoxLayout()
        left_panel.addWidget(QLabel("Preprocessing Options:"))
        
        self.preprocess_checks = {}
        for option in PREPROCESSING_OPTIONS.keys():
            check = QCheckBox(option)
            check.setChecked(True)
            self.preprocess_checks[option] = check
            left_panel.addWidget(check)
        
        left_panel.addSpacing(20)
        
        apply_btn = QPushButton("Apply Preprocessing")
        apply_btn.clicked.connect(self.apply_preprocessing)
        left_panel.addWidget(apply_btn)
        
        preview_btn = QPushButton("Preview")
        preview_btn.clicked.connect(self.preview_preprocessing)
        left_panel.addWidget(preview_btn)
        
        left_panel.addStretch()
        
        # Right panel
        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Preview:"))
        
        self.preprocess_preview = QTextEdit()
        self.preprocess_preview.setReadOnly(True)
        right_layout.addWidget(self.preprocess_preview)
        
        # Add panels to main layout
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setMaximumWidth(250)
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        
        right_widget = QWidget()
        right_widget.setLayout(right_layout)
        splitter.addWidget(right_widget)
        
        main_layout.addWidget(splitter)
        tab.setLayout(main_layout)
        self.tabs.addTab(tab, "Preprocessing")
    
    def create_augmentation_tab(self):
        """Augmentation tab"""
        tab = QWidget()
        main_layout = QHBoxLayout()
        
        # Left panel
        left_panel = QVBoxLayout()
        left_panel.addWidget(QLabel("Augmentation Techniques:"))
        
        self.augment_checks = {}
        for technique in AUGMENTATION_TECHNIQUES.keys():
            check = QCheckBox(technique)
            self.augment_checks[technique] = check
            left_panel.addWidget(check)
        
        left_panel.addSpacing(20)
        
        apply_btn = QPushButton("Apply Augmentation")
        apply_btn.clicked.connect(self.apply_augmentation)
        left_panel.addWidget(apply_btn)
        
        preview_btn = QPushButton("Preview")
        preview_btn.clicked.connect(self.preview_augmentation)
        left_panel.addWidget(preview_btn)
        
        left_panel.addStretch()
        
        # Right panel
        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Augmented Samples:"))
        
        self.augment_preview = QTextEdit()
        self.augment_preview.setReadOnly(True)
        right_layout.addWidget(self.augment_preview)
        
        # Add panels
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setMaximumWidth(250)
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        
        right_widget = QWidget()
        right_widget.setLayout(right_layout)
        splitter.addWidget(right_widget)
        
        main_layout.addWidget(splitter)
        tab.setLayout(main_layout)
        self.tabs.addTab(tab, "Augmentation")
    
    def create_analysis_tab(self):
        """Analysis tab"""
        tab = QWidget()
        layout = QVBoxLayout()
        
        analyze_btn = QPushButton("Analyze Dataset")
        analyze_btn.clicked.connect(self.analyze_dataset)
        layout.addWidget(analyze_btn)
        
        self.analysis_text = QTextEdit()
        self.analysis_text.setReadOnly(True)
        layout.addWidget(self.analysis_text)
        
        tab.setLayout(layout)
        self.tabs.addTab(tab, "Analysis")
    
    def create_model_tab(self):
        """Model training tab"""
        tab = QWidget()
        main_layout = QHBoxLayout()
        
        # Left panel
        left_panel = QVBoxLayout()
        
        left_panel.addWidget(QLabel("Traditional Models:"))
        self.trad_model_combo = QComboBox()
        self.trad_model_combo.addItems(TRADITIONAL_MODELS.keys())
        left_panel.addWidget(self.trad_model_combo)
        
        left_panel.addSpacing(20)
        
        left_panel.addWidget(QLabel("Deep Learning Models:"))
        self.deep_model_combo = QComboBox()
        self.deep_model_combo.addItems(DEEP_MODELS.keys())
        left_panel.addWidget(self.deep_model_combo)
        
        left_panel.addSpacing(20)
        
        train_btn = QPushButton("Train Model")
        train_btn.clicked.connect(self.train_model)
        left_panel.addWidget(train_btn)
        
        left_panel.addStretch()
        
        # Right panel
        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Training Output:"))
        
        self.train_output = QTextEdit()
        self.train_output.setReadOnly(True)
        right_layout.addWidget(self.train_output)
        
        self.progress_bar = QProgressBar()
        right_layout.addWidget(self.progress_bar)
        
        # Add panels
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setMaximumWidth(250)
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        
        right_widget = QWidget()
        right_widget.setLayout(right_layout)
        splitter.addWidget(right_widget)
        
        main_layout.addWidget(splitter)
        tab.setLayout(main_layout)
        self.tabs.addTab(tab, "Model Training")
    
    def create_results_tab(self):
        """Results tab"""
        tab = QWidget()
        layout = QVBoxLayout()
        
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        layout.addWidget(self.results_text)
        
        export_btn = QPushButton("Export Results")
        export_btn.clicked.connect(self.export_results)
        layout.addWidget(export_btn)
        
        tab.setLayout(layout)
        self.tabs.addTab(tab, "Results")
    
    def load_dataset(self):
        """Load dataset"""
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Dataset", "", "CSV Files (*.csv);;Excel Files (*.xlsx)")
        
        if not file_path:
            return
        
        try:
            self.df = pd.read_csv(file_path) if file_path.endswith('.csv') else pd.read_excel(file_path)
            self.processed_df = self.df.copy()
            self.display_dataset_info()
            QMessageBox.information(self, "Success", f"Loaded {len(self.df)} samples")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load: {str(e)}")
    
    def display_dataset_info(self):
        """Display dataset info"""
        info = f"""DATASET INFORMATION
{'='*60}

Shape: {self.df.shape[0]} × {self.df.shape[1]}
Columns: {', '.join(self.df.columns)}

{self.df.head().to_string()}

Missing Values:
{self.df.isnull().sum().to_string()}
"""
        self.dataset_info.setText(info)
        
        # Auto-detect columns
        for col in self.df.columns:
            if self.df[col].dtype == 'object' and self.text_column is None:
                self.text_column = col
            elif self.label_column is None and col not in ['text', 'content']:
                self.label_column = col
    
    def preview_preprocessing(self):
        """Preview preprocessing"""
        if self.df is None:
            QMessageBox.warning(self, "Warning", "Load dataset first")
            return
        
        text = f"PREPROCESSING PREVIEW\n{'='*80}\n\n"
        sample = self.df[self.text_column].head(3)
        
        text += "ORIGINAL:\n"
        for i, s in enumerate(sample, 1):
            text += f"{i}. {s}\n\n"
        
        options = {key: self.preprocess_checks[key].isChecked() for key in PREPROCESSING_OPTIONS.keys()}
        # Map checkbox names to function parameters
        param_map = {
            'Lowercasing': 'lowercase',
            'Remove Punctuation': 'remove_punct',
            'Remove Numbers': 'remove_numbers',
            'Remove Stopwords': 'remove_stopwords',
            'Remove Extra Whitespace': 'remove_extra_whitespace'
        }
        
        params = {param_map[k]: v for k, v in options.items()}
        processed = preprocess(sample, **params)
        
        text += "\n" + "="*80 + "\nPREPROCESSED:\n"
        for i, s in enumerate(processed, 1):
            text += f"{i}. {s}\n\n"
        
        self.preprocess_preview.setText(text)
    
    def apply_preprocessing(self):
        """Apply preprocessing"""
        if self.df is None:
            QMessageBox.warning(self, "Warning", "Load dataset first")
            return
        
        try:
            options = {key: self.preprocess_checks[key].isChecked() for key in PREPROCESSING_OPTIONS.keys()}
            param_map = {
                'Lowercasing': 'lowercase',
                'Remove Punctuation': 'remove_punct',
                'Remove Numbers': 'remove_numbers',
                'Remove Stopwords': 'remove_stopwords',
                'Remove Extra Whitespace': 'remove_extra_whitespace'
            }
            params = {param_map[k]: v for k, v in options.items()}
            self.processed_df[self.text_column] = preprocess(self.df[self.text_column], **params)
            QMessageBox.information(self, "Success", "Preprocessing applied")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
    
    def preview_augmentation(self):
        """Preview augmentation"""
        if self.processed_df is None:
            QMessageBox.warning(self, "Warning", "Apply preprocessing first")
            return
        
        text = f"AUGMENTATION PREVIEW\n{'='*80}\n\n"
        sample = self.processed_df[self.text_column].head(1)
        
        text += "ORIGINAL:\n"
        for i, s in enumerate(sample, 1):
            text += f"{i}. {s}\n\n"
        
        for technique, check in self.augment_checks.items():
            if check.isChecked():
                try:
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    augmented = aug_func(sample)
                    text += f"\n{technique}:\n"
                    for i, s in enumerate(augmented, 1):
                        text += f"  {i}. {s}\n"
                except Exception as e:
                    text += f"\n{technique}: Error - {str(e)}\n"
        
        self.augment_preview.setText(text)
    
    def apply_augmentation(self):
        """Apply augmentation"""
        if self.processed_df is None:
            QMessageBox.warning(self, "Warning", "Apply preprocessing first")
            return
        
        try:
            augmented_dfs = [self.processed_df.copy()]
            
            for technique, check in self.augment_checks.items():
                if check.isChecked():
                    aug_df = self.processed_df.copy()
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    aug_df[self.text_column] = aug_func(self.processed_df[self.text_column])
                    augmented_dfs.append(aug_df)
            
            self.processed_df = pd.concat(augmented_dfs, ignore_index=True)
            QMessageBox.information(self, "Success", f"New size: {len(self.processed_df)}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
    
    def analyze_dataset(self):
        """Analyze dataset"""
        if self.df is None:
            QMessageBox.warning(self, "Warning", "Load dataset first")
            return
        
        try:
            analysis = analyze_dataset(self.df)
            text = f"""DATASET ANALYSIS
{'='*80}

Total Samples: {analysis['total_samples']}
Columns: {', '.join(analysis['columns'])}

Suggestions: {', '.join(analysis.get('suggestions', ['None']))}

Text Statistics:
  Average Length: {analysis.get('avg_text_length', 'N/A')}
  Max Length: {analysis.get('max_text_length', 'N/A')}
  Min Length: {analysis.get('min_text_length', 'N/A')}
"""
            self.analysis_text.setText(text)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
    
    def train_model(self):
        """Train model"""
        if self.processed_df is None:
            QMessageBox.warning(self, "Warning", "Process data first")
            return
        
        # Get selected model
        model_name = self.trad_model_combo.currentText() if self.trad_model_combo.currentIndex() >= 0 else None
        if not model_name:
            model_name = self.deep_model_combo.currentText()
        
        self.train_output.setText(f"Training {model_name}...\n")
        
        # Create and start training thread
        self.training_thread = TrainingThread(
            model_name,
            self.processed_df[self.text_column],
            self.processed_df[self.label_column],
            {**TRADITIONAL_MODELS, **DEEP_MODELS}
        )
        self.training_thread.progress.connect(self.update_progress)
        self.training_thread.finished.connect(self.on_training_finished)
        self.training_thread.error.connect(self.on_training_error)
        self.training_thread.start()
    
    def update_progress(self, value):
        """Update progress bar"""
        self.progress_bar.setValue(value)
    
    def on_training_finished(self, metrics):
        """Handle training completion"""
        summary = get_metrics_summary(metrics)
        self.results_text.setText(summary)
        self.tabs.setCurrentIndex(5)  # Switch to results tab
        QMessageBox.information(self, "Success", "Training completed!")
    
    def on_training_error(self, error):
        """Handle training error"""
        QMessageBox.critical(self, "Training Error", error)
    
    def export_results(self):
        """Export results"""
        file_path, _ = QFileDialog.getSaveFileName(self, "Export Results", "", "Text Files (*.txt)")
        
        if file_path:
            try:
                with open(file_path, 'w') as f:
                    f.write(self.results_text.toPlainText())
                QMessageBox.information(self, "Success", f"Exported to {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))


if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    window = PyQtNLPApp()
    window.show()
    sys.exit(app.exec_())