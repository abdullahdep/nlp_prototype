import PySimpleGUI as sg
import pandas as pd
import threading
from core.preprocessing import preprocess, PREPROCESSING_OPTIONS
from core.augmentation import AUGMENTATION_TECHNIQUES
from core.analyzer import analyze_dataset
from core.traditional_models import TRADITIONAL_MODELS
from core.deep_models import DEEP_MODELS
from core.metrics import evaluate_detailed, get_metrics_summary


sg.theme('DarkBlue2')


class NLPApp:
    def __init__(self):
        self.df = None
        self.processed_df = None
        self.text_column = None
        self.label_column = None
        self.window = None
    
    def create_layout(self):
        """Create the main layout"""
        dataset_tab = [
            [sg.Text("Dataset Management", font=('Arial', 12, 'bold'))],
            [sg.Button("Load CSV File"), sg.Text("No dataset loaded", key='-DATASET_STATUS-')],
            [sg.Multiline(size=(80, 20), key='-DATASET_INFO-', disabled=True)]
        ]
        
        preprocess_tab = [
            [sg.Text("Preprocessing Options", font=('Arial', 12, 'bold'))],
            [sg.Column([
                [sg.Checkbox(option, default=True, key=f'-PREPROCESS_{option}-') 
                 for option in PREPROCESSING_OPTIONS.keys()]
            ], vertical_alignment='top', size=(400, 300))],
            [sg.Button("Apply Preprocessing"), sg.Button("Preview Pre-processing")]
        ]
        
        augment_tab = [
            [sg.Text("Augmentation Techniques", font=('Arial', 12, 'bold'))],
            [sg.Column([
                [sg.Checkbox(tech, default=False, key=f'-AUGMENT_{tech}-') 
                 for tech in AUGMENTATION_TECHNIQUES.keys()]
            ], vertical_alignment='top', size=(400, 300))],
            [sg.Button("Apply Augmentation"), sg.Button("Preview Augmentation")]
        ]
        
        analysis_tab = [
            [sg.Text("Dataset Analysis", font=('Arial', 12, 'bold'))],
            [sg.Button("Analyze Dataset")],
            [sg.Multiline(size=(80, 20), key='-ANALYSIS_OUTPUT-', disabled=True)]
        ]
        
        model_tab = [
            [sg.Text("Select Model", font=('Arial', 12, 'bold'))],
            [sg.Text("Traditional Models:"), 
             sg.Combo(list(TRADITIONAL_MODELS.keys()), default_value=list(TRADITIONAL_MODELS.keys())[0], 
                     key='-TRAD_MODEL-', size=(30, 1))],
            [sg.Text("Deep Learning Models:"), 
             sg.Combo(list(DEEP_MODELS.keys()), default_value=list(DEEP_MODELS.keys())[0], 
                     key='-DEEP_MODEL-', size=(30, 1))],
            [sg.Button("Train Model")],
            [sg.Text("Training Output:"), sg.Text("", key='-TRAIN_STATUS-')],
            [sg.ProgressBar(100, size=(40, 20), key='-PROGRESS-')],
            [sg.Multiline(size=(80, 15), key='-TRAIN_OUTPUT-', disabled=True)]
        ]
        
        results_tab = [
            [sg.Text("Model Evaluation Results", font=('Arial', 12, 'bold'))],
            [sg.Multiline(size=(80, 25), key='-RESULTS_OUTPUT-', disabled=True)],
            [sg.Button("Export Results")]
        ]
        
        layout = [
            [sg.TabGroup([
                [sg.Tab("Dataset", dataset_tab)],
                [sg.Tab("Preprocessing", preprocess_tab)],
                [sg.Tab("Augmentation", augment_tab)],
                [sg.Tab("Analysis", analysis_tab)],
                [sg.Tab("Model Training", model_tab)],
                [sg.Tab("Results", results_tab)]
            ], key='-TABGROUP-')]
        ]
        
        return layout
    
    def run(self):
        """Run the application"""
        layout = self.create_layout()
        self.window = sg.Window("NLP Preprocessing & Augmentation Tool - PySimpleGUI", layout, size=(900, 600))
        
        while True:
            event, values = self.window.read()
            
            if event == sg.WINDOW_CLOSED:
                break
            
            elif event == "Load CSV File":
                self.load_dataset()
            
            elif event == "Apply Preprocessing":
                self.apply_preprocessing(values)
            
            elif event == "Preview Pre-processing":
                self.preview_preprocessing(values)
            
            elif event == "Apply Augmentation":
                self.apply_augmentation(values)
            
            elif event == "Preview Augmentation":
                self.preview_augmentation(values)
            
            elif event == "Analyze Dataset":
                self.analyze_dataset()
            
            elif event == "Train Model":
                self.train_model(values)
            
            elif event == "Export Results":
                self.export_results()
        
        self.window.close()
    
    def load_dataset(self):
        """Load dataset"""
        file_path = sg.popup_get_file('Load Dataset', file_types=(("CSV files", "*.csv"), ("Excel files", "*.xlsx")))
        
        if not file_path:
            return
        
        try:
            self.df = pd.read_csv(file_path) if file_path.endswith('.csv') else pd.read_excel(file_path)
            self.processed_df = self.df.copy()
            self.display_dataset_info()
            self.window['-DATASET_STATUS-'].update(f"Loaded: {len(self.df)} samples")
            sg.popup("Success", f"Loaded {len(self.df)} samples")
        except Exception as e:
            sg.popup_error("Error", f"Failed to load: {str(e)}")
    
    def display_dataset_info(self):
        """Display dataset information"""
        info = f"""DATASET INFORMATION
{'='*60}

Shape: {self.df.shape[0]} samples × {self.df.shape[1]} columns
Columns: {', '.join(self.df.columns)}

First 5 rows:
{self.df.head().to_string()}

Missing Values:
{self.df.isnull().sum().to_string()}
"""
        self.window['-DATASET_INFO-'].update(info)
        
        # Auto-detect columns
        for col in self.df.columns:
            if self.df[col].dtype == 'object' and self.text_column is None:
                self.text_column = col
            elif self.label_column is None:
                self.label_column = col
    
    def preview_preprocessing(self, values):
        """Preview preprocessing"""
        if self.df is None:
            sg.popup_warning("Warning", "Load dataset first")
            return
        
        preview_text = "PREPROCESSING PREVIEW\n" + "="*60 + "\n\n"
        sample = self.df[self.text_column].head(3)
        
        preview_text += "ORIGINAL SAMPLES:\n"
        for i, s in enumerate(sample, 1):
            preview_text += f"{i}. {s}\n\n"
        
        # Get selected options
        options = {}
        for option in PREPROCESSING_OPTIONS.keys():
            key = f'-PREPROCESS_{option}-'
            if key in values:
                options[option] = values[key]
        
        param_map = {
            'Lowercasing': 'lowercase',
            'Remove Punctuation': 'remove_punct',
            'Remove Numbers': 'remove_numbers',
            'Remove Stopwords': 'remove_stopwords',
            'Remove Extra Whitespace': 'remove_extra_whitespace'
        }
        params = {param_map[k]: v for k, v in options.items()}
        
        processed = preprocess(sample, **params)
        
        preview_text += "\nPREPROCESSED SAMPLES:\n"
        for i, s in enumerate(processed, 1):
            preview_text += f"{i}. {s}\n\n"
        
        sg.popup_scrolled(preview_text, title='Preprocessing Preview', size=(80, 30))
    
    def apply_preprocessing(self, values):
        """Apply preprocessing"""
        if self.df is None:
            sg.popup_warning("Warning", "Load dataset first")
            return
        
        try:
            options = {}
            for option in PREPROCESSING_OPTIONS.keys():
                key = f'-PREPROCESS_{option}-'
                if key in values:
                    options[option] = values[key]
            
            param_map = {
                'Lowercasing': 'lowercase',
                'Remove Punctuation': 'remove_punct',
                'Remove Numbers': 'remove_numbers',
                'Remove Stopwords': 'remove_stopwords',
                'Remove Extra Whitespace': 'remove_extra_whitespace'
            }
            params = {param_map[k]: v for k, v in options.items()}
            
            self.processed_df[self.text_column] = preprocess(self.df[self.text_column], **params)
            sg.popup("Success", "Preprocessing applied successfully")
        except Exception as e:
            sg.popup_error("Error", str(e))
    
    def preview_augmentation(self, values):
        """Preview augmentation"""
        if self.processed_df is None:
            sg.popup_warning("Warning", "Apply preprocessing first")
            return
        
        preview_text = "AUGMENTATION PREVIEW\n" + "="*60 + "\n\n"
        sample = self.processed_df[self.text_column].head(1)
        
        preview_text += "ORIGINAL:\n" + str(sample.iloc[0]) + "\n\n"
        
        for technique in AUGMENTATION_TECHNIQUES.keys():
            key = f'-AUGMENT_{technique}-'
            if key in values and values[key]:
                try:
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    augmented = aug_func(sample)
                    preview_text += f"\n{technique}:\n{str(augmented.iloc[0])}\n"
                except:
                    pass
        
        sg.popup_scrolled(preview_text, title='Augmentation Preview', size=(80, 30))
    
    def apply_augmentation(self, values):
        """Apply augmentation"""
        if self.processed_df is None:
            sg.popup_warning("Warning", "Apply preprocessing first")
            return
        
        try:
            augmented_dfs = [self.processed_df.copy()]
            
            for technique in AUGMENTATION_TECHNIQUES.keys():
                key = f'-AUGMENT_{technique}-'
                if key in values and values[key]:
                    aug_df = self.processed_df.copy()
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    aug_df[self.text_column] = aug_func(self.processed_df[self.text_column])
                    augmented_dfs.append(aug_df)
            
            self.processed_df = pd.concat(augmented_dfs, ignore_index=True)
            sg.popup("Success", f"Augmentation completed. New size: {len(self.processed_df)}")
        except Exception as e:
            sg.popup_error("Error", str(e))
    
    def analyze_dataset(self):
        """Analyze dataset"""
        if self.df is None:
            sg.popup_warning("Warning", "Load dataset first")
            return
        
        try:
            analysis = analyze_dataset(self.df)
            
            analysis_text = f"""DATASET ANALYSIS
{'='*60}

Total Samples: {analysis['total_samples']}
Columns: {', '.join(analysis['columns'])}

Preprocessing Suggestions:
{', '.join(analysis.get('suggestions', ['Standard preprocessing']))}

Text Statistics (if available):
  Average Length: {analysis.get('avg_text_length', 'N/A')}
  Max Length: {analysis.get('max_text_length', 'N/A')}
  Min Length: {analysis.get('min_text_length', 'N/A')}
"""
            self.window['-ANALYSIS_OUTPUT-'].update(analysis_text)
        except Exception as e:
            sg.popup_error("Error", str(e))
    
    def train_model(self, values):
        """Train model"""
        if self.processed_df is None:
            sg.popup_warning("Warning", "Process data first")
            return
        
        model_name = values.get('-TRAD_MODEL-') or values.get('-DEEP_MODEL-')
        
        if not model_name:
            sg.popup_warning("Warning", "Select a model")
            return
        
        self.window['-TRAIN_STATUS-'].update("Training in progress...")
        
        # Run training in background thread
        thread = threading.Thread(
            target=self._train_thread,
            args=(model_name,)
        )
        thread.daemon = True
        thread.start()
    
    def _train_thread(self, model_name):
        """Background training thread"""
        try:
            if model_name in TRADITIONAL_MODELS:
                train_func = TRADITIONAL_MODELS[model_name]
            else:
                train_func = DEEP_MODELS[model_name]
            
            result = train_func(self.processed_df[self.text_column], self.processed_df[self.label_column])
            model = result[0]
            X_test = result[1]
            y_test = result[2]
            
            metrics = evaluate_detailed(model, X_test, y_test)
            summary = get_metrics_summary(metrics)
            
            self.window['-TRAIN_STATUS-'].update("Training completed!")
            self.window['-TRAIN_OUTPUT-'].update(f"Model: {model_name}\n{summary}")
            self.window['-RESULTS_OUTPUT-'].update(summary)
        except Exception as e:
            self.window['-TRAIN_STATUS-'].update(f"Error: {str(e)}")
            sg.popup_error("Training Error", str(e))
    
    def export_results(self):
        """Export results"""
        file_path = sg.popup_get_file('Export Results', file_types=(("Text files", "*.txt"),), save_as=True)
        
        if file_path:
            try:
                with open(file_path, 'w') as f:
                    f.write(self.window['-RESULTS_OUTPUT-'].get())
                sg.popup("Success", f"Results exported to {file_path}")
            except Exception as e:
                sg.popup_error("Error", str(e))


if __name__ == "__main__":
    app = NLPApp()
    app.run()