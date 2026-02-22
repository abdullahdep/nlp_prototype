import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import pandas as pd
import threading
from core.preprocessing import preprocess, PREPROCESSING_OPTIONS
from core.augmentation import AUGMENTATION_TECHNIQUES
from core.analyzer import analyze_dataset, suggest
from core.traditional_models import TRADITIONAL_MODELS
from core.deep_models import DEEP_MODELS
from core.metrics import evaluate_detailed, get_metrics_summary


class NLPApp:
    def __init__(self, root):
        self.root = root
        self.root.title("NLP Preprocessing & Augmentation Tool")
        self.root.geometry("1200x800")
        
        self.df = None
        self.processed_df = None
        self.text_column = None
        self.label_column = None
        self.model = None
        self.vectorizer = None
        
        self.create_gui()
    
    def create_gui(self):
        """Create the main GUI structure"""
        # Create a notebook (tabbed interface)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Create tabs
        self.create_dataset_tab()
        self.create_preprocessing_tab()
        self.create_augmentation_tab()
        self.create_analysis_tab()
        self.create_model_tab()
        self.create_results_tab()
    
    def create_dataset_tab(self):
        """Dataset loading and exploration tab"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Dataset")
        
        frame = ttk.LabelFrame(tab, text="Load Dataset", padding=10)
        frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        ttk.Button(frame, text="Load CSV File", command=self.load_dataset).pack(pady=5)
        
        # Dataset info
        self.dataset_info = scrolledtext.ScrolledText(frame, height=20, width=100)
        self.dataset_info.pack(fill='both', expand=True, pady=5)
    
    def create_preprocessing_tab(self):
        """Preprocessing tab with multiple options"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Preprocessing")
        
        # Left panel: Options
        left_frame = ttk.LabelFrame(tab, text="Preprocessing Options", padding=10)
        left_frame.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        
        self.preprocess_vars = {}
        self.preprocess_checks = {}
        
        for option in PREPROCESSING_OPTIONS.keys():
            var = tk.BooleanVar(value=True)
            self.preprocess_vars[option] = var
            check = ttk.Checkbutton(left_frame, text=option, variable=var)
            check.pack(anchor='w', pady=5)
            self.preprocess_checks[option] = check
        
        ttk.Button(left_frame, text="Apply Preprocessing", command=self.apply_preprocessing).pack(pady=10)
        ttk.Button(left_frame, text="Preview", command=self.preview_preprocessing).pack(pady=5)
        
        # Right panel: Preview
        right_frame = ttk.LabelFrame(tab, text="Preview", padding=10)
        right_frame.pack(side='right', fill='both', expand=True, padx=5, pady=5)
        
        self.preprocess_preview = scrolledtext.ScrolledText(right_frame, height=30, width=70)
        self.preprocess_preview.pack(fill='both', expand=True)
    
    def create_augmentation_tab(self):
        """Data augmentation tab"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Augmentation")
        
        # Left panel: Augmentation techniques
        left_frame = ttk.LabelFrame(tab, text="Augmentation Techniques", padding=10)
        left_frame.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        
        self.augment_vars = {}
        
        for technique in AUGMENTATION_TECHNIQUES.keys():
            var = tk.BooleanVar(value=False)
            self.augment_vars[technique] = var
            ttk.Checkbutton(left_frame, text=technique, variable=var).pack(anchor='w', pady=5)
        
        ttk.Button(left_frame, text="Apply Augmentation", command=self.apply_augmentation).pack(pady=10)
        ttk.Button(left_frame, text="Preview", command=self.preview_augmentation).pack(pady=5)
        
        # Right panel: Preview
        right_frame = ttk.LabelFrame(tab, text="Augmented Samples", padding=10)
        right_frame.pack(side='right', fill='both', expand=True, padx=5, pady=5)
        
        self.augment_preview = scrolledtext.ScrolledText(right_frame, height=30, width=70)
        self.augment_preview.pack(fill='both', expand=True)
    
    def create_analysis_tab(self):
        """Dataset analysis and suggestions tab"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Analysis & Suggestions")
        
        frame = ttk.LabelFrame(tab, text="Dataset Analysis", padding=10)
        frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        ttk.Button(frame, text="Analyze Dataset", command=self.analyze_dataset).pack(pady=5)
        
        self.analysis_text = scrolledtext.ScrolledText(frame, height=30, width=140)
        self.analysis_text.pack(fill='both', expand=True, pady=5)
    
    def create_model_tab(self):
        """Model training tab"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Model Training")
        
        # Left panel: Model selection
        left_frame = ttk.LabelFrame(tab, text="Select Model", padding=10)
        left_frame.pack(side='left', fill='both', padx=5, pady=5)
        
        ttk.Label(left_frame, text="Traditional Models:", font=('Arial', 10, 'bold')).pack(pady=5)
        self.trad_model_var = tk.StringVar()
        for model in TRADITIONAL_MODELS.keys():
            ttk.Radiobutton(left_frame, text=model, variable=self.trad_model_var, value=model).pack(anchor='w')
        
        ttk.Label(left_frame, text="Deep Learning Models:", font=('Arial', 10, 'bold')).pack(pady=10)
        self.deep_model_var = tk.StringVar()
        for model in DEEP_MODELS.keys():
            ttk.Radiobutton(left_frame, text=model, variable=self.deep_model_var, value=model).pack(anchor='w')
        
        ttk.Button(left_frame, text="Train Model", command=self.train_model).pack(pady=10)
        
        # Right panel: Training output
        right_frame = ttk.LabelFrame(tab, text="Training Output", padding=10)
        right_frame.pack(side='right', fill='both', expand=True, padx=5, pady=5)
        
        self.train_output = scrolledtext.ScrolledText(right_frame, height=30, width=70)
        self.train_output.pack(fill='both', expand=True)
        
        self.progress_var = tk.IntVar()
        self.progress_bar = ttk.Progressbar(right_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill='x', pady=5)
    
    def create_results_tab(self):
        """Results and evaluation tab"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Results")
        
        frame = ttk.LabelFrame(tab, text="Model Evaluation Results", padding=10)
        frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        self.results_text = scrolledtext.ScrolledText(frame, height=35, width=140)
        self.results_text.pack(fill='both', expand=True)
        
        ttk.Button(frame, text="Export Results", command=self.export_results).pack(pady=5)
    
    def load_dataset(self):
        """Load CSV dataset"""
        file_path = filedialog.askopenfilename(
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            self.df = pd.read_csv(file_path)
            self.processed_df = self.df.copy()
            self.display_dataset_info()
            messagebox.showinfo("Success", f"Loaded {len(self.df)} samples")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load file: {str(e)}")
    
    def display_dataset_info(self):
        """Display dataset information"""
        self.dataset_info.delete(1.0, tk.END)
        
        info = f"""
DATASET INFORMATION
{'='*60}

File: {self.df}
Shape: {self.df.shape[0]} samples × {self.df.shape[1]} columns
Columns: {', '.join(self.df.columns)}

{'='*60}
FIRST 5 ROWS:
{'='*60}
{self.df.head().to_string()}

{'='*60}
MISSING VALUES:
{'='*60}
{self.df.isnull().sum().to_string()}

{'='*60}
DATA TYPES:
{'='*60}
{self.df.dtypes.to_string()}
"""
        
        self.dataset_info.insert(1.0, info)
        
        # Auto-detect text and label columns
        for col in self.df.columns:
            if self.df[col].dtype == 'object' and self.text_column is None:
                self.text_column = col
            elif self.label_column is None and col not in ['text', 'content', 'data']:
                self.label_column = col
    
    def preview_preprocessing(self):
        """Preview preprocessing on sample data"""
        if self.df is None:
            messagebox.showwarning("Warning", "Please load a dataset first")
            return
        
        if self.text_column is None:
            messagebox.showwarning("Warning", "Could not identify text column")
            return
        
        self.preprocess_preview.delete(1.0, tk.END)
        
        # Get sample
        sample_df = self.df.head(5).copy()
        text_data = sample_df[self.text_column]
        
        preview_text = "PREPROCESSING PREVIEW\n" + "="*80 + "\n\n"
        preview_text += "ORIGINAL SAMPLES:\n"
        for i, text in enumerate(text_data, 1):
            preview_text += f"{i}. {text}\n\n"
        
        # Apply selected preprocessing
        options = {
            'lowercase': self.preprocess_vars.get('Lowercasing', tk.BooleanVar(value=True)).get(),
            'remove_punct': self.preprocess_vars.get('Remove Punctuation', tk.BooleanVar(value=True)).get(),
            'remove_numbers': self.preprocess_vars.get('Remove Numbers', tk.BooleanVar(value=True)).get(),
            'remove_stopwords': self.preprocess_vars.get('Remove Stopwords', tk.BooleanVar(value=True)).get(),
            'remove_extra_whitespace': self.preprocess_vars.get('Remove Extra Whitespace', tk.BooleanVar(value=True)).get()
        }
        
        processed = preprocess(text_data, **options)
        
        preview_text += "\n" + "="*80 + "\nPREPROCESSED SAMPLES:\n"
        for i, text in enumerate(processed, 1):
            preview_text += f"{i}. {text}\n\n"
        
        self.preprocess_preview.insert(1.0, preview_text)
    
    def apply_preprocessing(self):
        """Apply preprocessing to entire dataset"""
        if self.df is None:
            messagebox.showwarning("Warning", "Please load a dataset first")
            return
        
        if self.text_column is None:
            messagebox.showwarning("Warning", "Could not identify text column")
            return
        
        try:
            options = {
                'lowercase': self.preprocess_vars.get('Lowercasing', tk.BooleanVar(value=True)).get(),
                'remove_punct': self.preprocess_vars.get('Remove Punctuation', tk.BooleanVar(value=True)).get(),
                'remove_numbers': self.preprocess_vars.get('Remove Numbers', tk.BooleanVar(value=True)).get(),
                'remove_stopwords': self.preprocess_vars.get('Remove Stopwords', tk.BooleanVar(value=True)).get(),
                'remove_extra_whitespace': self.preprocess_vars.get('Remove Extra Whitespace', tk.BooleanVar(value=True)).get()
            }
            
            self.processed_df[self.text_column] = preprocess(self.df[self.text_column], **options)
            messagebox.showinfo("Success", "Preprocessing applied successfully")
        except Exception as e:
            messagebox.showerror("Error", f"Preprocessing failed: {str(e)}")
    
    def preview_augmentation(self):
        """Preview augmentation on sample data"""
        if self.processed_df is None:
            messagebox.showwarning("Warning", "Please apply preprocessing first")
            return
        
        if self.text_column is None:
            messagebox.showwarning("Warning", "Could not identify text column")
            return
        
        self.augment_preview.delete(1.0, tk.END)
        
        sample_df = self.processed_df.head(2).copy()
        text_data = sample_df[self.text_column]
        
        preview_text = "AUGMENTATION PREVIEW\n" + "="*80 + "\n\n"
        preview_text += "ORIGINAL SAMPLES:\n"
        for i, text in enumerate(text_data, 1):
            preview_text += f"{i}. {text}\n\n"
        
        preview_text += "\n" + "="*80 + "\nAUGMENTED SAMPLES:\n"
        
        for technique, var in self.augment_vars.items():
            if var.get():
                try:
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    augmented = aug_func(text_data)
                    preview_text += f"\n{technique}:\n"
                    for i, text in enumerate(augmented, 1):
                        preview_text += f"  {i}. {text}\n"
                except Exception as e:
                    preview_text += f"\n{technique}: Error - {str(e)}\n"
        
        self.augment_preview.insert(1.0, preview_text)
    
    def apply_augmentation(self):
        """Apply augmentation to dataset"""
        if self.processed_df is None:
            messagebox.showwarning("Warning", "Please apply preprocessing first")
            return
        
        if self.text_column is None:
            messagebox.showwarning("Warning", "Could not identify text column")
            return
        
        try:
            augmented_dfs = [self.processed_df.copy()]
            
            for technique, var in self.augment_vars.items():
                if var.get():
                    aug_df = self.processed_df.copy()
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    aug_df[self.text_column] = aug_func(self.processed_df[self.text_column])
                    augmented_dfs.append(aug_df)
            
            self.processed_df = pd.concat(augmented_dfs, ignore_index=True)
            messagebox.showinfo("Success", f"Augmentation complete. New dataset size: {len(self.processed_df)}")
        except Exception as e:
            messagebox.showerror("Error", f"Augmentation failed: {str(e)}")
    
    def analyze_dataset(self):
        """Analyze dataset and provide suggestions"""
        if self.df is None:
            messagebox.showwarning("Warning", "Please load a dataset first")
            return
        
        self.analysis_text.delete(1.0, tk.END)
        
        try:
            analysis = analyze_dataset(self.df)
            
            analysis_text = f"""
DATASET ANALYSIS REPORT
{'='*100}

Total Samples: {analysis['total_samples']}
Columns: {', '.join(analysis['columns'])}

Missing Values:
{analysis['missing_values']}

"""
            
            if 'suggestions' in analysis:
                analysis_text += f"""
PREPROCESSING SUGGESTIONS:
{'='*100}
{', '.join(analysis['suggestions']) if analysis['suggestions'] else 'No specific suggestions'}

Recommended preprocessing steps:
1. {analysis['suggestions'][0] if analysis['suggestions'] else 'Standard preprocessing'}
2. Remove Extra Whitespace
3. Consider data augmentation if dataset is small
"""
            
            if 'avg_text_length' in analysis:
                analysis_text += f"""

TEXT STATISTICS:
{'='*100}
Average Text Length: {analysis['avg_text_length']:.2f} characters
Max Length: {analysis['max_text_length']} characters
Min Length: {analysis['min_text_length']} characters
"""
            
            self.analysis_text.insert(1.0, analysis_text)
        except Exception as e:
            messagebox.showerror("Error", f"Analysis failed: {str(e)}")
    
    def train_model(self):
        """Train selected model in background"""
        if self.processed_df is None:
            messagebox.showwarning("Warning", "Please process data first")
            return
        
        if self.text_column is None or self.label_column is None:
            messagebox.showwarning("Warning", "Could not identify text or label column")
            return
        
        model_choice = self.trad_model_var.get() or self.deep_model_var.get()
        
        if not model_choice:
            messagebox.showwarning("Warning", "Please select a model")
            return
        
        # Run training in background thread
        thread = threading.Thread(target=self._train_model_thread, args=(model_choice,))
        thread.daemon = True
        thread.start()
    
    def _train_model_thread(self, model_name):
        """Training thread"""
        try:
            self.train_output.delete(1.0, tk.END)
            self.progress_var.set(0)
            
            self.train_output.insert(tk.END, f"Training {model_name}...\n")
            self.root.update()
            
            text = self.processed_df[self.text_column]
            labels = self.processed_df[self.label_column]
            
            # Select model
            if model_name in TRADITIONAL_MODELS:
                train_func = TRADITIONAL_MODELS[model_name]
                result = train_func(text, labels)
                self.model = result[0]
                X_test = result[1]
                y_test = result[2]
                self.vectorizer = result[3] if len(result) > 3 else None
            else:
                train_func = DEEP_MODELS[model_name]
                result = train_func(text, labels)
                self.model = result[0]
                X_test = result[1]
                y_test = result[2]
            
            self.progress_var.set(50)
            self.root.update()
            
            # Evaluate
            metrics = evaluate_detailed(self.model, X_test, y_test)
            results_summary = get_metrics_summary(metrics)
            
            self.train_output.insert(tk.END, f"\nTraining completed!\n{results_summary}")
            self.progress_var.set(100)
            
            # Show results in Results tab
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(1.0, f"Model: {model_name}\n{results_summary}")
            
            # Switch to Results tab
            self.notebook.select(5)
            
        except Exception as e:
            self.train_output.insert(tk.END, f"\nError: {str(e)}")
            messagebox.showerror("Training Error", str(e))
    
    def export_results(self):
        """Export results to file"""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'w') as f:
                    f.write(self.results_text.get(1.0, tk.END))
                messagebox.showinfo("Success", f"Results exported to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Export failed: {str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    app = NLPApp(root)
    root.mainloop()
