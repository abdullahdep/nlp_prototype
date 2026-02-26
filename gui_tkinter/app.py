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
        self.create_dataset_analysis_tab()
        self.create_preprocessing_tab()
        self.create_augmentation_tab()
        self.create_model_results_tab()
        self.create_testing_tab()
    
    def create_dataset_analysis_tab(self):
        """Dataset loading, exploration, and analysis tab (merged)"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Dataset & Analysis")
        
        # Status bar
        status_frame = ttk.Frame(tab)
        status_frame.pack(fill='x', padx=5, pady=5)
        self.dataset_status_label = ttk.Label(status_frame, text="Ready", foreground="green")
        self.dataset_status_label.pack(side='left', padx=5)
        self.dataset_progress_var = tk.IntVar()
        self.dataset_progress_bar = ttk.Progressbar(status_frame, variable=self.dataset_progress_var, maximum=100)
        self.dataset_progress_bar.pack(side='left', fill='x', expand=True, padx=5)
        
        # Create notebook for sub-sections
        sub_notebook = ttk.Notebook(tab)
        sub_notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Sub-tab 1: Dataset Loading and Preview
        load_frame = ttk.Frame(sub_notebook)
        sub_notebook.add(load_frame, text="Load & Preview")
        
        button_frame = ttk.Frame(load_frame)
        button_frame.pack(fill='x', padx=5, pady=5)
        ttk.Button(button_frame, text="Load CSV/Excel File", command=self.load_dataset).pack(side='left', padx=5)
        
        # Create Treeview for tabular data display
        tree_frame = ttk.LabelFrame(load_frame, text="Dataset Preview (Excel Style)", padding=5)
        tree_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Scrollbars for Treeview
        tree_scroll_y = ttk.Scrollbar(tree_frame)
        tree_scroll_y.pack(side='right', fill='y')
        tree_scroll_x = ttk.Scrollbar(tree_frame, orient='horizontal')
        tree_scroll_x.pack(side='bottom', fill='x')
        
        self.dataset_tree = ttk.Treeview(tree_frame, yscrollcommand=tree_scroll_y.set, xscrollcommand=tree_scroll_x.set)
        self.dataset_tree.pack(fill='both', expand=True)
        tree_scroll_y.config(command=self.dataset_tree.yview)
        tree_scroll_x.config(command=self.dataset_tree.xview)
        
        # Info frame
        info_frame = ttk.LabelFrame(load_frame, text="Dataset Information", padding=5)
        info_frame.pack(fill='x', padx=5, pady=5)
        self.dataset_info = scrolledtext.ScrolledText(info_frame, height=8, width=100)
        self.dataset_info.pack(fill='both', expand=True)
        
        # Sub-tab 2: Analysis & Suggestions
        analysis_frame = ttk.Frame(sub_notebook)
        sub_notebook.add(analysis_frame, text="Analysis & Suggestions")
        
        # Status bar for analysis
        analysis_status_frame = ttk.Frame(analysis_frame)
        analysis_status_frame.pack(fill='x', padx=5, pady=5)
        self.analysis_status_label = ttk.Label(analysis_status_frame, text="Ready", foreground="green")
        self.analysis_status_label.pack(side='left', padx=5)
        self.analysis_progress_var = tk.IntVar()
        self.analysis_progress_bar = ttk.Progressbar(analysis_status_frame, variable=self.analysis_progress_var, maximum=100)
        self.analysis_progress_bar.pack(side='left', fill='x', expand=True, padx=5)
        
        button_frame2 = ttk.Frame(analysis_frame)
        button_frame2.pack(fill='x', padx=5, pady=5)
        ttk.Button(button_frame2, text="Analyze Dataset", command=self.analyze_dataset).pack(side='left', padx=5)
        
        self.analysis_text = scrolledtext.ScrolledText(analysis_frame, height=30, width=140)
        self.analysis_text.pack(fill='both', expand=True, padx=5, pady=5)
    
    def create_preprocessing_tab(self):
        """Preprocessing tab with multiple options"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Preprocessing")
        
        # Status bar
        status_frame = ttk.Frame(tab)
        status_frame.pack(fill='x', padx=5, pady=5)
        self.preprocess_status_label = ttk.Label(status_frame, text="Ready", foreground="green")
        self.preprocess_status_label.pack(side='left', padx=5)
        self.preprocess_progress_var = tk.IntVar()
        self.preprocess_progress_bar = ttk.Progressbar(status_frame, variable=self.preprocess_progress_var, maximum=100)
        self.preprocess_progress_bar.pack(side='left', fill='x', expand=True, padx=5)
        
        # Top panel: Column selection from all available columns
        top_frame = ttk.LabelFrame(tab, text="Select Columns to Preprocess", padding=10)
        top_frame.pack(fill='x', padx=5, pady=5)
        
        ttk.Label(top_frame, text="Available Columns:").pack(side='left', padx=5)
        self.column_var = tk.StringVar()
        self.column_combo = ttk.Combobox(top_frame, textvariable=self.column_var, state='readonly', width=30)
        self.column_combo.pack(side='left', padx=5, fill='x', expand=True)
        self.column_combo.bind("<<ComboboxSelected>>", self.on_column_selected)
        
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
        
        # Status bar
        status_frame = ttk.Frame(tab)
        status_frame.pack(fill='x', padx=5, pady=5)
        self.augment_status_label = ttk.Label(status_frame, text="Ready", foreground="green")
        self.augment_status_label.pack(side='left', padx=5)
        self.augment_progress_var = tk.IntVar()
        self.augment_progress_bar = ttk.Progressbar(status_frame, variable=self.augment_progress_var, maximum=100)
        self.augment_progress_bar.pack(side='left', fill='x', expand=True, padx=5)
        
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
    
    def create_model_results_tab(self):
        """Model training and results tab (merged)"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Model Training & Results")
        
        # Create notebook for sub-sections
        sub_notebook = ttk.Notebook(tab)
        sub_notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Sub-tab 1: Model Training
        training_frame = ttk.Frame(sub_notebook)
        sub_notebook.add(training_frame, text="Train Model")
        
        # Top panel: Column selection
        top_frame = ttk.LabelFrame(training_frame, text="Select Features and Label", padding=10)
        top_frame.pack(fill='x', padx=5, pady=5)
        
        # Features column selection - using checkboxes for multiple selection
        features_frame = ttk.LabelFrame(top_frame, text="Text Features (Select Multiple Columns):", padding=5)
        features_frame.pack(fill='x', padx=5, pady=5)
        
        # Create scrollable frame for feature checkboxes
        features_scroll_frame = ttk.Frame(features_frame)
        features_scroll_frame.pack(fill='both', expand=True)
        
        # Scrollbar for feature checkboxes
        features_scroll = ttk.Scrollbar(features_scroll_frame)
        features_scroll.pack(side='right', fill='y')
        
        # Canvas for scrollable checkboxes
        self.features_canvas = tk.Canvas(features_scroll_frame, yscrollcommand=features_scroll.set, height=100)
        self.features_canvas.pack(side='left', fill='both', expand=True)
        features_scroll.config(command=self.features_canvas.yview)
        
        # Frame inside canvas for checkboxes
        self.features_checkboxes_frame = ttk.Frame(self.features_canvas)
        self.features_canvas_window = self.features_canvas.create_window((0, 0), window=self.features_checkboxes_frame, anchor='nw')
        
        # Dictionary to store feature checkboxes
        self.feature_vars = {}
        
        # Bind canvas scrolling
        self.features_checkboxes_frame.bind("<Configure>", lambda e: self.features_canvas.configure(scrollregion=self.features_canvas.bbox("all")))
        
        # Label column selection
        label_frame = ttk.Frame(top_frame)
        label_frame.pack(fill='x', padx=5, pady=5)
        ttk.Label(label_frame, text="Label (Target Column):").pack(side='left', padx=5)
        self.label_var = tk.StringVar()
        self.label_combo = ttk.Combobox(label_frame, textvariable=self.label_var, state='readonly', width=25)
        self.label_combo.pack(side='left', padx=5, fill='x', expand=True)
        self.label_combo.bind("<<ComboboxSelected>>", self.on_label_selected)
        
        # Left panel: Model selection
        left_frame = ttk.LabelFrame(training_frame, text="Select Model", padding=10)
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
        ttk.Button(left_frame, text="Save Model", command=self.save_model).pack(pady=5)
        
        # Right panel: Training output
        right_frame = ttk.LabelFrame(training_frame, text="Training Output", padding=10)
        right_frame.pack(side='right', fill='both', expand=True, padx=5, pady=5)
        
        self.train_output = scrolledtext.ScrolledText(right_frame, height=30, width=70)
        self.train_output.pack(fill='both', expand=True)
        
        self.progress_var = tk.IntVar()
        self.progress_bar = ttk.Progressbar(right_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill='x', pady=5)
        
        # Sub-tab 2: Results and Evaluation
        results_frame = ttk.Frame(sub_notebook)
        sub_notebook.add(results_frame, text="Results & Evaluation")
        
        button_frame = ttk.Frame(results_frame)
        button_frame.pack(fill='x', padx=5, pady=5)
        ttk.Button(button_frame, text="Export Results", command=self.export_results).pack(side='left', padx=5)
        
        self.results_text = scrolledtext.ScrolledText(results_frame, height=35, width=140)
        self.results_text.pack(fill='both', expand=True, padx=5, pady=5)
    
    def on_column_selected(self, event=None):
        """Handle column selection from dropdown"""
        selected_col = self.column_var.get()
        if selected_col:
            self.text_column = selected_col
    
    def on_label_selected(self, event=None):
        """Handle label column selection"""
        selected_col = self.label_var.get()
        if selected_col:
            self.label_column = selected_col
    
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
        """Display dataset information in table and text format"""
        self.dataset_info.delete(1.0, tk.END)
        
        # Clear treeview
        for item in self.dataset_tree.get_children():
            self.dataset_tree.delete(item)
        
        # Clear existing columns
        if self.dataset_tree['columns']:
            for col in self.dataset_tree['columns']:
                self.dataset_tree.column(col, width=0)
        
        # Analyze the dataset
        analysis = analyze_dataset(self.df)
        
        # Display summary info
        info = f"""
DATASET SUMMARY
{'='*100}
Shape: {self.df.shape[0]} samples × {self.df.shape[1]} columns
Columns: {', '.join(self.df.columns)}

Data Types: {self.df.dtypes.to_string()}

Missing Values: {self.df.isnull().sum().sum()} total missing values
"""
        
        self.dataset_info.insert(1.0, info)
        
        # Populate Treeview with table data - show first 20 rows
        columns = list(self.df.columns)
        self.dataset_tree['columns'] = columns
        self.dataset_tree.column('#0', width=0, stretch=False)
        
        # Create column headings
        for col in columns:
            self.dataset_tree.column(col, anchor='w', width=100)
            self.dataset_tree.heading(col, text=col, anchor='w')
        
        # Insert data rows
        for idx, row in self.df.head(20).iterrows():
            values = [str(row[col])[:50] for col in columns]  # Truncate long values
            self.dataset_tree.insert('', 'end', values=values)
        
        # Add indicator if there are more rows
        if len(self.df) > 20:
            self.dataset_tree.insert('', 'end', values=[f'... and {len(self.df) - 20} more rows ...'])
        
        # Populate column dropdown with all available columns
        all_columns = list(self.df.columns)
        
        # Safely update preprocessing column combo
        try:
            self.column_combo['values'] = all_columns
            if len(all_columns) >= 1:
                self.column_combo.current(0)
                self.text_column = all_columns[0]
        except Exception as e:
            print(f"Error updating column_combo: {e}")
        
        # Safely update model training feature checkboxes and label combo
        try:
            # Clear existing checkboxes
            for widget in self.features_checkboxes_frame.winfo_children():
                widget.destroy()
            self.feature_vars.clear()
            
            # Create checkboxes for each column
            for col in all_columns:
                var = tk.BooleanVar(value=False)
                self.feature_vars[col] = var
                checkbox = ttk.Checkbutton(self.features_checkboxes_frame, text=col, variable=var)
                checkbox.pack(anchor='w', padx=5, pady=3)
            
            # Pre-select the first column by default
            if len(all_columns) >= 1:
                self.feature_vars[all_columns[0]].set(True)
            
            # Update canvas scroll region after adding checkboxes
            self.features_canvas.update_idletasks()
            
            # Update label combo
            self.label_combo['values'] = all_columns
            
            if len(all_columns) >= 2:
                self.label_combo.current(1)
                self.label_var.set(all_columns[1])
            elif len(all_columns) >= 1:
                self.label_combo.current(0)
                self.label_var.set(all_columns[0])
        except Exception as e:
            print(f"Error updating model training columns: {e}")
        
        # Display info
        if all_columns:
            self.dataset_info.insert(tk.END, f"\n\n✓ Available columns for preprocessing: {', '.join(all_columns)}")
            self.dataset_info.insert(tk.END, f"\n  Default selected: '{all_columns[0]}'")
        else:
            self.text_column = None
            self.dataset_info.insert(tk.END, "\n\n✗ No columns found in dataset")
    
    def preview_preprocessing(self):
        """Preview preprocessing on sample data"""
        if self.df is None:
            messagebox.showwarning("Warning", "Please load a dataset first")
            return
        
        selected_col = self.column_var.get()
        if not selected_col:
            messagebox.showwarning("Warning", "Please select a column to preprocess")
            return
        
        thread = threading.Thread(target=self._preview_preprocessing_thread, args=(selected_col,))
        thread.daemon = True
        thread.start()
    
    def _preview_preprocessing_thread(self, selected_col):
        """Background thread for preprocessing preview"""
        self.preprocess_status_label.config(text="Loading preview...", foreground="orange")
        self.preprocess_progress_var.set(0)
        self.root.update_idletasks()
        
        try:
            self.preprocess_preview.delete(1.0, tk.END)
            
            # Get sample
            sample_df = self.df.head(5).copy()
            text_data = sample_df[selected_col]
            
            preview_text = f"PREPROCESSING PREVIEW - Column: '{selected_col}'\n" + "="*80 + "\n\n"
            preview_text += "ORIGINAL SAMPLES:\n"
            for i, text in enumerate(text_data, 1):
                preview_text += f"{i}. {text}\n\n"
            
            self.preprocess_progress_var.set(40)
            self.root.update_idletasks()
            
            # Apply selected preprocessing
            options = {
                'lowercase': self.preprocess_vars.get('Lowercasing', tk.BooleanVar(value=True)).get(),
                'remove_punct': self.preprocess_vars.get('Remove Punctuation', tk.BooleanVar(value=True)).get(),
                'remove_numbers': self.preprocess_vars.get('Remove Numbers', tk.BooleanVar(value=True)).get(),
                'remove_stopwords': self.preprocess_vars.get('Remove Stopwords', tk.BooleanVar(value=True)).get(),
                'remove_extra_whitespace': self.preprocess_vars.get('Remove Extra Whitespace', tk.BooleanVar(value=True)).get()
            }
            
            processed = preprocess(text_data, **options)
            self.preprocess_progress_var.set(80)
            self.root.update_idletasks()
            
            preview_text += "\n" + "="*80 + "\nPREPROCESSED SAMPLES:\n"
            for i, text in enumerate(processed, 1):
                preview_text += f"{i}. {text}\n\n"
            
            self.preprocess_preview.insert(1.0, preview_text)
            self.preprocess_status_label.config(text="Preview ready", foreground="green")
            self.preprocess_progress_var.set(100)
        except Exception as e:
            self.preprocess_status_label.config(text="Error loading preview", foreground="red")
            messagebox.showerror("Error", f"Preview failed: {str(e)}")
        finally:
            self.root.update_idletasks()
    
    def apply_preprocessing(self):
        """Apply preprocessing to entire dataset"""
        if self.df is None:
            messagebox.showwarning("Warning", "Please load a dataset first")
            return
        
        selected_col = self.column_var.get()
        if not selected_col:
            messagebox.showwarning("Warning", "Please select a column to preprocess")
            return
        
        thread = threading.Thread(target=self._apply_preprocessing_thread, args=(selected_col,))
        thread.daemon = True
        thread.start()
    
    def _apply_preprocessing_thread(self, selected_col):
        """Background thread for applying preprocessing"""
        self.preprocess_status_label.config(text="Preprocessing data...", foreground="orange")
        self.preprocess_progress_var.set(0)
        self.root.update_idletasks()
        
        try:
            options = {
                'lowercase': self.preprocess_vars.get('Lowercasing', tk.BooleanVar(value=True)).get(),
                'remove_punct': self.preprocess_vars.get('Remove Punctuation', tk.BooleanVar(value=True)).get(),
                'remove_numbers': self.preprocess_vars.get('Remove Numbers', tk.BooleanVar(value=True)).get(),
                'remove_stopwords': self.preprocess_vars.get('Remove Stopwords', tk.BooleanVar(value=True)).get(),
                'remove_extra_whitespace': self.preprocess_vars.get('Remove Extra Whitespace', tk.BooleanVar(value=True)).get()
            }
            
            self.preprocess_progress_var.set(50)
            self.root.update_idletasks()
            
            self.processed_df[selected_col] = preprocess(self.df[selected_col], **options)
            
            self.preprocess_status_label.config(text="Preprocessing complete", foreground="green")
            self.preprocess_progress_var.set(100)
            messagebox.showinfo("Success", f"Preprocessing applied to column '{selected_col}'")
        except Exception as e:
            self.preprocess_status_label.config(text="Error during preprocessing", foreground="red")
            self.preprocess_progress_var.set(0)
            messagebox.showerror("Error", f"Preprocessing failed: {str(e)}")
        finally:
            self.root.update_idletasks()
    
    def preview_augmentation(self):
        """Preview augmentation on sample data"""
        if self.processed_df is None:
            messagebox.showwarning("Warning", "Please apply preprocessing first")
            return
        
        selected_col = self.column_var.get()
        if not selected_col:
            messagebox.showwarning("Warning", "Please select a column to augment")
            return
        
        thread = threading.Thread(target=self._preview_augmentation_thread, args=(selected_col,))
        thread.daemon = True
        thread.start()
    
    def _preview_augmentation_thread(self, selected_col):
        """Background thread for augmentation preview"""
        self.augment_status_label.config(text="Loading augmentation preview...", foreground="orange")
        self.augment_progress_var.set(0)
        self.root.update_idletasks()
        
        try:
            self.augment_preview.delete(1.0, tk.END)
            
            sample_df = self.processed_df.head(2).copy()
            text_data = sample_df[selected_col]
            
            preview_text = f"AUGMENTATION PREVIEW - Column: '{selected_col}'\n" + "="*80 + "\n\n"
            preview_text += "ORIGINAL SAMPLES:\n"
            for i, text in enumerate(text_data, 1):
                preview_text += f"{i}. {text}\n\n"
            
            preview_text += "\n" + "="*80 + "\nAUGMENTED SAMPLES:\n"
            
            techniques = [t for t, v in self.augment_vars.items() if v.get()]
            for idx, technique in enumerate(techniques):
                try:
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    augmented = aug_func(text_data)
                    preview_text += f"\n{technique}:\n"
                    for i, text in enumerate(augmented, 1):
                        preview_text += f"  {i}. {text}\n"
                    progress = int((idx + 1) / len(techniques) * 100) if techniques else 100
                except Exception as e:
                    preview_text += f"\n{technique}: Error - {str(e)}\n"
                    progress = int((idx + 1) / len(techniques) * 100) if techniques else 100
                
                self.augment_progress_var.set(progress)
                self.root.update_idletasks()
            
            self.augment_preview.insert(1.0, preview_text)
            self.augment_status_label.config(text="Preview ready", foreground="green")
        except Exception as e:
            self.augment_status_label.config(text="Error loading preview", foreground="red")
        finally:
            self.augment_progress_var.set(100)
            self.root.update_idletasks()
    
    def apply_augmentation(self):
        """Apply augmentation to dataset"""
        if self.processed_df is None:
            messagebox.showwarning("Warning", "Please apply preprocessing first")
            return
        
        selected_col = self.column_var.get()
        if not selected_col:
            messagebox.showwarning("Warning", "Please select a column to augment")
            return
        
        thread = threading.Thread(target=self._apply_augmentation_thread, args=(selected_col,))
        thread.daemon = True
        thread.start()
    
    def _apply_augmentation_thread(self, selected_col):
        """Background thread for applying augmentation"""
        self.augment_status_label.config(text="Augmenting data...", foreground="orange")
        self.augment_progress_var.set(0)
        self.root.update_idletasks()
        
        try:
            augmented_dfs = [self.processed_df.copy()]
            techniques = [t for t, v in self.augment_vars.items() if v.get()]
            
            for idx, technique in enumerate(techniques):
                aug_df = self.processed_df.copy()
                aug_func = AUGMENTATION_TECHNIQUES[technique]
                aug_df[selected_col] = aug_func(self.processed_df[selected_col])
                augmented_dfs.append(aug_df)
                
                progress = int((idx + 1) / len(techniques) * 100) if techniques else 100
                self.augment_progress_var.set(progress)
                self.root.update_idletasks()
            
            self.processed_df = pd.concat(augmented_dfs, ignore_index=True)
            self.augment_status_label.config(text="Augmentation complete", foreground="green")
            messagebox.showinfo("Success", f"Augmentation complete. New dataset size: {len(self.processed_df)}")
        except Exception as e:
            self.augment_status_label.config(text="Error during augmentation", foreground="red")
            messagebox.showerror("Error", f"Augmentation failed: {str(e)}")
        finally:
            self.augment_progress_var.set(100)
            self.root.update_idletasks()
    
    def analyze_dataset(self):
        """Analyze dataset and provide suggestions"""
        if self.df is None:
            messagebox.showwarning("Warning", "Please load a dataset first")
            return
        
        thread = threading.Thread(target=self._analyze_dataset_thread)
        thread.daemon = True
        thread.start()
    
    def _analyze_dataset_thread(self):
        """Background thread for dataset analysis"""
        self.analysis_status_label.config(text="Analyzing dataset...", foreground="orange")
        self.analysis_progress_var.set(0)
        self.root.update_idletasks()
        
        try:
            self.analysis_text.delete(1.0, tk.END)
            
            analysis = analyze_dataset(self.df)
            self.analysis_progress_var.set(30)
            self.root.update_idletasks()
            
            analysis_text = f"""
DATASET ANALYSIS REPORT
{'='*100}

Total Samples: {analysis['total_samples']}
Columns: {', '.join(analysis['columns'])}

Missing Values:
{analysis['missing_values']}

"""
            
            self.analysis_progress_var.set(50)
            self.root.update_idletasks()
            
            # Preprocessing suggestions
            if 'suggestions' in analysis and analysis['suggestions']:
                analysis_text += f"""
RECOMMENDED PREPROCESSING TECHNIQUES:
{'='*100}
"""
                for i, suggestion in enumerate(analysis['suggestions'], 1):
                    analysis_text += f"{i}. {suggestion}\n"
            else:
                analysis_text += """
RECOMMENDED PREPROCESSING TECHNIQUES:
{'='*100}
1. Lowercasing
2. Remove Punctuation
3. Remove Extra Whitespace
"""
            
            self.analysis_progress_var.set(70)
            self.root.update_idletasks()
            
            # Augmentation suggestions based on dataset size
            analysis_text += f"""

AUGMENTATION TECHNIQUES (Recommended):
{'='*100}
"""
            if analysis['total_samples'] < 100:
                analysis_text += """
⚠ Small Dataset Detected (< 100 samples)
Recommended Augmentation Techniques:
1. Random Insertion - Increase dataset diversity
2. Synonym Replacement - Create variations
3. Random Swap - Mix word order
4. Back Translation - Generate paraphrases
5. Paraphrasing - Semantic variations
"""
            elif analysis['total_samples'] < 500:
                analysis_text += """
📊 Medium Dataset (100-500 samples)
Recommended Augmentation Techniques:
1. Synonym Replacement - Core variation technique
2. Paraphrasing - Better semantic coverage
3. Random Insertion - Add complexity
4. Sentence Shuffling - Structure variation
"""
            else:
                analysis_text += """
✓ Large Dataset (500+ samples)
Optional Augmentation Techniques:
1. Paraphrasing - Fine-grained variations
2. Back Translation - Different language perspectives
3. Noise Injection - Robustness testing
"""
            
            self.analysis_progress_var.set(90)
            self.root.update_idletasks()
            
            if 'avg_text_length' in analysis:
                analysis_text += f"""

TEXT STATISTICS:
{'='*100}
Average Text Length: {analysis['avg_text_length']:.2f} characters
Max Length: {analysis['max_text_length']} characters
Min Length: {analysis['min_text_length']} characters
"""

            
            self.analysis_text.insert(1.0, analysis_text)
            self.analysis_status_label.config(text="Analysis complete", foreground="green")
            self.analysis_progress_var.set(100)
        except Exception as e:
            self.analysis_status_label.config(text="Error during analysis", foreground="red")
            messagebox.showerror("Error", f"Analysis failed: {str(e)}")
            self.analysis_progress_var.set(0)
        finally:
            self.root.update_idletasks()
    
    def train_model(self):
        """Train selected model in background"""
        if self.processed_df is None:
            messagebox.showwarning("Warning", "Please process data first")
            return
        
        # Get selected feature columns from checkboxes
        selected_features = [col for col, var in self.feature_vars.items() if var.get()]
        label_col = self.label_var.get()
        
        if not selected_features:
            messagebox.showwarning("Warning", "Please select at least one feature column")
            return
        
        if not label_col:
            messagebox.showwarning("Warning", "Please select a label column")
            return
        
        if label_col in selected_features:
            messagebox.showwarning("Warning", "Label column cannot be a feature column")
            return
        
        model_choice = self.trad_model_var.get() or self.deep_model_var.get()
        
        if not model_choice:
            messagebox.showwarning("Warning", "Please select a model")
            return
        
        # Run training in background thread
        thread = threading.Thread(target=self._train_model_thread, args=(model_choice, selected_features, label_col))
        thread.daemon = True
        thread.start()
    
    def _train_model_thread(self, model_name, text_columns, label_column):
        """Training thread - handles multiple feature columns"""
        try:
            # Store trained features and label for testing tab
            self.trained_features = text_columns
            self.trained_label = label_column
            
            self.train_output.delete(1.0, tk.END)
            self.progress_var.set(0)
            
            self.train_output.insert(tk.END, f"Training {model_name}...\n")
            self.train_output.insert(tk.END, f"Features: {', '.join(text_columns)}\n")
            self.train_output.insert(tk.END, f"Label: {label_column}\n\n")
            self.root.update()
            
            # Combine multiple feature columns into a single text column
            if isinstance(text_columns, list):
                if len(text_columns) == 1:
                    # Single column
                    text = self.processed_df[text_columns[0]]
                else:
                    # Multiple columns - concatenate with space
                    text = self.processed_df[text_columns].apply(
                        lambda row: ' '.join(row.astype(str)), axis=1
                    )
            else:
                # Single column (fallback)
                text = self.processed_df[text_columns]
            
            labels = self.processed_df[label_column]
            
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
            
            # Show results in Results section
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(1.0, f"Model: {model_name}\n{results_summary}")
            
            # Switch to Model Training & Results tab (index 3 now, not 5)
            self.notebook.select(3)
            
        except Exception as e:
            self.train_output.insert(tk.END, f"\nError: {str(e)}")
            messagebox.showerror("Training Error", str(e))
    
    def save_model(self):
        """Save trained model to file"""
        if self.model is None:
            messagebox.showwarning("Warning", "Please train a model first")
            return
        
        # Ask user for file format
        format_window = tk.Toplevel(self.root)
        format_window.title("Save Model")
        format_window.geometry("300x200")
        
        ttk.Label(format_window, text="Select Model Format:").pack(pady=10)
        
        format_var = tk.StringVar(value="joblib")
        formats = [
            ("Joblib (.pkl)", "joblib"),
            ("Pickle (.pickle)", "pickle"),
            ("H5 Format (.h5)", "h5"),
        ]
        
        for text, value in formats:
            ttk.Radiobutton(format_window, text=text, variable=format_var, value=value).pack(anchor='w', padx=20)
        
        def save_with_format():
            selected_format = format_var.get()
            file_path = filedialog.asksaveasfilename(
                defaultextension=f".{selected_format}",
                filetypes=[
                    ("Joblib files", "*.pkl") if selected_format == "joblib" else 
                    ("Pickle files", "*.pickle") if selected_format == "pickle" else 
                    ("HDF5 files", "*.h5"),
                ]
            )
            
            if file_path:
                try:
                    import joblib
                    import pickle
                    
                    # Prepare model package with vectorizer
                    model_package = {
                        'model': self.model,
                        'vectorizer': self.vectorizer,
                        'trained_features': getattr(self, 'trained_features', None),
                        'trained_label': getattr(self, 'trained_label', None)
                    }
                    
                    if selected_format == "joblib":
                        joblib.dump(model_package, file_path)
                        messagebox.showinfo("Success", f"Model saved to {file_path}\n\nNote: Vectorizer is included for predictions.")
                    elif selected_format == "pickle":
                        with open(file_path, 'wb') as f:
                            pickle.dump(model_package, f)
                        messagebox.showinfo("Success", f"Model saved to {file_path}\n\nNote: Vectorizer is included for predictions.")
                    elif selected_format == "h5":
                        # For neural network models - just save the model, not the package
                        try:
                            self.model.save(file_path)
                            messagebox.showinfo("Success", f"Model saved to {file_path}\n\n⚠ Note: H5 format doesn't include the vectorizer.\nFor full functionality, please train in the same session.")
                        except AttributeError:
                            messagebox.showerror("Error", "H5 format only works with neural network models. Use Joblib or Pickle for traditional models.")
                    
                    format_window.destroy()
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to save model: {str(e)}")

        
        ttk.Button(format_window, text="Save", command=save_with_format).pack(pady=10)
        ttk.Button(format_window, text="Cancel", command=format_window.destroy).pack(pady=5)
    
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
    
    def create_testing_tab(self):
        """Testing tab for model inference on new data"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Testing")
        
        # Status bar
        status_frame = ttk.Frame(tab)
        status_frame.pack(fill='x', padx=5, pady=5)
        self.testing_status_label = ttk.Label(status_frame, text="Ready", foreground="green")
        self.testing_status_label.pack(side='left', padx=5)
        self.testing_progress_var = tk.IntVar()
        self.testing_progress_bar = ttk.Progressbar(status_frame, variable=self.testing_progress_var, maximum=100)
        self.testing_progress_bar.pack(side='left', fill='x', expand=True, padx=5)
        
        # Left panel: Model and input configuration
        left_frame = ttk.LabelFrame(tab, text="Model & Input Configuration", padding=10)
        left_frame.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        
        # Load model button
        button_frame1 = ttk.Frame(left_frame)
        button_frame1.pack(fill='x', pady=5)
        ttk.Button(button_frame1, text="Load Trained Model", command=self.load_model_for_testing).pack(fill='x')
        self.model_status_label = ttk.Label(left_frame, text="No model loaded", foreground="red")
        self.model_status_label.pack(fill='x', pady=5)
        
        # Feature columns info
        ttk.Label(left_frame, text="Feature Columns to Use:", font=('Arial', 9, 'bold')).pack(anchor='w', pady=(10, 5))
        self.testing_features_text = scrolledtext.ScrolledText(left_frame, height=8, width=40)
        self.testing_features_text.pack(fill='x', pady=5)
        self.testing_features_text.config(state='disabled')
        
        # Test data source selection
        ttk.Label(left_frame, text="Test Data Source:", font=('Arial', 9, 'bold')).pack(anchor='w', pady=(10, 5))
        
        self.testing_source_var = tk.StringVar(value="single_text")
        ttk.Radiobutton(left_frame, text="Single Text Input", variable=self.testing_source_var, value="single_text").pack(anchor='w', pady=3)
        ttk.Radiobutton(left_frame, text="Batch from CSV/Excel", variable=self.testing_source_var, value="batch_file").pack(anchor='w', pady=3)
        
        # Buttons
        button_frame2 = ttk.Frame(left_frame)
        button_frame2.pack(fill='x', pady=10)
        ttk.Button(button_frame2, text="Predict", command=self.predict).pack(fill='x', pady=3)
        ttk.Button(button_frame2, text="Load Batch File", command=self.load_batch_file).pack(fill='x', pady=3)
        
        # Right panel: Prediction input and results
        right_frame = ttk.LabelFrame(tab, text="Test Input & Predictions", padding=10)
        right_frame.pack(side='right', fill='both', expand=True, padx=5, pady=5)
        
        ttk.Label(right_frame, text="Enter Test Text:", font=('Arial', 9, 'bold')).pack(anchor='w')
        self.test_input = scrolledtext.ScrolledText(right_frame, height=8, width=60)
        self.test_input.pack(fill='x', pady=5)
        
        ttk.Label(right_frame, text="Predictions & Results:", font=('Arial', 9, 'bold')).pack(anchor='w', pady=(10, 0))
        self.test_results = scrolledtext.ScrolledText(right_frame, height=20, width=60)
        self.test_results.pack(fill='both', expand=True, pady=5)
        
        # Store batch data if loaded
        self.batch_data = None
        self.trained_features = None
        self.trained_label = None
    
    def load_model_for_testing(self):
        """Load a previously trained model - from session or local storage"""
        # First check if there's a current session model
        if self.model is not None:
            self.model_status_label.config(text="✓ Current session model loaded", foreground="green")
            
            # Display which features were used for training
            if hasattr(self, 'trained_features') and self.trained_features:
                features_text = ", ".join(self.trained_features) if isinstance(self.trained_features, list) else str(self.trained_features)
                self.testing_features_text.config(state='normal')
                self.testing_features_text.delete(1.0, tk.END)
                self.testing_features_text.insert(1.0, features_text)
                self.testing_features_text.config(state='disabled')
            return
        
        # If no current session model, offer to load from file
        messagebox.showinfo("Info", "No model in current session. Please select a saved model file.")
        
        file_path = filedialog.askopenfilename(
            filetypes=[("Joblib files", "*.pkl"), ("Pickle files", "*.pickle"), ("H5 files", "*.h5"), ("All files", "*.*")]
        )
        
        if not file_path:
            self.model_status_label.config(text="Load cancelled", foreground="orange")
            return
        
        try:
            import joblib
            import pickle
            
            if file_path.endswith('.pkl'):
                self.model = joblib.load(file_path)
                self.model_status_label.config(text=f"✓ Loaded: {file_path.split(chr(92))[-1]}", foreground="green")
                messagebox.showinfo("Success", f"Model loaded from {file_path}")
            elif file_path.endswith('.pickle'):
                with open(file_path, 'rb') as f:
                    self.model = pickle.load(f)
                self.model_status_label.config(text=f"✓ Loaded: {file_path.split(chr(92))[-1]}", foreground="green")
                messagebox.showinfo("Success", f"Model loaded from {file_path}")
            elif file_path.endswith('.h5'):
                from tensorflow import keras
                self.model = keras.models.load_model(file_path)
                self.model_status_label.config(text=f"✓ Loaded: {file_path.split(chr(92))[-1]}", foreground="green")
                messagebox.showinfo("Success", f"Model loaded from {file_path}")
            else:
                # Try joblib by default
                self.model = joblib.load(file_path)
                self.model_status_label.config(text=f"✓ Loaded: {file_path.split(chr(92))[-1]}", foreground="green")
                messagebox.showinfo("Success", f"Model loaded from {file_path}")
            
            # Set default features display if not available
            if not hasattr(self, 'trained_features') or not self.trained_features:
                self.testing_features_text.config(state='normal')
                self.testing_features_text.delete(1.0, tk.END)
                self.testing_features_text.insert(1.0, "Model loaded from file\n(Features not tracked)")
                self.testing_features_text.config(state='disabled')
                
        except Exception as e:
            self.model_status_label.config(text="Load failed", foreground="red")
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")

    
    def load_batch_file(self):
        """Load batch data for predictions"""
        file_path = filedialog.askopenfilename(
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            self.batch_data = pd.read_csv(file_path) if file_path.endswith('.csv') else pd.read_excel(file_path)
            messagebox.showinfo("Success", f"Loaded {len(self.batch_data)} samples from batch file")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load batch file: {str(e)}")
    
    def predict(self):
        """Make predictions on test data"""
        if self.model is None:
            messagebox.showerror("Error", "No model loaded. Please load or train a model first.")
            return
        
        try:
            self.testing_status_label.config(text="Processing...", foreground="orange")
            self.testing_progress_var.set(0)
            self.root.update()
            
            # Determine testing source
            if self.testing_source_var.get() == "single_text":
                self._predict_single_text()
            else:
                if self.batch_data is None:
                    messagebox.showerror("Error", "No batch file loaded. Please load a batch file first.")
                    return
                self._predict_batch()
            
            self.testing_status_label.config(text="Ready", foreground="green")
            self.testing_progress_var.set(100)
            
        except Exception as e:
            self.testing_status_label.config(text="Error", foreground="red")
            messagebox.showerror("Error", f"Prediction failed: {str(e)}")
    
    def _predict_single_text(self):
        """Predict on single text input"""
        text = self.test_input.get(1.0, tk.END).strip()
        
        if not text:
            messagebox.showwarning("Warning", "Please enter some text to predict.")
            return
        
        try:
            from core.preprocessing import preprocess
            
            # Preprocess the input text
            processed_text = preprocess(text)
            
            # Check for vectorizer
            if self.vectorizer is None:
                messagebox.showerror(
                    "Error", 
                    "Vectorizer not available.\n\n"
                    "If you loaded the model from a file, you'll need to train a new model in the current session first.\n"
                    "The vectorizer is specific to your training data."
                )
                return
            
            X_test = self.vectorizer.transform([processed_text])
            
            if hasattr(self.model, 'predict_proba'):
                # Traditional ML model with probability
                prediction = self.model.predict(X_test)[0]
                probabilities = self.model.predict_proba(X_test)[0]
                
                result = f"""
INPUT TEXT:
{'-'*80}
{text}

PROCESSED TEXT:
{'-'*80}
{processed_text}

PREDICTION RESULT:
{'-'*80}
Class: {prediction}
Confidence: {max(probabilities):.4f} ({max(probabilities)*100:.2f}%)

PROBABILITY DISTRIBUTION:
{'-'*80}
"""
                for i, prob in enumerate(probabilities):
                    result += f"Class {i}: {prob:.4f} ({prob*100:.2f}%)\n"
            else:
                # Deep learning model
                prediction = self.model.predict(X_test, verbose=0)
                
                result = f"""
INPUT TEXT:
{'-'*80}
{text}

PROCESSED TEXT:
{'-'*80}
{processed_text}

PREDICTION RESULT:
{'-'*80}
Shape: {prediction.shape}
Raw Output:\n{prediction}
"""
            
            self.test_results.delete(1.0, tk.END)
            self.test_results.insert(1.0, result)
            
        except Exception as e:
            messagebox.showerror("Error", f"Single text prediction failed: {str(e)}")
            import traceback
            self.test_results.delete(1.0, tk.END)
            self.test_results.insert(1.0, f"Error: {str(e)}\n\nTraceback:\n{traceback.format_exc()}")


    
    def _predict_batch(self):
        """Predict on batch data"""
        try:
            from core.preprocessing import preprocess
            
            if self.vectorizer is None:
                raise ValueError("Vectorizer not available. Please train a model first.")
            
            self.test_results.delete(1.0, tk.END)
            self.test_results.insert(1.0, "Processing batch predictions...\n\n")
            self.root.update()
            
            results = []
            total = len(self.batch_data)
            
            # Get feature columns from trained features
            if self.trained_features:
                feature_cols = self.trained_features if isinstance(self.trained_features, list) else [self.trained_features]
            else:
                # Fallback: use first column
                feature_cols = [self.batch_data.columns[0]]
            
            for idx, row in self.batch_data.iterrows():
                # Progress update
                progress = int((idx / total) * 100)
                self.testing_progress_var.set(progress)
                self.root.update()
                
                try:
                    # Combine multiple feature columns if needed
                    if len(feature_cols) > 1:
                        # Check if all feature columns exist in batch data
                        available_cols = [col for col in feature_cols if col in self.batch_data.columns]
                        if available_cols:
                            text = ' '.join(str(row[col]) for col in available_cols)
                        else:
                            text = str(row[self.batch_data.columns[0]])
                    else:
                        col = feature_cols[0] if feature_cols[0] in self.batch_data.columns else self.batch_data.columns[0]
                        text = str(row[col])
                    
                    processed_text = preprocess(text)
                    X_test = self.vectorizer.transform([processed_text])
                    prediction = self.model.predict(X_test)[0]
                    
                    if hasattr(self.model, 'predict_proba'):
                        probabilities = self.model.predict_proba(X_test)[0]
                        confidence = max(probabilities)
                        results.append({
                            'Row': idx,
                            'Text (Preview)': text[:40] + '...' if len(text) > 40 else text,
                            'Prediction': prediction,
                            'Confidence': f"{confidence:.4f}"
                        })
                    else:
                        results.append({
                            'Row': idx,
                            'Text (Preview)': text[:40] + '...' if len(text) > 40 else text,
                            'Prediction': prediction,
                            'Confidence': 'N/A'
                        })
                
                except Exception as e:
                    results.append({
                        'Row': idx,
                        'Text (Preview)': str(text)[:40] + '...',
                        'Prediction': 'ERROR',
                        'Confidence': str(e)[:30]
                    })
            
            # Display results
            self.test_results.delete(1.0, tk.END)
            result_text = "BATCH PREDICTIONS\n" + "="*100 + "\n"
            result_text += f"Total Samples Processed: {total}\n"
            result_text += f"Feature Columns Used: {', '.join(feature_cols)}\n\n"
            
            # Convert results to DataFrame for display
            results_df = pd.DataFrame(results)
            result_text += results_df.to_string(index=False) + "\n"
            
            successful = sum(1 for r in results if r['Prediction'] != 'ERROR')
            result_text += f"\n\nSuccessfully Predicted: {successful}/{total}"
            
            self.test_results.insert(1.0, result_text)
            messagebox.showinfo("Success", f"Completed predictions on {total} samples ({successful} successful)")
            
        except Exception as e:
            messagebox.showerror("Error", f"Batch prediction failed: {str(e)}")
            import traceback
            self.test_results.delete(1.0, tk.END)
            self.test_results.insert(1.0, f"Error: {str(e)}\n\nTraceback:\n{traceback.format_exc()}")



if __name__ == "__main__":
    root = tk.Tk()
    app = NLPApp(root)
    root.mainloop()
