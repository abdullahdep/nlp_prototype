import wx
import pandas as pd
import threading
from core.preprocessing import preprocess, PREPROCESSING_OPTIONS
from core.augmentation import AUGMENTATION_TECHNIQUES
from core.analyzer import analyze_dataset
from core.traditional_models import TRADITIONAL_MODELS
from core.deep_models import DEEP_MODELS
from core.metrics import evaluate_detailed, get_metrics_summary


class NLPFrame(wx.Frame):
    def __init__(self):
        super().__init__(None, title="NLP Preprocessing & Augmentation - wxPython", size=(1400, 900))
        
        self.df = None
        self.processed_df = None
        self.text_column = None
        self.label_column = None
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize UI"""
        # Create notebook for tabs
        notebook = wx.Notebook(self)
        
        # Create tabs
        self.create_dataset_tab(notebook)
        self.create_preprocessing_tab(notebook)
        self.create_augmentation_tab(notebook)
        self.create_analysis_tab(notebook)
        self.create_model_tab(notebook)
        self.create_results_tab(notebook)
    
    def create_dataset_tab(self, notebook):
        """Dataset tab"""
        panel = wx.Panel(notebook)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        btn = wx.Button(panel, label="Load CSV File")
        btn.Bind(wx.EVT_BUTTON, self.load_dataset)
        sizer.Add(btn, 0, wx.ALL, 5)
        
        self.dataset_text = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        sizer.Add(self.dataset_text, 1, wx.ALL | wx.EXPAND, 5)
        
        panel.SetSizer(sizer)
        notebook.AddPage(panel, "Dataset")
    
    def create_preprocessing_tab(self, notebook):
        """Preprocessing tab"""
        panel = wx.Panel(notebook)
        sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        # Left panel
        left_sizer = wx.BoxSizer(wx.VERTICAL)
        left_sizer.Add(wx.StaticText(panel, label="Preprocessing Options:"), 0, wx.ALL, 5)
        
        self.preprocess_checks = {}
        for option in PREPROCESSING_OPTIONS.keys():
            check = wx.CheckBox(panel, label=option)
            check.SetValue(True)
            self.preprocess_checks[option] = check
            left_sizer.Add(check, 0, wx.ALL, 3)
        
        left_sizer.Add(wx.StaticText(panel, label=""), 0, wx.ALL, 10)
        
        apply_btn = wx.Button(panel, label="Apply Preprocessing")
        apply_btn.Bind(wx.EVT_BUTTON, self.apply_preprocessing)
        left_sizer.Add(apply_btn, 0, wx.ALL | wx.EXPAND, 5)
        
        preview_btn = wx.Button(panel, label="Preview")
        preview_btn.Bind(wx.EVT_BUTTON, self.preview_preprocessing)
        left_sizer.Add(preview_btn, 0, wx.ALL | wx.EXPAND, 5)
        
        left_sizer.AddStretchSpacer()
        
        left_panel = wx.Panel(panel)
        left_panel.SetSizer(left_sizer)
        sizer.Add(left_panel, 0, wx.ALL | wx.EXPAND, 5)
        
        # Right panel
        right_sizer = wx.BoxSizer(wx.VERTICAL)
        right_sizer.Add(wx.StaticText(panel, label="Preview:"), 0, wx.ALL, 5)
        
        self.preprocess_preview = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        right_sizer.Add(self.preprocess_preview, 1, wx.ALL | wx.EXPAND, 5)
        
        right_panel = wx.Panel(panel)
        right_panel.SetSizer(right_sizer)
        sizer.Add(right_panel, 1, wx.ALL | wx.EXPAND, 0)
        
        panel.SetSizer(sizer)
        notebook.AddPage(panel, "Preprocessing")
    
    def create_augmentation_tab(self, notebook):
        """Augmentation tab"""
        panel = wx.Panel(notebook)
        sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        # Left panel
        left_sizer = wx.BoxSizer(wx.VERTICAL)
        left_sizer.Add(wx.StaticText(panel, label="Augmentation Techniques:"), 0, wx.ALL, 5)
        
        self.augment_checks = {}
        for technique in AUGMENTATION_TECHNIQUES.keys():
            check = wx.CheckBox(panel, label=technique)
            self.augment_checks[technique] = check
            left_sizer.Add(check, 0, wx.ALL, 3)
        
        left_sizer.Add(wx.StaticText(panel, label=""), 0, wx.ALL, 10)
        
        apply_btn = wx.Button(panel, label="Apply Augmentation")
        apply_btn.Bind(wx.EVT_BUTTON, self.apply_augmentation)
        left_sizer.Add(apply_btn, 0, wx.ALL | wx.EXPAND, 5)
        
        preview_btn = wx.Button(panel, label="Preview")
        preview_btn.Bind(wx.EVT_BUTTON, self.preview_augmentation)
        left_sizer.Add(preview_btn, 0, wx.ALL | wx.EXPAND, 5)
        
        left_sizer.AddStretchSpacer()
        
        left_panel = wx.Panel(panel)
        left_panel.SetSizer(left_sizer)
        sizer.Add(left_panel, 0, wx.ALL | wx.EXPAND, 5)
        
        # Right panel
        right_sizer = wx.BoxSizer(wx.VERTICAL)
        right_sizer.Add(wx.StaticText(panel, label="Augmented Samples:"), 0, wx.ALL, 5)
        
        self.augment_preview = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        right_sizer.Add(self.augment_preview, 1, wx.ALL | wx.EXPAND, 5)
        
        right_panel = wx.Panel(panel)
        right_panel.SetSizer(right_sizer)
        sizer.Add(right_panel, 1, wx.ALL | wx.EXPAND, 0)
        
        panel.SetSizer(sizer)
        notebook.AddPage(panel, "Augmentation")
    
    def create_analysis_tab(self, notebook):
        """Analysis tab"""
        panel = wx.Panel(notebook)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        btn = wx.Button(panel, label="Analyze Dataset")
        btn.Bind(wx.EVT_BUTTON, self.analyze_dataset)
        sizer.Add(btn, 0, wx.ALL | wx.EXPAND, 5)
        
        self.analysis_text = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        sizer.Add(self.analysis_text, 1, wx.ALL | wx.EXPAND, 5)
        
        panel.SetSizer(sizer)
        notebook.AddPage(panel, "Analysis")
    
    def create_model_tab(self, notebook):
        """Model training tab"""
        panel = wx.Panel(notebook)
        sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        # Left panel
        left_sizer = wx.BoxSizer(wx.VERTICAL)
        
        left_sizer.Add(wx.StaticText(panel, label="Traditional Models:"), 0, wx.ALL, 5)
        self.trad_choice = wx.Choice(panel, choices=list(TRADITIONAL_MODELS.keys()))
        self.trad_choice.SetSelection(0)
        left_sizer.Add(self.trad_choice, 0, wx.ALL | wx.EXPAND, 5)
        
        left_sizer.Add(wx.StaticText(panel, label="Deep Learning Models:"), 0, wx.ALL, 5)
        self.deep_choice = wx.Choice(panel, choices=list(DEEP_MODELS.keys()))
        self.deep_choice.SetSelection(0)
        left_sizer.Add(self.deep_choice, 0, wx.ALL | wx.EXPAND, 5)
        
        left_sizer.Add(wx.StaticText(panel, label=""), 0, wx.ALL, 10)
        
        train_btn = wx.Button(panel, label="Train Model")
        train_btn.Bind(wx.EVT_BUTTON, self.train_model)
        left_sizer.Add(train_btn, 0, wx.ALL | wx.EXPAND, 5)
        
        left_sizer.AddStretchSpacer()
        
        left_panel = wx.Panel(panel)
        left_panel.SetSizer(left_sizer)
        sizer.Add(left_panel, 0, wx.ALL | wx.EXPAND, 5)
        
        # Right panel
        right_sizer = wx.BoxSizer(wx.VERTICAL)
        right_sizer.Add(wx.StaticText(panel, label="Training Output:"), 0, wx.ALL, 5)
        
        self.train_output = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        right_sizer.Add(self.train_output, 1, wx.ALL | wx.EXPAND, 5)
        
        self.progress = wx.Gauge(panel, range=100)
        right_sizer.Add(self.progress, 0, wx.ALL | wx.EXPAND, 5)
        
        right_panel = wx.Panel(panel)
        right_panel.SetSizer(right_sizer)
        sizer.Add(right_panel, 1, wx.ALL | wx.EXPAND, 0)
        
        panel.SetSizer(sizer)
        notebook.AddPage(panel, "Model Training")
    
    def create_results_tab(self, notebook):
        """Results tab"""
        panel = wx.Panel(notebook)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        self.results_text = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        sizer.Add(self.results_text, 1, wx.ALL | wx.EXPAND, 5)
        
        export_btn = wx.Button(panel, label="Export Results")
        export_btn.Bind(wx.EVT_BUTTON, self.export_results)
        sizer.Add(export_btn, 0, wx.ALL | wx.EXPAND, 5)
        
        panel.SetSizer(sizer)
        notebook.AddPage(panel, "Results")
    
    def load_dataset(self, event):
        """Load dataset"""
        with wx.FileDialog(self, "Load Dataset", wildcard="CSV files (*.csv)|*.csv") as dialog:
            if dialog.ShowModal() == wx.ID_OK:
                try:
                    self.df = pd.read_csv(dialog.GetPath())
                    self.processed_df = self.df.copy()
                    self.display_dataset_info()
                    wx.MessageBox(f"Loaded {len(self.df)} samples", "Success")
                except Exception as e:
                    wx.MessageBox(str(e), "Error", wx.ICON_ERROR)
    
    def display_dataset_info(self):
        """Display dataset info"""
        info = f"DATASET INFO\n{'='*60}\nShape: {self.df.shape}\n\n{str(self.df.head())}"
        self.dataset_text.SetValue(info)
        
        for col in self.df.columns:
            if self.df[col].dtype == 'object' and self.text_column is None:
                self.text_column = col
            elif self.label_column is None:
                self.label_column = col
    
    def preview_preprocessing(self, event):
        """Preview preprocessing"""
        if self.df is None:
            wx.MessageBox("Load dataset first", "Warning")
            return
        
        text = "PREPROCESSING PREVIEW\n" + "="*60 + "\n\n"
        sample = self.df[self.text_column].head(3)
        text += "Original:\n" + "\n".join(str(s) for s in sample) + "\n\n"
        
        options = {key: self.preprocess_checks[key].GetValue() for key in PREPROCESSING_OPTIONS.keys()}
        param_map = {
            'Lowercasing': 'lowercase',
            'Remove Punctuation': 'remove_punct',
            'Remove Numbers': 'remove_numbers',
            'Remove Stopwords': 'remove_stopwords',
            'Remove Extra Whitespace': 'remove_extra_whitespace'
        }
        params = {param_map[k]: v for k, v in options.items()}
        
        processed = preprocess(sample, **params)
        text += "Processed:\n" + "\n".join(str(s) for s in processed)
        
        self.preprocess_preview.SetValue(text)
    
    def apply_preprocessing(self, event):
        """Apply preprocessing"""
        if self.df is None:
            wx.MessageBox("Load dataset first", "Warning")
            return
        
        try:
            options = {key: self.preprocess_checks[key].GetValue() for key in PREPROCESSING_OPTIONS.keys()}
            param_map = {
                'Lowercasing': 'lowercase',
                'Remove Punctuation': 'remove_punct',
                'Remove Numbers': 'remove_numbers',
                'Remove Stopwords': 'remove_stopwords',
                'Remove Extra Whitespace': 'remove_extra_whitespace'
            }
            params = {param_map[k]: v for k, v in options.items()}
            self.processed_df[self.text_column] = preprocess(self.df[self.text_column], **params)
            wx.MessageBox("Preprocessing applied", "Success")
        except Exception as e:
            wx.MessageBox(str(e), "Error", wx.ICON_ERROR)
    
    def preview_augmentation(self, event):
        """Preview augmentation"""
        if self.processed_df is None:
            wx.MessageBox("Apply preprocessing first", "Warning")
            return
        
        text = "AUGMENTATION PREVIEW\n" + "="*60 + "\n\n"
        sample = self.processed_df[self.text_column].head(1)
        text += "Original:\n" + str(sample.iloc[0]) + "\n\n"
        
        for technique, check in self.augment_checks.items():
            if check.GetValue():
                try:
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    augmented = aug_func(sample)
                    text += f"\n{technique}:\n" + str(augmented.iloc[0]) + "\n"
                except:
                    pass
        
        self.augment_preview.SetValue(text)
    
    def apply_augmentation(self, event):
        """Apply augmentation"""
        if self.processed_df is None:
            wx.MessageBox("Apply preprocessing first", "Warning")
            return
        
        try:
            augmented_dfs = [self.processed_df.copy()]
            
            for technique, check in self.augment_checks.items():
                if check.GetValue():
                    aug_df = self.processed_df.copy()
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    aug_df[self.text_column] = aug_func(self.processed_df[self.text_column])
                    augmented_dfs.append(aug_df)
            
            self.processed_df = pd.concat(augmented_dfs, ignore_index=True)
            wx.MessageBox(f"New size: {len(self.processed_df)}", "Success")
        except Exception as e:
            wx.MessageBox(str(e), "Error", wx.ICON_ERROR)
    
    def analyze_dataset(self, event):
        """Analyze dataset"""
        if self.df is None:
            wx.MessageBox("Load dataset first", "Warning")
            return
        
        try:
            analysis = analyze_dataset(self.df)
            text = f"DATASET ANALYSIS\n{'='*60}\n\nTotal: {analysis['total_samples']}\nColumns: {analysis['columns']}"
            self.analysis_text.SetValue(text)
        except Exception as e:
            wx.MessageBox(str(e), "Error", wx.ICON_ERROR)
    
    def train_model(self, event):
        """Train model"""
        if self.processed_df is None:
            wx.MessageBox("Process data first", "Warning")
            return
        
        model_name = self.trad_choice.GetStringSelection()
        choice = TRADITIONAL_MODELS if model_name in TRADITIONAL_MODELS else DEEP_MODELS
        
        self.train_output.SetValue(f"Training {model_name}...\n")
        
        thread = threading.Thread(
            target=self._train_thread,
            args=(model_name, choice)
        )
        thread.daemon = True
        thread.start()
    
    def _train_thread(self, model_name, choice_dict):
        """Training thread"""
        try:
            train_func = choice_dict[model_name]
            result = train_func(self.processed_df[self.text_column], self.processed_df[self.label_column])
            model = result[0]
            X_test = result[1]
            y_test = result[2]
            
            metrics = evaluate_detailed(model, X_test, y_test)
            summary = get_metrics_summary(metrics)
            
            wx.CallAfter(self.train_output.SetValue, f"Training completed!\n{summary}")
            wx.CallAfter(self.results_text.SetValue, summary)
        except Exception as e:
            wx.CallAfter(wx.MessageBox, str(e), "Error", wx.ICON_ERROR)
    
    def export_results(self, event):
        """Export results"""
        with wx.FileDialog(self, "Export Results", wildcard="Text files (*.txt)|*.txt", style=wx.FD_SAVE) as dialog:
            if dialog.ShowModal() == wx.ID_OK:
                try:
                    with open(dialog.GetPath(), 'w') as f:
                        f.write(self.results_text.GetValue())
                    wx.MessageBox("Results exported", "Success")
                except Exception as e:
                    wx.MessageBox(str(e), "Error", wx.ICON_ERROR)


if __name__ == "__main__":
    app = wx.App()
    frame = NLPFrame()
    frame.Show()
    app.MainLoop()