from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.checkbox import CheckBox
from kivy.uix.popup import Popup
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.scrollview import ScrollView
from kivy.garden.matplotlib.backend_kivyagg import FigureCanvasKivyAgg
import pandas as pd
import threading
from core.preprocessing import preprocess, PREPROCESSING_OPTIONS
from core.augmentation import AUGMENTATION_TECHNIQUES
from core.analyzer import analyze_dataset
from core.traditional_models import TRADITIONAL_MODELS
from core.deep_models import DEEP_MODELS
from core.metrics import evaluate_detailed, get_metrics_summary


class NLPApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.df = None
        self.processed_df = None
        self.text_column = None
        self.label_column = None
    
    def build(self):
        """Build the app UI"""
        main_layout = BoxLayout(orientation='vertical', padding=10, spacing=10)
        
        # Title
        main_layout.add_widget(Label(text='NLP Preprocessing & Augmentation Tool', 
                                     size_hint_y=0.1, font_size='20sp'))
        
        # Button layout
        button_layout = GridLayout(cols=4, size_hint_y=0.1, spacing=10)
        
        load_btn = Button(text='Load Dataset')
        load_btn.bind(on_press=self.load_dataset)
        button_layout.add_widget(load_btn)
        
        preprocess_btn = Button(text='Preprocess')
        preprocess_btn.bind(on_press=self.show_preprocessing_options)
        button_layout.add_widget(preprocess_btn)
        
        augment_btn = Button(text='Augment')
        augment_btn.bind(on_press=self.show_augmentation_options)
        button_layout.add_widget(augment_btn)
        
        analyze_btn = Button(text='Analyze')
        analyze_btn.bind(on_press=self.analyze_data)
        button_layout.add_widget(analyze_btn)
        
        main_layout.add_widget(button_layout)
        
        # Info display
        info_scroll = ScrollView(size_hint=(1, 0.8))
        self.info_text = TextInput(text='Load a dataset to get started...',
                                   multiline=True, readonly=True)
        info_scroll.add_widget(self.info_text)
        main_layout.add_widget(info_scroll)
        
        return main_layout
    
    def load_dataset(self, instance):
        """Load dataset file"""
        content = BoxLayout(orientation='vertical')
        
        file_chooser = FileChooserListView(filters=['*.csv', '*.xlsx'])
        content.add_widget(file_chooser)
        
        btn_layout = BoxLayout(size_hint_y=0.1, spacing=10)
        
        load_btn = Button(text='Load')
        close_btn = Button(text='Cancel')
        
        btn_layout.add_widget(load_btn)
        btn_layout.add_widget(close_btn)
        content.add_widget(btn_layout)
        
        popup = Popup(title='Load Dataset', content=content, size_hint=(0.9, 0.9))
        
        def load_file(instance):
            if file_chooser.selection:
                try:
                    self.df = pd.read_csv(file_chooser.selection[0])
                    self.processed_df = self.df.copy()
                    self.display_dataset_info()
                    popup.dismiss()
                except Exception as e:
                    self.info_text.text = f"Error: {str(e)}"
        
        load_btn.bind(on_press=load_file)
        close_btn.bind(on_press=popup.dismiss)
        
        popup.open()
    
    def display_dataset_info(self):
        """Display dataset information"""
        info = f"""DATASET LOADED
Shape: {self.df.shape[0]} samples × {self.df.shape[1]} columns
Columns: {', '.join(self.df.columns)}

First 5 rows:
{self.df.head().to_string()}

Select preprocessing or augmentation options above."""
        
        self.info_text.text = info
        
        # Auto-detect columns
        for col in self.df.columns:
            if self.df[col].dtype == 'object' and self.text_column is None:
                self.text_column = col
            elif self.label_column is None:
                self.label_column = col
    
    def show_preprocessing_options(self, instance):
        """Show preprocessing options"""
        if self.df is None:
            self.info_text.text = "Please load a dataset first"
            return
        
        content = BoxLayout(orientation='vertical', padding=10, spacing=10)
        
        scroll = ScrollView()
        options_layout = GridLayout(cols=1, size_hint_y=None, spacing=5)
        options_layout.bind(minimum_height=options_layout.setter('height'))
        
        self.preprocess_checks = {}
        for option in PREPROCESSING_OPTIONS.keys():
            check = CheckBox(size_hint_y=None, height=40)
            self.preprocess_checks[option] = check
            
            box = BoxLayout(size_hint_y=None, height=40, spacing=10)
            box.add_widget(Label(text=option, size_hint_x=0.7))
            box.add_widget(check)
            options_layout.add_widget(box)
        
        scroll.add_widget(options_layout)
        content.add_widget(scroll)
        
        btn_layout = BoxLayout(size_hint_y=0.15, spacing=10)
        
        apply_btn = Button(text='Apply')
        preview_btn = Button(text='Preview')
        close_btn = Button(text='Cancel')
        
        btn_layout.add_widget(apply_btn)
        btn_layout.add_widget(preview_btn)
        btn_layout.add_widget(close_btn)
        content.add_widget(btn_layout)
        
        popup = Popup(title='Preprocessing Options', content=content, size_hint=(0.9, 0.9))
        
        def apply_preprocess(instance):
            self.apply_preprocessing()
            popup.dismiss()
        
        apply_btn.bind(on_press=apply_preprocess)
        preview_btn.bind(on_press=lambda x: self.preview_preprocessing(popup))
        close_btn.bind(on_press=popup.dismiss)
        
        popup.open()
    
    def apply_preprocessing(self):
        """Apply preprocessing"""
        try:
            options = {key: self.preprocess_checks[key].active for key in PREPROCESSING_OPTIONS.keys()}
            param_map = {
                'Lowercasing': 'lowercase',
                'Remove Punctuation': 'remove_punct',
                'Remove Numbers': 'remove_numbers',
                'Remove Stopwords': 'remove_stopwords',
                'Remove Extra Whitespace': 'remove_extra_whitespace'
            }
            params = {param_map[k]: v for k, v in options.items()}
            self.processed_df[self.text_column] = preprocess(self.df[self.text_column], **params)
            self.info_text.text = "Preprocessing applied successfully!"
        except Exception as e:
            self.info_text.text = f"Error: {str(e)}"
    
    def preview_preprocessing(self, popup):
        """Preview preprocessing"""
        try:
            options = {key: self.preprocess_checks[key].active for key in PREPROCESSING_OPTIONS.keys()}
            param_map = {
                'Lowercasing': 'lowercase',
                'Remove Punctuation': 'remove_punct',
                'Remove Numbers': 'remove_numbers',
                'Remove Stopwords': 'remove_stopwords',
                'Remove Extra Whitespace': 'remove_extra_whitespace'
            }
            params = {param_map[k]: v for k, v in options.items()}
            
            sample = self.df[self.text_column].head(2)
            processed = preprocess(sample, **params)
            
            preview_text = "PREVIEW:\n\nOriginal:\n"
            for s in sample:
                preview_text += f"- {s}\n"
            
            preview_text += "\nProcessed:\n"
            for s in processed:
                preview_text += f"- {s}\n"
            
            self.info_text.text = preview_text
        except Exception as e:
            self.info_text.text = f"Error: {str(e)}"
    
    def show_augmentation_options(self, instance):
        """Show augmentation options"""
        if self.processed_df is None:
            self.info_text.text = "Please apply preprocessing first"
            return
        
        content = BoxLayout(orientation='vertical', padding=10, spacing=10)
        
        scroll = ScrollView()
        options_layout = GridLayout(cols=1, size_hint_y=None, spacing=5)
        options_layout.bind(minimum_height=options_layout.setter('height'))
        
        self.augment_checks = {}
        for technique in AUGMENTATION_TECHNIQUES.keys():
            check = CheckBox(size_hint_y=None, height=40)
            self.augment_checks[technique] = check
            
            box = BoxLayout(size_hint_y=None, height=40, spacing=10)
            box.add_widget(Label(text=technique, size_hint_x=0.7))
            box.add_widget(check)
            options_layout.add_widget(box)
        
        scroll.add_widget(options_layout)
        content.add_widget(scroll)
        
        btn_layout = BoxLayout(size_hint_y=0.15, spacing=10)
        
        apply_btn = Button(text='Apply')
        close_btn = Button(text='Cancel')
        
        btn_layout.add_widget(apply_btn)
        btn_layout.add_widget(close_btn)
        content.add_widget(btn_layout)
        
        popup = Popup(title='Augmentation Options', content=content, size_hint=(0.9, 0.9))
        
        def apply_augment(instance):
            self.apply_augmentation()
            popup.dismiss()
        
        apply_btn.bind(on_press=apply_augment)
        close_btn.bind(on_press=popup.dismiss)
        
        popup.open()
    
    def apply_augmentation(self):
        """Apply augmentation"""
        try:
            augmented_dfs = [self.processed_df.copy()]
            
            for technique, check in self.augment_checks.items():
                if check.active:
                    aug_df = self.processed_df.copy()
                    aug_func = AUGMENTATION_TECHNIQUES[technique]
                    aug_df[self.text_column] = aug_func(self.processed_df[self.text_column])
                    augmented_dfs.append(aug_df)
            
            self.processed_df = pd.concat(augmented_dfs, ignore_index=True)
            self.info_text.text = f"Augmentation completed! New size: {len(self.processed_df)}"
        except Exception as e:
            self.info_text.text = f"Error: {str(e)}"
    
    def analyze_data(self, instance):
        """Analyze dataset"""
        if self.df is None:
            self.info_text.text = "Please load a dataset first"
            return
        
        try:
            analysis = analyze_dataset(self.df)
            
            analysis_text = f"""DATASET ANALYSIS
{'='*50}

Total Samples: {analysis['total_samples']}
Columns: {', '.join(analysis['columns'])}

Preprocessing Suggestions:
{', '.join(analysis.get('suggestions', ['Standard preprocessing']))}

Statistics:
  Average Length: {analysis.get('avg_text_length', 'N/A')}
  Max Length: {analysis.get('max_text_length', 'N/A')}
  Min Length: {analysis.get('min_text_length', 'N/A')}
"""
            self.info_text.text = analysis_text
        except Exception as e:
            self.info_text.text = f"Error: {str(e)}"


if __name__ == '__main__':
    NLPApp().run()