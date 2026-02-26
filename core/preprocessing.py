import string
import re
import nltk
from nltk.corpus import stopwords

# Download required NLTK data
def download_nltk_resources():
    """Download required NLTK resources"""
    resources = [
        ('corpora/stopwords', 'stopwords'),
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('tokenizers/punkt', 'punkt')
    ]
    
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(resource_name, quiet=True)
            except:
                pass

download_nltk_resources()

stop_words = set(stopwords.words('english'))

def preprocess(text_series,
               lowercase=True,
               remove_punct=True,
               remove_numbers=True,
               remove_stopwords=True,
               remove_extra_whitespace=True):
    """Preprocess text data with multiple options"""

    def clean(text):
        text = str(text)

        if lowercase:
            text = text.lower()

        if remove_punct:
            text = text.translate(str.maketrans('', '', string.punctuation))

        if remove_numbers:
            text = re.sub(r'\d+', '', text)

        if remove_stopwords:
            text = " ".join([w for w in text.split() if w not in stop_words])

        if remove_extra_whitespace:
            text = ' '.join(text.split())

        return text

    # Handle both strings and pandas Series
    if isinstance(text_series, str):
        return clean(text_series)
    else:
        return text_series.apply(clean)


PREPROCESSING_OPTIONS = {
    'Lowercasing': {'key': 'lowercase'},
    'Remove Punctuation': {'key': 'remove_punct'},
    'Remove Numbers': {'key': 'remove_numbers'},
    'Remove Stopwords': {'key': 'remove_stopwords'},
    'Remove Extra Whitespace': {'key': 'remove_extra_whitespace'}
}