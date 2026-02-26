import random
import string
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize, sent_tokenize
import nlpaug.augmenter.word as naw
import nlpaug.augmenter.sentence as nas

# Download required NLTK data
def download_nltk_resources():
    """Download all required NLTK resources"""
    resources = [
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('tokenizers/punkt', 'punkt'),
        ('corpora/wordnet', 'wordnet'),
        ('corpora/stopwords', 'stopwords'),
        ('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger')
    ]
    
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(resource_name, quiet=True)
            except:
                pass

# Download resources on module import
download_nltk_resources()

def synonym_replacement(text_series, num_replacements=2):
    """Replace random synonyms in the text"""
    def replace_synonyms(text):
        words = word_tokenize(str(text).lower())
        new_words = words.copy()
        
        random_word_list = list(set([word for word in words if word.isalpha()]))
        random.shuffle(random_word_list)
        
        num_replaced = 0
        for random_word in random_word_list:
            synonyms = get_synonyms(random_word)
            if len(synonyms) > 0:
                synonym = random.choice(list(synonyms))
                new_words = [synonym if word == random_word else word for word in new_words]
                num_replaced += 1
            if num_replaced >= num_replacements:
                break
        
        return ' '.join(new_words)
    
    return text_series.apply(replace_synonyms)


def get_synonyms(word):
    """Get synonyms for a word using WordNet"""
    try:
        synonyms = set()
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonyms.add(lemma.name().replace('_', ' '))
        return synonyms
    except:
        return set()


def random_insertion(text_series, num_new_words=2):
    """Randomly insert synonyms at random locations"""
    def insert_words(text):
        try:
            words = word_tokenize(str(text).lower())
            new_words = words.copy()
            
            for _ in range(num_new_words):
                add_word(new_words)
            
            return ' '.join(new_words)
        except Exception as e:
            # If tokenization fails, return original text
            return str(text)
    
    return text_series.apply(insert_words)


def add_word(new_words):
    """Add a random synonym at a random location"""
    synonyms = []
    counter = 0
    
    while len(synonyms) < 1 and counter < 10:
        if len(new_words) == 0:
            return
        random_word = new_words[random.randint(0, len(new_words) - 1)]
        synonyms = list(get_synonyms(random_word))
        counter += 1
    
    if len(synonyms) > 0:
        random_synonym = synonyms[0]
        random_idx = random.randint(0, len(new_words) - 1)
        new_words.insert(random_idx, random_synonym)


def random_swap(text_series, num_swaps=2):
    """Randomly swap words in the text"""
    def swap_words(text):
        try:
            words = word_tokenize(str(text).lower())
            new_words = words.copy()
            
            for _ in range(num_swaps):
                if len(new_words) >= 2:
                    idx1 = random.randint(0, len(new_words) - 1)
                    idx2 = random.randint(0, len(new_words) - 1)
                    new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
            
            return ' '.join(new_words)
        except Exception:
            return str(text)
    
    return text_series.apply(swap_words)


def random_deletion(text_series, p=0.1):
    """Randomly delete words with probability p"""
    def delete_words(text):
        try:
            words = word_tokenize(str(text).lower())
            
            if len(words) == 1:
                return words[0]
            
            new_words = []
            for word in words:
                r = random.uniform(0, 1)
                if r > p:
                    new_words.append(word)
            
            if len(new_words) == 0:
                return random.choice(words)
            
            return ' '.join(new_words)
        except Exception:
            return str(text)
    
    return text_series.apply(delete_words)


def back_translation(text_series, intermediate_lang='de'):
    """Back translation: translate to another language and back to English"""
    try:
        from google_trans_new import google_translator
        translator = google_translator()
        
        def translate_back(text):
            try:
                # Translate to intermediate language
                translated = translator.translate(str(text), lang_src='en', lang_tgt=intermediate_lang)
                # Translate back to English
                back_translated = translator.translate(translated, lang_src=intermediate_lang, lang_tgt='en')
                return back_translated
            except:
                return text
        
        return text_series.apply(translate_back)
    except:
        # Fallback if translation library not available
        return text_series


def paraphrasing(text_series):
    """Generate paraphrases using textaugment principles"""
    def paraphrase(text):
        try:
            aug = naw.SynonymAug(aug_src='wordnet')
            return aug.augment(str(text))
        except:
            return text
    
    return text_series.apply(paraphrase)


def sentence_shuffling(text_series):
    """Shuffle the order of sentences in the text"""
    def shuffle_sentences(text):
        try:
            sentences = sent_tokenize(str(text))
            random.shuffle(sentences)
            return ' '.join(sentences)
        except Exception:
            return str(text)
    
    return text_series.apply(shuffle_sentences)


def sentence_cropping_truncation(text_series, max_length=100):
    """Crop or truncate sentences to max length"""
    def crop_text(text):
        text = str(text)
        if len(text) > max_length:
            return text[:max_length].rsplit(' ', 1)[0] + '...'
        return text
    
    return text_series.apply(crop_text)


def noise_injection(text_series, noise_level=0.1):
    """Inject random noise (character corruption) into text"""
    def add_noise(text):
        text = str(text)
        text_list = list(text)
        num_chars = max(1, int(len(text_list) * noise_level))
        
        for _ in range(num_chars):
            if len(text_list) > 0:
                random_idx = random.randint(0, len(text_list) - 1)
                text_list[random_idx] = random.choice(string.ascii_lowercase + ' ')
        
        return ''.join(text_list)
    
    return text_series.apply(add_noise)


def extra_whitespace(text_series):
    """Remove extra whitespace"""
    def clean_whitespace(text):
        text = str(text)
        text = ' '.join(text.split())
        return text
    
    return text_series.apply(clean_whitespace)


# Augmentation techniques mapping
AUGMENTATION_TECHNIQUES = {
    'Synonym Replacement': synonym_replacement,
    'Random Insertion': random_insertion,
    'Random Swap': random_swap,
    'Random Deletion': random_deletion,
    'Back Translation': back_translation,
    'Paraphrasing': paraphrasing,
    'Sentence Shuffling': sentence_shuffling,
    'Sentence Cropping': sentence_cropping_truncation,
    'Noise Injection': noise_injection
}
