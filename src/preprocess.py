import os
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter
import matplotlib.pyplot as plt

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)


def bag_of_words_preprocess(text):
    
    
    print("\nENGLISH TEXT PREPROCESSING (Bag-of-Words)")
 
    print(f"\nORIGINAL TEXT (sample):\n{text[:200]}...\n")
    
    word_counts = {}
    
    text = text.lower()
    print("CONVERTED TO LOWERCASE:\n")
    print(f"{text[:200]}...\n")
    
    text = re.sub(r'[^a-z\s]', '', text)
    print("REMOVED PUNCTUATION AND NUMBERS:\n")
    print(f"{text[:200]}...\n")
   
    tokens = word_tokenize(text)
    word_counts['after_tokenization'] = len(tokens)
    print(f"TOKENIZED INTO {len(tokens)} WORDS")
    print(f"First 20 tokens: {tokens[:20]}\n")
    
    stop_words = set(stopwords.words('english'))
    tokens_no_stop = [w for w in tokens if w not in stop_words]
    word_counts['after_stopword_removal'] = len(tokens_no_stop)
    print(f"REMOVED STOPWORDS ({len(tokens) - len(tokens_no_stop)} WORDS REMOVED)")
    print(f"First 20 tokens after stopword removal: {tokens_no_stop[:20]}\n")
    
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(w) for w in tokens_no_stop]
    word_counts['after_lemmatization'] = len(lemmatized_tokens)
    print(f"APPLIED LEMMATIZATION")
    print(f"First 20 tokens after lemmatization: {lemmatized_tokens[:20]}\n")
    
    vocab = Counter(lemmatized_tokens)
    word_counts['vocabulary_size'] = len(vocab)
    
    print("-"*60)
    print(f"VOCABULARY SIZE: {len(vocab)} UNIQUE WORDS")
    print("-"*60)
    print("\nTOP 10 MOST FREQUENT WORDS:")
    for word, freq in vocab.most_common(10):
        print(f"  {word:20} -> {freq:4} times")
    
    return vocab, word_counts


def create_english_graph(vocab, output_path):
    
    top_words = vocab.most_common(10)
    words = [w for w, f in top_words]
    freqs = [f for w, f in top_words]
    
    plt.figure(figsize=(12, 6))
    plt.bar(words, freqs, color='lightcoral', edgecolor='darkred', alpha=0.7)
    plt.xlabel("English Words", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Top 10 Most Frequent English Words (Bag-of-Words)", 
              fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()



if __name__ == "__main__":
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    input_file = os.path.join(project_root, "data", "english", "NLPbook.txt")
    output_file = os.path.join(project_root, "outputs", "english_bow_vocab.txt")
    graph_file = os.path.join(project_root, "graphs", "english_top_words.png")
    stats_file = os.path.join(project_root, "outputs", "english_stats.txt")
    
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read()
    
    english_vocab, word_counts = bag_of_words_preprocess(text)
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("Word\tFrequency\n")
        for word, freq in english_vocab.most_common():
            f.write(f"{word}\t{freq}\n")
    
    print(f"\nVocabulary saved to: {output_file}")
    
    with open(stats_file, "w", encoding="utf-8") as f:
        f.write("English Text Statistics\n")
        f.write("-"*40 + "\n")
        for step, count in word_counts.items():
            f.write(f"{step}: {count}\n")
    
    print(f"Statistics saved to: {stats_file}")
    
    create_english_graph(english_vocab, graph_file)
    print(f"Graph saved to: {graph_file}")
    













