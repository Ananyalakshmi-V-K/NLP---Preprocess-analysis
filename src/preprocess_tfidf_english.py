import os
import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import numpy as np

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)


def preprocess_for_tfidf(text):
   

    print("ENGLISH TEXT PREPROCESSING (TF-IDF)")

    print(f"\nOriginal Text (sample):\n{text[:200]}...\n")
    
    stats = {}
    
    # Lowercase
    text = text.lower()
    print("Converted to lowercase")
    
    # Remove punctuation and numbers
    text = re.sub(r'[^a-z\s.]', '', text)
    print("Removed punctuation and numbers")
    
    # Split into sentences
    sentences = sent_tokenize(text)
    stats['num_sentences'] = len(sentences)
    print(f"Split into {len(sentences)} sentences")
    
    # Preprocess each sentence
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    processed_sentences = []
    for sent in sentences:
        tokens = word_tokenize(sent)
        # Remove stopwords
        tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
        # Lemmatize
        tokens = [lemmatizer.lemmatize(w) for w in tokens]
        if tokens:  # Only add non-empty sentences
            processed_sentences.append(' '.join(tokens))
    
    stats['processed_sentences'] = len(processed_sentences)
    print(f"Preprocessed {len(processed_sentences)} sentences")
    
    return processed_sentences, stats


def compute_tfidf(sentences):
   
    print("\nComputing TF-IDF scores...")
    
    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(sentences)
    
    feature_names = vectorizer.get_feature_names_out()
    avg_tfidf_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
    
    word_scores = dict(zip(feature_names, avg_tfidf_scores))
    
    # Sort
    sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
    
    print(f"Computed TF-IDF for {len(sorted_words)} unique words")
    
    return sorted_words, word_scores


def create_tfidf_graph(top_words, output_path):
    
    words = [w for w, s in top_words[:10]]
    scores = [s for w, s in top_words[:10]]
    
    plt.figure(figsize=(12, 6))
    plt.bar(words, scores, color='lightgreen', edgecolor='darkgreen', alpha=0.7)
    plt.xlabel("English Words", fontsize=12)
    plt.ylabel("TF-IDF Score", fontsize=12)
    plt.title("Top 10 Most Important English Words (TF-IDF)", 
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
    output_dir = os.path.join(project_root, "tf_idf", "outputs")
    graph_dir = os.path.join(project_root, "tf_idf", "graphs")
    
    output_file = os.path.join(output_dir, "english_tfidf_vocab.txt")
    graph_file = os.path.join(graph_dir, "english_tfidf_top_words.png")
    stats_file = os.path.join(output_dir, "english_tfidf_stats.txt")
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(graph_dir, exist_ok=True)
    
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read()
    
    
    sentences, stats = preprocess_for_tfidf(text)
    
    # Compute TF-IDF
    top_words, word_scores = compute_tfidf(sentences)
    
    # Display
    print(f"Vocabulary Size: {len(top_words)} unique words")
    print("-"*60)
    print("Top 10 Most Important Words (by TF-IDF):")
    for word, score in top_words[:10]:
        print(f"  {word:20} -> {score:.4f}")
    
    # Save vocabulary
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("Word\tTF-IDF Score\n")
        for word, score in top_words:
            f.write(f"{word}\t{score:.6f}\n")
    
    print(f"\nVocabulary saved to: {output_file}")
    
    # Save statistics
    with open(stats_file, "w", encoding="utf-8") as f:
        f.write("English TF-IDF Statistics\n")
        f.write("="*40 + "\n")
        f.write(f"Number of sentences: {stats['num_sentences']}\n")
        f.write(f"Processed sentences: {stats['processed_sentences']}\n")
        f.write(f"Vocabulary size: {len(top_words)}\n")
    
    print(f"Statistics saved to: {stats_file}")
    
    # Create graph
    create_tfidf_graph(top_words, graph_file)
    print(f"Graph saved to: {graph_file}")
    
