import os
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Download required NLTK resources
nltk.download('stopwords', quiet=True)


def bag_of_words_preprocess_tamil(text):
    
    print("\n")
    print("TAMIL TEXT PREPROCESSING (Bag-of-Words)")

    print(f"\nOriginal Text (sample):\n{text[:200]}...\n")

    word_counts = {}
    
    # Step 1:lowercase
    text = text.lower()
    print("\nCONVERTED TO LOWERCASE:")
    print(f"{text[:200]}...\n")
    
    # Step 2: Remove punctuation and numbers (keep only Tamil Unicode characters)
    text = re.sub(r"[^\u0B80-\u0BFF\s]", "", text)
    print("\nREMOVED PUNCTUATION AND NUMBERS:")
    print(f"{text[:200]}...\n")
    
    # Step 3: Tokenization
    tokens = text.split()
    word_counts['after_tokenization'] = len(tokens)
    print(f"\nTOKENIZED INTO {len(tokens)} WORDS")
    print(f"First 20 tokens: {tokens[:20]}\n")
    
    # Step 4: Remove stopwords (if available)
    try:
        tamil_stopwords = set(stopwords.words('tamil'))
        filtered_tokens = [w for w in tokens if w not in tamil_stopwords]
        word_counts['after_stopword_removal'] = len(filtered_tokens)
        print(f"\nREMOVED STOPWORDS ({len(tokens) - len(filtered_tokens)} WORDS REMOVED)")
    except:
        # If Tamil stopwords not available, skip stopword removal
        filtered_tokens = tokens
        word_counts['after_stopword_removal'] = len(filtered_tokens)
        print("TAMIL STOPWORDS NOT AVAILABLE IN NLTK, SKIPPING STOPWORD REMOVAL")
    
    print(f"\nFirst 20 tokens after stopword removal: {filtered_tokens[:20]}\n")
    
    # Step 5: Build Bag of Words vocabulary
    vocab = Counter(filtered_tokens)
    word_counts['vocabulary_size'] = len(vocab)
    
  
    print(f"VOCABULARY SIZE: {len(vocab)} UNIQUE WORDS")
    print("-"*60)
    print("\nTOP 10 MOST FREQUENT TAMIL WORDS:")
    for word, freq in vocab.most_common(10):
        print(f"  {word:20} -> {freq:4} times")
    
    return vocab, word_counts


def create_tamil_graph(vocab, output_path):
    
    # Configure Tamil-compatible fonts for macOS
    rcParams['font.family'] = 'sans-serif'
    rcParams['font.sans-serif'] = ['Arial Unicode MS', 'DejaVu Sans', 'Arial']
    rcParams['axes.unicode_minus'] = False
    
    # Get top 10 words
    top_words = vocab.most_common(10)
    words = [w for w, f in top_words]
    freqs = [f for w, f in top_words]
    
    # Create bar chart
    plt.figure(figsize=(12, 6))
    plt.bar(words, freqs, color='skyblue', edgecolor='navy', alpha=0.7)
    plt.xlabel("Tamil Words", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Top 10 Most Frequent Tamil Words (Bag-of-Words)", 
              fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.tight_layout()
    
    # Save graph
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    
    # Get absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # Build file paths
    input_file = os.path.join(project_root, "data", "regional", "NLPbookTamil.txt")
    output_file = os.path.join(project_root, "outputs", "regional_vocab.txt")
    graph_file = os.path.join(project_root, "graphs", "tamil_top_words.png")
    stats_file = os.path.join(project_root, "outputs", "tamil_stats.txt")
    
    # Read Tamil text file
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Preprocess and build vocabulary
    tamil_vocab, word_counts = bag_of_words_preprocess_tamil(text)
    
    # Save vocabulary to output file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("Word,Frequency\n")
        for word, freq in tamil_vocab.most_common():
            f.write(f"{word},{freq}\n")
    
    print(f"\nVocabulary saved to: {output_file}")
    
    # Save word count statistics
    with open(stats_file, "w", encoding="utf-8") as f:
        f.write("Tamil Text Statistics\n")
        f.write("="*40 + "\n")
        for step, count in word_counts.items():
            f.write(f"{step}: {count}\n")
    
    print(f"Statistics saved to: {stats_file}")
    
    # Create and save visualization
    create_tamil_graph(tamil_vocab, graph_file)
    print(f"Graph saved to: {graph_file}")
   



