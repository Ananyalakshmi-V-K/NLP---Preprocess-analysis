import os
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter
import matplotlib.pyplot as plt

# Download required NLTK resources (run once)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)


def bag_of_words_preprocess(text):
    
    
    print("\nENGLISH TEXT PREPROCESSING (Bag-of-Words)")
    
    
    # Show sample of original text
    print(f"\nORIGINAL TEXT (sample):\n{text[:200]}...\n")
    
    # Track word counts at each step
    word_counts = {}
    
    # Step 1: Convert to lowercase
    text = text.lower()
    print("CONVERTED TO LOWERCASE:\n")
    print(f"{text[:200]}...\n")
    
    # Step 2: Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    print("REMOVED PUNCTUATION AND NUMBERS:\n")
    print(f"{text[:200]}...\n")
   
    
    # Step 3: Tokenization
    tokens = word_tokenize(text)
    word_counts['after_tokenization'] = len(tokens)
    print(f"TOKENIZED INTO {len(tokens)} WORDS")
    print(f"First 20 tokens: {tokens[:20]}\n")
    
    # Step 4: Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens_no_stop = [w for w in tokens if w not in stop_words]
    word_counts['after_stopword_removal'] = len(tokens_no_stop)
    print(f"REMOVED STOPWORDS ({len(tokens) - len(tokens_no_stop)} WORDS REMOVED)")
    print(f"First 20 tokens after stopword removal: {tokens_no_stop[:20]}\n")
    
    # Step 5: Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(w) for w in tokens_no_stop]
    word_counts['after_lemmatization'] = len(lemmatized_tokens)
    print(f"APPLIED LEMMATIZATION")
    print(f"First 20 tokens after lemmatization: {lemmatized_tokens[:20]}\n")
    
    # Step 6: Build Bag of Words vocabulary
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
    
    # Get top 10 words
    top_words = vocab.most_common(10)
    words = [w for w, f in top_words]
    freqs = [f for w, f in top_words]
    
    # Create bar chart
    plt.figure(figsize=(12, 6))
    plt.bar(words, freqs, color='lightcoral', edgecolor='darkred', alpha=0.7)
    plt.xlabel("English Words", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Top 10 Most Frequent English Words (Bag-of-Words)", 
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
    input_file = os.path.join(project_root, "data", "english", "NLPbook.txt")
    output_file = os.path.join(project_root, "outputs", "english_bow_vocab.txt")
    graph_file = os.path.join(project_root, "graphs", "english_top_words.png")
    stats_file = os.path.join(project_root, "outputs", "english_stats.txt")
    
    # Read English text file
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Preprocess and build vocabulary
    english_vocab, word_counts = bag_of_words_preprocess(text)
    
    # Save vocabulary to output file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("Word\tFrequency\n")
        for word, freq in english_vocab.most_common():
            f.write(f"{word}\t{freq}\n")
    
    print(f"\nVocabulary saved to: {output_file}")
    
    # Save word count statistics
    with open(stats_file, "w", encoding="utf-8") as f:
        f.write("English Text Statistics\n")
        f.write("-"*40 + "\n")
        for step, count in word_counts.items():
            f.write(f"{step}: {count}\n")
    
    print(f"Statistics saved to: {stats_file}")
    
    # Create and save visualization
    create_english_graph(english_vocab, graph_file)
    print(f"Graph saved to: {graph_file}")
    













# import re
# import nltk
# from nltk.corpus import stopwords
# from nltk.tokenize import word_tokenize
# from nltk.stem import WordNetLemmatizer

# # Download required resources (run once)
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('wordnet')

# file_path = "../data/english/NLPbook.txt"

# def preprocess_text(file_path, language="english"):
#     # Read text
#     with open(file_path, "r", encoding="utf-8") as file:
#         text = file.read()

#     print("\n🔹 ORIGINAL TEXT (first 300 chars):\n")
#     print(text[:300])

#     # 1️⃣ Lowercasing
#     text = text.lower()
#     print("\n🔹 AFTER LOWERCASE:\n")
#     print(text[:300])

#     # 2️⃣ Remove punctuation & numbers
#     if language == "english":
#         text = re.sub(r'[^a-z\s]', '', text)
#     else:
#         text = re.sub(r'[^\w\s]', '', text)

#     print("\n🔹 AFTER PUNCTUATION & NUMBER REMOVAL:\n")
#     print(text[:300])

#     # 3️⃣ Tokenization
#     tokens = word_tokenize(text) if language == "english" else text.split()
#     print("\n🔹 TOKENS (first 30):\n")
#     print(tokens[:30])

#     # 4️⃣ Stopword removal
#     try:
#         stop_words = set(stopwords.words(language))
#         tokens = [word for word in tokens if word not in stop_words]
#     except:
#         pass

#     print("\n🔹 AFTER STOPWORD REMOVAL (first 30):\n")
#     print(tokens[:30])

#     # 5️⃣ Lemmatization (English only)
#     if language == "english":
#         lemmatizer = WordNetLemmatizer()
#         tokens = [lemmatizer.lemmatize(word) for word in tokens]

#     print("\n🔹 AFTER LEMMATIZATION (first 30):\n")
#     print(tokens[:30])

#     print("\n✅ FINAL STATS")
#     print("Total tokens:", len(tokens))
#     print("Vocabulary size:", len(set(tokens)))

#     return tokens


# # Call the function
# tokens = preprocess_text(file_path, language="english")