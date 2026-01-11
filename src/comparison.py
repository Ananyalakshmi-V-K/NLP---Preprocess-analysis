import os
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np
from collections import Counter

# comptible fonts 
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial Unicode MS', 'DejaVu Sans', 'Arial']
rcParams['axes.unicode_minus'] = False

#path directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

english_vocab_file = os.path.join(project_root, "outputs", "english_bow_vocab.txt")
tamil_vocab_file = os.path.join(project_root, "outputs", "regional_vocab.txt")
english_stats_file = os.path.join(project_root, "outputs", "english_stats.txt")
tamil_stats_file = os.path.join(project_root, "outputs", "tamil_stats.txt")
comparison_output = os.path.join(project_root, "outputs", "comparison_report.txt")
graphs_dir = os.path.join(project_root, "graphs")


print("\n\nCOMPARATIVE ANALYSIS: ENGLISH vs TAMIL")
print("\nSTEP 1: Word Counts at Each Preprocessing Step")
def load_stats(file_path):
    stats = {}
    try:
        with open(file_path,'r',encoding='utf-8') as f:
            lines = f.readlines()[2:]  # Skip header
            for line in lines:
                if ':' in line:
                    key, value = line.strip().split(': ')
                    stats[key] = int(value)
    except FileNotFoundError:
        print(f"Stats file not found: {file_path}")
    return stats

english_stats=load_stats(english_stats_file)
tamil_stats=load_stats(tamil_stats_file)

print(f"\n{'Step':<35} {'English':<15} {'Tamil':<15}")
print("-" * 70)

steps = [
    ('After Tokenization', 'after_tokenization'),
    ('After Stopword Removal', 'after_stopword_removal'),
    ('After Lemmatization (English only)', 'after_lemmatization'),
    ('Vocabulary Size (Unique Words)', 'vocabulary_size')
]

for display_name, key in steps:
    eng_val = english_stats.get(key, 'N/A')
    tam_val = tamil_stats.get(key, 'N/A')
    print(f"{display_name:<35} {str(eng_val):<15} {str(tam_val):<15}")

#load vocabulary
print("\nSTEP 2: Frequency Distribution Analysis")


def load_vocabulary(file_path, separator='\t'):
    vocab = Counter()
    try:
        with open(file_path,'r',encoding='utf-8') as f:
            lines = f.readlines()[1:] 
            for line in lines:
                parts = line.strip().split(separator)
                if len(parts) == 2:
                    word, freq = parts
                    vocab[word] = int(freq)
    except FileNotFoundError:
        print(f"Vocabulary file not found: {file_path}")
    return vocab

english_vocab = load_vocabulary(english_vocab_file, '\t')
tamil_vocab = load_vocabulary(tamil_vocab_file, ',')

print(f"\nEnglish Vocabulary Size: {len(english_vocab)}")
print(f"Tamil Vocabulary Size: {len(tamil_vocab)}")
print(f"Difference: {abs(len(tamil_vocab) - len(english_vocab))} words")

print("\nTOP 10 WORDS ")
print(f"\n{'ENGLISH':<35} {'TAMIL':<35}")
print("-" * 70)

eng_top10 = english_vocab.most_common(10)
tam_top10 = tamil_vocab.most_common(10)

for i in range(10):
    eng_word, eng_freq = eng_top10[i] if i < len(eng_top10) else ('', '')
    tam_word, tam_freq = tam_top10[i] if i < len(tam_top10) else ('', '')
    print(f"{eng_word:<20} ({eng_freq:>4})     {tam_word:<20} ({tam_freq:>4})")

#morphology effects analysis

print("\nSTEP 3: Morphology Effects Analysis")


eng_words = list(english_vocab.keys())
tam_words = list(tamil_vocab.keys())

eng_avg_len = sum(len(w) for w in eng_words) / len(eng_words) if eng_words else 0
tam_avg_len = sum(len(w) for w in tam_words) / len(tam_words) if tam_words else 0

print(f"\nAverage Word Length:")
print(f"  English: {eng_avg_len:.2f} characters")
print(f"  Tamil: {tam_avg_len:.2f} characters")
print(f"  Tamil words are {((tam_avg_len/eng_avg_len - 1)*100):.1f}% longer on average")



#Lexical diversity

print("\nSTEP 4: Lexical Diversity Analysis")


#TTR
eng_total = english_stats.get('after_lemmatization', 1)
tam_total = tamil_stats.get('after_stopword_removal', 1)

eng_ttr = len(english_vocab) / eng_total if eng_total > 0 else 0
tam_ttr = len(tamil_vocab) / tam_total if tam_total > 0 else 0

print(f"\nType-Token Ratio (TTR):")
print(f"  English: {eng_ttr:.4f} ({len(english_vocab)} types / {eng_total} tokens)")
print(f"  Tamil: {tam_ttr:.4f} ({len(tamil_vocab)} types / {tam_total} tokens)")
print(f"\nInterpretation:")
print(f"  Higher TTR = More diverse vocabulary")
print(f"  {'Tamil' if tam_ttr > eng_ttr else 'English'} has higher lexical diversity")

#Hapax legomena
eng_hapax = sum(1 for freq in english_vocab.values() if freq == 1)
tam_hapax = sum(1 for freq in tamil_vocab.values() if freq == 1)

eng_hapax_ratio = eng_hapax / len(english_vocab) if english_vocab else 0
tam_hapax_ratio = tam_hapax / len(tamil_vocab) if tamil_vocab else 0

print(f"\nHapax Legomena (words appearing only once):")
print(f"  English: {eng_hapax} ({eng_hapax_ratio*100:.1f}% of vocabulary)")
print(f"  Tamil: {tam_hapax} ({tam_hapax_ratio*100:.1f}% of vocabulary)")
print(f"  More hapax words suggest higher morphological productivity")



print("\nSTEP 5: Creating Comparison Graphs")


os.makedirs(graphs_dir, exist_ok=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

eng_words_top = [w for w, f in eng_top10]
eng_freqs_top = [f for w, f in eng_top10]
tam_words_top = [w for w, f in tam_top10]
tam_freqs_top = [f for w, f in tam_top10]

ax1.bar(eng_words_top, eng_freqs_top, color='lightcoral', edgecolor='darkred', alpha=0.7)
ax1.set_xlabel('English Words', fontsize=12)
ax1.set_ylabel('Frequency', fontsize=12)
ax1.set_title('Top 10 English Words', fontsize=14, fontweight='bold')
ax1.tick_params(axis='x', rotation=45)

ax2.bar(tam_words_top, tam_freqs_top, color='skyblue', edgecolor='navy', alpha=0.7)
ax2.set_xlabel('Tamil Words', fontsize=12)
ax2.set_ylabel('Frequency', fontsize=12)
ax2.set_title('Top 10 Tamil Words', fontsize=14, fontweight='bold')
ax2.tick_params(axis='x', rotation=45)

plt.tight_layout()
comparison_graph = os.path.join(graphs_dir, 'side_by_side_comparison.png')
plt.savefig(comparison_graph, dpi=300, bbox_inches='tight')
plt.close()
print(f"Created: side_by_side_comparison.png")

#2.Word counts at each step
fig, ax = plt.subplots(figsize=(12, 6))

steps_labels = ['Tokenization', 'Stopword\nRemoval', 'Lemmatization\n(English)', 'Vocabulary\nSize']
eng_values = [
    english_stats.get('after_tokenization', 0),
    english_stats.get('after_stopword_removal', 0),
    english_stats.get('after_lemmatization', 0),
    english_stats.get('vocabulary_size', 0)
]
tam_values = [
    tamil_stats.get('after_tokenization', 0),
    tamil_stats.get('after_stopword_removal', 0),
    tamil_stats.get('after_stopword_removal', 0),  # No lemmatization for Tamil
    tamil_stats.get('vocabulary_size', 0)
]

x = np.arange(len(steps_labels))
width = 0.35

ax.bar(x - width/2, eng_values, width, label='English', color='lightcoral', edgecolor='darkred', alpha=0.7)
ax.bar(x + width/2, tam_values, width, label='Tamil', color='skyblue', edgecolor='navy', alpha=0.7)

ax.set_xlabel('Preprocessing Steps', fontsize=12)
ax.set_ylabel('Word Count', fontsize=12)
ax.set_title('Word Count at Each Preprocessing Step', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(steps_labels)
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
steps_graph = os.path.join(graphs_dir, 'preprocessing_steps_comparison.png')
plt.savefig(steps_graph, dpi=300, bbox_inches='tight')
plt.close()
print(f"Created: preprocessing_steps_comparison.png")

#3.Lexical diversity
fig, ax = plt.subplots(figsize=(10, 6))

metrics = ['Type-Token\nRatio', 'Hapax\nRatio', 'Avg Word\nLength']
eng_metrics = [eng_ttr, eng_hapax_ratio, eng_avg_len/10]  # Normalize word length
tam_metrics = [tam_ttr, tam_hapax_ratio, tam_avg_len/10]

x = np.arange(len(metrics))
width = 0.35

ax.bar(x - width/2, eng_metrics, width, label='English', color='lightcoral', edgecolor='darkred', alpha=0.7)
ax.bar(x + width/2, tam_metrics, width, label='Tamil', color='skyblue', edgecolor='navy', alpha=0.7)

ax.set_xlabel('Metrics', fontsize=12)
ax.set_ylabel('Normalized Values', fontsize=12)
ax.set_title('Lexical Diversity & Morphology Metrics', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
diversity_graph = os.path.join(graphs_dir, 'lexical_diversity_comparison.png')
plt.savefig(diversity_graph, dpi=300, bbox_inches='tight')
plt.close()
print(f"Created: lexical_diversity_comparison.png")



print("\nSTEP 6: Saving Comparison Report")


with open(comparison_output, 'w', encoding='utf-8') as f:
    f.write("COMPARATIVE ANALYSIS REPORT: ENGLISH vs TAMIL\n\n")
    
    f.write("1. VOCABULARY SIZE COMPARISON\n")
    f.write("-"*40 + "\n")
    f.write(f"English: {len(english_vocab)} unique words\n")
    f.write(f"Tamil: {len(tamil_vocab)} unique words\n")
    f.write(f"Difference: {abs(len(tamil_vocab) - len(english_vocab))} words\n\n")
    
    f.write("2. WORD COUNT AT EACH STEP\n")
    f.write("-"*40 + "\n")
    for display_name, key in steps:
        eng_val = english_stats.get(key, 'N/A')
        tam_val = tamil_stats.get(key, 'N/A')
        f.write(f"{display_name}: English={eng_val}, Tamil={tam_val}\n")
    f.write("\n")
    
    f.write("3. MORPHOLOGY EFFECTS\n")
    f.write("-"*40 + "\n")
    f.write(f"Average Word Length: English={eng_avg_len:.2f}, Tamil={tam_avg_len:.2f}\n")
    f.write(f"Tamil words are {((tam_avg_len/eng_avg_len - 1)*100):.1f}% longer\n")
    f.write("Reason: Tamil is agglutinative (adds suffixes to roots)\n\n")
    
    f.write("4. LEXICAL DIVERSITY\n")
    f.write("-"*40 + "\n")
    f.write(f"Type-Token Ratio: English={eng_ttr:.4f}, Tamil={tam_ttr:.4f}\n")
    f.write(f"Hapax Legomena: English={eng_hapax} ({eng_hapax_ratio*100:.1f}%), Tamil={tam_hapax} ({tam_hapax_ratio*100:.1f}%)\n\n")
    
   

print(f"Saved: comparison_report.txt")

print("COMPARATIVE ANALYSIS COMPLETE!")

print(f"\nGenerated Files:")
print(f"  • {comparison_output}")
print(f"  • {comparison_graph}")
print(f"  • {steps_graph}")
print(f"  • {diversity_graph}")
print("\n")
