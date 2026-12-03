import torch
from collections import Counter

# Step 1: Create empty lexicon
examples = []

# Step 2: Training data (pronoun, form, stem, suffix)
# stem and suffix are NOT used for training, only for evaluation
examples.extend([
    ("ich", "gehe",   "geh",  "e"),
    ("du",  "gehst",  "geh",  "st"),
    ("ich", "denke",  "denk", "e"),
    ("du",  "denkst", "denk", "st"),
])

# Step 3: Verb seen only with "ich" (generalisation test later)
examples.append(("ich", "wuge", "wug", "e"))
print(examples)

# Step 4: Count examples
print("Number of examples:", len(examples))

# Step 5: Train BPE on the surface forms only (with word-end marker)
forms = [form for _, form, _, _ in examples]
bpe_words = [list(f) + ["</w>"] for f in forms]

def count_pairs(words):
    pairs = Counter()
    for w in words:
        for a, b in zip(w, w[1:]):
            pairs[(a, b)] += 1
    return pairs

def merge_pair(words, pair):
    merged = []
    for w in words:
        new, i = [], 0
        while i < len(w):
            if i < len(w) - 1 and (w[i], w[i + 1]) == pair:
                new.append(w[i] + w[i + 1])
                i += 2
            else:
                new.append(w[i])
                i += 1
        merged.append(new)
    return merged

NUM_MERGES = 6          # hyperparameter
merges = []
for _ in range(NUM_MERGES):
    pairs = count_pairs(bpe_words)
    if not pairs:
        break
    best = pairs.most_common(1)[0][0]
    merges.append(best)
    bpe_words = merge_pair(bpe_words, best)
print("Merges:", merges)

def bpe_tokenize(form):
    w = list(form) + ["</w>"]
    for pair in merges:             # in the order they were learned
        w = merge_pair([w], pair)[0]
    return w

# Step 6: Tokenize all training examples: pronoun + BPE tokens
tokens = [[pronoun] + bpe_tokenize(form) for pronoun, form, _, _ in examples]
for t in tokens:
    print(t)

# Step 7: Check whether BPE found the morpheme boundary (uses stem/suffix)
def boundary_respected(form, stem):
    pos = 0
    for tok in bpe_tokenize(form):
        pos += len(tok.replace("</w>", ""))
        if pos == len(stem):
            return True
    return False

for pronoun, form, stem, suffix in examples:
    print(form, bpe_tokenize(form), "| boundary at stem/suffix:", boundary_respected(form, stem))

# Step 8: Vocabulary = pronouns + characters + all merge results
# (built from all possible tokens, so test forms like "wugst" never hit an unknown token)
pronouns = {p for p, _, _, _ in examples}
characters = {c for f in forms + ["wugst"] for c in f}
merged_tokens = {a + b for a, b in merges}
vocabulary = sorted(pronouns | characters | merged_tokens | {"</w>"})
print(vocabulary)

# Step 9: Token to ID
word_to_number = {w: i for i, w in enumerate(vocabulary)}
number_to_word = {i: w for w, i in word_to_number.items()}
print(word_to_number)

# Step 10: Encode training examples as tensors
torch.manual_seed(42)
tensors = [torch.tensor([word_to_number[t] for t in seq]) for seq in tokens]
print(tensors)

# Step 11: Model: embeddings + positions + masked self-attention + prediction
class Learner(torch.nn.Module):
    def __init__(self, vocab_size, dim=16, max_len=12):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, dim)
        self.position_embedding = torch.nn.Embedding(max_len, dim)
        self.attention = torch.nn.MultiheadAttention(dim, num_heads=1, batch_first=True)
        self.prediction = torch.nn.Linear(dim, vocab_size)

    def forward(self, ids):
        n = len(ids)
        x = self.embedding(ids) + self.position_embedding(torch.arange(n))
        x = x.unsqueeze(0)
        # mask for any length: True = position may NOT look at the future
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        out, weights = self.attention(x, x, x, attn_mask=mask)
        return self.prediction(x + out)[0]      # shape (n, vocab): one prediction per position

model = Learner(len(vocabulary))

# Step 12: Scoring function: probability of a whole form given the pronoun
def form_probability(pronoun, form):
    ids = torch.tensor([word_to_number[pronoun]] + [word_to_number[t] for t in bpe_tokenize(form)])
    with torch.no_grad():
        log_probs = torch.log_softmax(model(ids[:-1]), dim=1)
        total = sum(log_probs[i, ids[i + 1]] for i in range(len(ids) - 1))
    return torch.exp(total).item()

def wug_report(label=""):
    p_st_du  = form_probability("du",  "wugst")
    p_e_du   = form_probability("du",  "wuge")
    p_st_ich = form_probability("ich", "wugst")
    p_e_ich  = form_probability("ich", "wuge")
    print(label,
          "| du:  P(wugst)=%.4f P(wuge)=%.4f" % (p_st_du, p_e_du),
          "| ich: P(wugst)=%.4f P(wuge)=%.4f" % (p_st_ich, p_e_ich))

# Step 13: Training: predict the next token at every position
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = torch.nn.CrossEntropyLoss()

print("\n--- Starting Training ---")
wug_report("Before training")
for epoch in range(300):
    total_loss = 0
    for seq in tensors:
        optimizer.zero_grad()
        scores = model(seq[:-1])
        loss = loss_fn(scores, seq[1:])
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 50 == 0:
        print("Epoch:", epoch + 1, "Average loss:", round(total_loss / len(tensors), 4))
        wug_report("  wug")

# Step 14: Generalisation test ("du wug" -> expected: wugst > wuge)
print("\n--- Testing Generalisation (du wug) ---")
p_st = form_probability("du", "wugst")
p_e  = form_probability("du", "wuge")
print("P(wugst):", p_st, "P(wuge):", p_e)
print("Relative preference for -st: %.3f" % (p_st / (p_st + p_e)))

# Step 15: Control test ("ich wug" -> expected: wuge > wugst)
print("\n--- Final Control Test (ich wug) ---")
p_st = form_probability("ich", "wugst")
p_e  = form_probability("ich", "wuge")
print("P(wugst):", p_st, "P(wuge):", p_e)
print("Relative preference for -e: %.3f" % (p_e / (p_st + p_e)))