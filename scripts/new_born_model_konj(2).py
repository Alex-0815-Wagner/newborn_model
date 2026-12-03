# This script introduces a minimal attention-based neural language learner trained on an artificial language
# with singular and plural number particles.
# The experiment investigates whether the learner can generalise a distributional regularity to a noun-number
# combination absent from its training data.

import torch


# Step 1: Create empty lexicon 
examples = []

# Step 2: Add examples of artificial language to the training data (pronoun, word, stem, suffix)
examples.extend([("ich", "gehe", "geh", "e") ("du", "gehst", "geh", "st"), ("ich")"ich denke", "du denkst"])
print(examples)

# Step 3: Add an example containing a new noun (singular only) to test generalisation later
examples.append("ich wuge")
print(examples)

# Step 4: Count examples in the training data
print("Number of examples:", len(examples))

# Step 5: Split one example into individual words (tokens)
print("Example 1 tokens:", examples[1].split())
new_lexicon = [list(sentence) for sentence in examples]
print("New_lexicon:", new_lexicon)


# Step 6: Tokenize all training examples and display the result
for sentence in new_lexicon:
    print(sentence.split())

# Step 7: Store the tokenized examples
tokens = []
for sentence in examples:
    tokens.append(sentence.split())
print(tokens)

# Step 8: Collect all tokens into a single list (words)
words = []
for sentence in tokens:
    words.extend(sentence)
print(words)

# Step 9: Create our vocabulary (unique tokens)
vocabulary = set(words)
print(vocabulary)
vocabulary = sorted(vocabulary)
print(vocabulary)

# Step 10: Assign a unique numerical ID to each token
for number, word in enumerate(vocabulary):
    print(number, word)

word_to_number = {}
for number, word in enumerate(vocabulary):
    word_to_number[word] = number
print(word_to_number)

# Step 11: Encode our training examples as sequences of token IDs
numbers = []
for word in tokens[0]:
    numbers.append(word_to_number[word])
print(numbers)

numerical_examples = []
for sentence in tokens:
    numbers = []
    for word in sentence:
        numbers.append(word_to_number[word])
    numerical_examples.append(numbers)
print(numerical_examples)

# Step 12: Import PyTorch and convert numerical examples into tensors
torch.manual_seed(42)

first_sentence = torch.tensor(numerical_examples[0])
print(first_sentence)

tensors = []
for numbers in numerical_examples:
    tensors.append(torch.tensor(numbers))
print(tensors)

# Step 13: Create word embeddings (4 embedding dimensions per token)
embedding = torch.nn.Embedding(len(vocabulary), 4)
print(embedding(tensors[0]))
print(embedding(tensors[0]).shape)

# Step 14: Represent word order using positional embeddings
positions = torch.arange(3)
print(positions)

position_embedding = torch.nn.Embedding(3, 4)
print(position_embedding(positions))

combined = embedding(tensors[0]) + position_embedding(positions)
print(combined.shape)

# Step 15: Prepare input for attention
input_batch = combined.unsqueeze(0)
print(input_batch.shape)

# Step 16: Add self-attention mechanism and mask (preventing access to future tokens)
attention = torch.nn.MultiheadAttention(embed_dim=4, num_heads=1, batch_first=True)

mask = torch.tensor([
    [False, True, True],
    [False, False, True],
    [False, False, False]
])
print(mask)

output, weights = attention(
    input_batch,
    input_batch,
    input_batch,
    attn_mask=mask
)
print(output.shape)
print(weights)

# Step 17: Use attention to predict the next word
prediction = torch.nn.Linear(4, len(vocabulary))
scores = prediction(output)
print(scores.shape)

print(scores[0, 1, word_to_number["e"]])
print(scores[0, 1, word_to_number["st"]])

probabilities = torch.softmax(scores[0, 1], dim=0)
print(probabilities[word_to_number["e"]])
print(probabilities[word_to_number["st"]])

# Step 18: Calculate the model's prediction error (loss)
correct_word = word_to_number["e"]
loss = -torch.log(probabilities[correct_word])
print("Initial loss:", loss.item())

loss.backward()  # backpropagation

parameters = list(embedding.parameters())
parameters += list(position_embedding.parameters())
parameters += list(attention.parameters())
parameters += list(prediction.parameters())

optimizer = torch.optim.SGD(parameters, lr=0.1)
optimizer.step()

combined = embedding(tensors[0]) + position_embedding(positions)
input_batch = combined.unsqueeze(0)
output, weights = attention(input_batch, input_batch, input_batch, attn_mask=mask)
scores = prediction(output)

probabilities = torch.softmax(scores[0, 1], dim=0)
print("Updated P(pa):", probabilities[word_to_number["e"]].item())

new_loss = -torch.log(probabilities[word_to_number["e"]])
print("New loss:", new_loss.item())

# Step 19: Prepare all examples for training
for sentence in tensors:
    print(sentence[:2], "->", sentence[2])

for sentence in tensors:
    input_words = sentence[:2]
    combined = embedding(input_words) + position_embedding(positions[:2])
    print(combined.shape)

mask_2 = torch.tensor([
    [False, True],
    [False, False]
])
print(mask_2.shape)

for sentence in tensors:
    input_words = sentence[:2]
    combined = embedding(input_words) + position_embedding(positions[:2])
    input_batch = combined.unsqueeze(0)
    output, weights = attention(input_batch, input_batch, input_batch, attn_mask=mask_2)
    scores = prediction(output)
    print(scores[0, 1].shape)

# Step 20: Training the learner
print(scores[0, 1, word_to_number["e"]])
print(scores[0, 1, word_to_number["st"]])

for sentence in tensors:
    input_words = sentence[:2]
    combined = embedding(input_words) + position_embedding(positions[:2])
    input_batch = combined.unsqueeze(0)
    output, weights = attention(input_batch, input_batch, input_batch, attn_mask=mask_2)
    scores = prediction(output)
    print(scores[0, 1].shape)

    probabilities = torch.softmax(scores[0, 1], dim=0)
    loss = -torch.log(probabilities[sentence[2]])
    print(loss.item())

print("\n--- Starting Training ---")
for epoch in range(10):
    total_loss = 0

    for sentence in tensors:
        optimizer.zero_grad()

        input_words = sentence[:2]
        combined = embedding(input_words) + position_embedding(positions[:2])
        input_batch = combined.unsqueeze(0)
        output, weights = attention(input_batch, input_batch, input_batch, attn_mask=mask_2)
        scores = prediction(output)

        probabilities = torch.softmax(scores[0, 1], dim=0)
        loss = -torch.log(probabilities[sentence[2]])

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print("Epoch:", epoch + 1, "Average loss:", total_loss / len(tensors))

# Step 21: Testing generalisation ("du wug" -> expected: "st")
print("\n--- Testing Generalisation (du wug) ---")
test_words = torch.tensor([word_to_number["du"], word_to_number["wug"]])
print(test_words)

combined = embedding(test_words) + position_embedding(positions[:2])
input_batch = combined.unsqueeze(0)
print(input_batch.shape)

output, weights = attention(input_batch, input_batch, input_batch, attn_mask=mask_2)
scores = prediction(output)
print(scores.shape)

probabilities = torch.softmax(scores[0, 1], dim=0)
print("P(e):", probabilities[word_to_number["e"]].item())
print("P(st):", probabilities[word_to_number["st"]].item())

# Step 22: Final control test ("ich wug" -> expected: "e")
print("\n--- Final Control Test (ich wug) ---")
test_words = torch.tensor([word_to_number["ich"], word_to_number["wug"]])

combined = embedding(test_words) + position_embedding(positions[:2])
input_batch = combined.unsqueeze(0)

output, weights = attention(input_batch, input_batch, input_batch, attn_mask=mask_2)
scores = prediction(output)

probabilities = torch.softmax(scores[0, 1], dim=0)
print("P(e):", probabilities[word_to_number["e"]].item())
print("P(st):", probabilities[word_to_number["st"]].item())
