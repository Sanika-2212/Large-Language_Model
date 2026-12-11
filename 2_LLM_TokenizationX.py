from transformers import AutoTokenizer

# Load pretrained tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Input Sequence
sentance = "Python is easy programming language I Love it"

# Convert the sentance into tokens
tokens = tokenizer.tokenize(sentance)

token_ids = tokenizer.encode(
    sentance,
    add_special_tokens = False
)
# Convert token ids back to text
decoded = tokenizer.decode(token_ids)

print("Original Sentace = ",sentance)

print("Tokens = ",tokens)

print("Token ID's = ",token_ids)

print("Decoded Sentance = ",decoded)