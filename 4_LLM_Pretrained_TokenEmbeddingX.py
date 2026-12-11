import torch 

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

# pretrained model name
model_name = "distilgpt2"

# Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load pretrained language model
model = AutoModelForCausalLM.from_pretrained(model_name)

# Input Sentence
sentence = "India is my country"

# Convert Text into PYtorch tensors
inputs = tokenizer(
    sentence,
    return_tensors = "pt"
)

# Extract token id
token_ids = inputs["input_ids"]

# Access the pretrained input embedding layer
embedding_layer = model.get_input_embeddings()

# Retrieve the embedding vectors
embeddings = embedding_layer(token_ids)

print("Input sentance :",sentence)

print("Token IDs : ")
print(token_ids)

print("Embedding Shape : ")
print(embeddings.shape)

print("First Token Embedding")
print(embeddings[0,0 : 10]) 