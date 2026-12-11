from ollama import chat

# Select the local LLM
Model = "llama3.2:1b"

# define prompts
prompts = [
    "Explain recursion",
    "Explain recursion in python in 3 simple points",
    """You are an experienced python teacher
        Explain recursion for beginner
        Give one simple example""",
    """Convert programmimg language to uppercase.
    Example 1:
    Input : Python
    Output : PYTHON

    Example 2:
    Input : Java
    Output : JAVA

    Input : javascript
    Output : """
]

# Execute every prompt 
for index, prompt in enumerate(prompts, start = 1):
    print("-"*30)
    print("Prompt number : ", index)
    print("Input prompt : ", prompt)

    response = chat(
        model = Model,
        messages = [
            {
                "role" : "user",
                "content" : prompt
            }
        ]
    )

    print("\nResponse from LLM is: ")
    print(response.message.content)