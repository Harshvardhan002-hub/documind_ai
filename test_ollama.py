
import ollama

response = ollama.chat(
    model="qwen2.5:1.5b",
    messages=[
        {
            "role": "user",
            "content": "Explain what is Data Science in simple English."
        }
    ]
)

print(response["message"]["content"])
