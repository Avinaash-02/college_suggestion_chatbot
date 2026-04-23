from src.agent import process_conversational_query

history = [
    {"role": "user", "content": "Hi, I am Avinaash."}
]

response = process_conversational_query(history)
print("AGENT RESPONSE 1:")
print(response)

history.append({"role": "assistant", "content": response})
history.append({"role": "user", "content": "I got 10000 rank in JEE Main and want to study Computer Science."})

response2 = process_conversational_query(history)
print("\nAGENT RESPONSE 2:")
print(response2)
