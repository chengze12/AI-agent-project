from langchain_ollama import ChatOllama

def main():
    llm = ChatOllama(model="llama3")

    print("🤖 AI ready (type exit to quit)")

    try:
        while True:
            user_input = input("👤 You: ")

            if user_input.lower() in ["exit", "quit"]:
                print("👋 Bye!")
                break

            resp = llm.invoke(user_input)
            print(f"🤖 AI: {resp.content}")

    except KeyboardInterrupt:
        print("\n👋 Exiting...")

if __name__ == "__main__":
    main()