from langchain.agents import create_agent



model="ollama:gemma4:26b"

response = create_agent(
      model=model,
      tools=[],
      name="Gemma4 Agent",
)
def main():
    modeloutput = response.invoke({"messages": [{"role": "user", "content": "hi"}]})
    print(modeloutput["messages"][-1].content)


if __name__ == "__main__":
    main()
