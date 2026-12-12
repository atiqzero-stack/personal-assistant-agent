from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


# 1. Define the Graph State (stores conversation history)
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


# 2. Initialize ChatOpenRouter
llm = ChatOpenRouter(
    model="openai/gpt-4o-mini",
    temperature=0.7,
)


# 3. Define the single Chatbot Node
def chatbot_node(state: ChatState):
    system_prompt = SystemMessage(
        content="You are a helpful, concise conversational assistant."
    )
    messages = [system_prompt] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# 4. Build the LangGraph workflow (START -> chatbot -> END)
graph_builder = StateGraph(ChatState)
graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# 5. Add Memory and Compile
memory = MemorySaver()
chatbot = graph_builder.compile(checkpointer=memory)


# 6. Run an interactive terminal chat loop
def run_chat():
    config = {"configurable": {"thread_id": "session_1"}}
    print("Chatbot ready! Type 'quit' or 'exit' to stop.\n")

    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ["quit", "exit"]:
            break

        result = chatbot.invoke(
            {"messages": [HumanMessage(content=user_input)]}, config=config
        )

        print(f"Bot: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    run_chat()
