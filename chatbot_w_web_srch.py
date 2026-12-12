from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


# 1. Define the Graph State (stores conversation history)
class ChatState(TypedDict):
    # This reducer appends new turns to the existing conversation history.
    messages: Annotated[list, add_messages]


# 2. Initialize the OpenAI chat model
# The Responses API enables OpenAI's hosted web search; responses/v1 retains citation annotations.
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    use_responses_api=True,
    output_version="responses/v1",
)
# This is a server-side OpenAI tool, so LangGraph does not need a separate search node.
llm_with_search = llm.bind_tools([{"type": "web_search"}])


# 3. Define the single Chatbot Node
def chatbot_node(state: ChatState):
    system_prompt = SystemMessage(
        content=(
            "You are a helpful, concise conversational assistant. "
            "For current or time-sensitive questions, search the web and cite sources."
        )
    )
    # Pass prior turns along so the model can answer with conversational context.
    messages = [system_prompt] + state["messages"]
    response = llm_with_search.invoke(messages)
    return {"messages": [response]}


# 4. Build the LangGraph workflow (START -> chatbot -> END)
graph_builder = StateGraph(ChatState)
graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# 5. Add Memory and Compile
# MemorySaver keeps checkpoints in process memory; a thread ID selects a conversation.
memory = MemorySaver()
chatbot = graph_builder.compile(checkpointer=memory)


# 6. Run an interactive terminal chat loop
def run_chat():
    # Reusing this ID preserves this chat's history between loop iterations.
    config = {"configurable": {"thread_id": "session_1"}}
    print("Chatbot ready! Type 'quit' or 'exit' to stop.\n")

    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ["quit", "exit"]:
            break

        result = chatbot.invoke(
            {"messages": [HumanMessage(content=user_input)]}, config=config
        )

        response = result["messages"][-1]
        print(f"Bot: {response.text}\n")

        # Responses API citations are attached as annotations to text content blocks.
        if isinstance(response.content, list):
            for block in response.content:
                if not isinstance(block, dict):
                    continue
                annotations = block.get("annotations", [])
                if not isinstance(annotations, list):
                    continue
                for annotation in annotations:
                    if (
                        isinstance(annotation, dict)
                        and annotation.get("type") == "url_citation"
                    ):
                        title = annotation.get("title", "Source")
                        url = annotation.get("url")
                        if isinstance(url, str):
                            print(f"  {title}: {url}")


if __name__ == "__main__":
    run_chat()
