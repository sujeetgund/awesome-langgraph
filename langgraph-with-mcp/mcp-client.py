from langchain.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import BaseMessage, add_messages

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langchain.tools import tool

from typing import Annotated, List, TypedDict, Literal
import asyncio


# ========= Load Environment Variables ========
from  dotenv import load_dotenv
load_dotenv()


# ======== Manual Tools ========
@tool
def calculate_gpa(grades: List[Literal['S', 'A', 'B', 'C', 'D', 'F']]) -> float:
    """Calculate the GPA based on the provided grades."""
    grade_points = {'S': 10.0, 'A': 9.0, 'B': 8.0, 'C': 7.0, 'D': 6.0, 'F': 0.0}
    total_points = sum(grade_points.get(grade.upper(), 0) for grade in grades)
    return total_points / len(grades) if grades else 0.0

@tool
def next_class(course: str) -> str:
    """Return the next class schedule for the given course."""
    course = course.strip().lower()
    schedules = {
        'math': 'Monday 10 AM',
        'science': 'Tuesday 2 PM',
        'history': 'Wednesday 11 AM',
        'literature': 'Thursday 1 PM'
    }
    return schedules.get(course, "No schedule found for this course.")

manual_tools = [calculate_gpa, next_class]


# ======== Configure LLM ========
llm = ChatGroq(model="openai/gpt-oss-120b")


# ======== Configure MCP Servers ========
client = MultiServerMCPClient({
        "my-mcp-server": {
            "transport": "http",
            "url": "http://localhost:8000/mcp",
        },
    })


# ======== Define State ========
class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


# ======== Build Graph ========
async def build_graph():
    # Fetch tools from MCP server
    mcp_tools = await client.get_tools()
    all_tools = manual_tools + mcp_tools
    
    print("Tools available to the agent:")
    for tool in all_tools:
        print(f" - {tool.name}")
    
    # Bind tools to the LLM
    llm_with_tools = llm.bind_tools(all_tools)
    
    # Nodes
    async def agent_node(state: ChatState) -> str:
        messages = state['messages']
        response = await llm_with_tools.ainvoke(messages)
        return {'messages': response}
    
    tools_node = ToolNode(all_tools)
    
    # Graph
    graph = StateGraph(ChatState)
    
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    
    graph.add_edge(START, "agent")
    graph.add_conditional_edges('agent', tools_condition, {
        "tools": "tools",
        "__end__": END
    })
    graph.add_edge("tools", "agent")
    
    return graph.compile()


async def main():
    print("Starting LangGraph MCP Client...\n")
    
    # Build the graph
    workflow = await build_graph()
    
    print()
    
    # Initialize conversation
    messages = []
    
    while True:
        # Get user input
        user_input = input("You: ")
        
        # Exit condition
        if user_input.lower() in ["exit", "quit"]:
            print("Bot: Goodbye!")
            break
        
        # Add user message to state
        messages.append(HumanMessage(content=user_input))
        
        # Invoke the workflow
        final_state = await workflow.ainvoke({'messages': messages})
        
        # Update messages with the bot's response
        bot_response = final_state['messages'][-1]
        messages.append(bot_response)
        
        # Print the bot's response
        print(f"Bot: {bot_response.content}")

if __name__ == "__main__":
    asyncio.run(main())