import os
import asyncio
from datetime import datetime
from typing import List, Annotated, Optional
from typing_extensions import TypedDict, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, BaseMessage, filter_messages
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command

#  SETUP & UTILITY FUNCTIONS

def get_today_str() -> str:
    """Get current date in a universally safe format (Windows/Mac/Linux)."""
    return datetime.now().strftime("%a %b %d, %Y")

def get_notes_from_tool_calls(messages: List[BaseMessage]) -> List[str]:
    """Extract research notes from ToolMessage objects in supervisor message history."""
    return [tool_msg.content for tool_msg in filter_messages(messages, include_types="tool")]

# Initialize Groq Models
supervisor_model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)
sub_agent_model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)
compress_model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)


#  SUB-AGENT SIMULATION & CUSTOM TOOLS

async def simulate_sub_agent_research(topic: str) -> dict:
    """Simulates an autonomous sub-agent conducting deep research on a delegated sub-topic."""
    print(f"[Sub-Agent Spawned] Investigating delegated sub-topic: '{topic}'...")
    await asyncio.sleep(1.5)  # Simulate parallel web searching and data gathering
    
    prompt = f"""You are an autonomous sub-agent researcher. Provide a detailed, highly structured summary of key facts, trends, and data regarding this specific sub-topic: '{topic}'. Do NOT use any emojis or symbols."""
    response = await sub_agent_model.ainvoke([HumanMessage(content=prompt)])
    
    return {
        "compressed_research": str(response.content),
        "raw_notes": [f"Sub-agent notes on {topic}: Successfully gathered data."]
    }

@tool
def ConductResearch(research_topic: str) -> str:
    """Delegate a specific research sub-topic to an autonomous sub-agent researcher. 
    Can be called multiple times in parallel for different sub-topics."""
    return f"Delegating research topic: {research_topic}"

@tool
def ResearchComplete(final_summary: str) -> str:
    """Call this tool when all delegated sub-topics have been investigated and sufficient data is gathered to answer the original brief."""
    return f"Research complete. Summary: {final_summary}"

@tool
def think_tool(reflection: str) -> str:
    """A tool for internal strategic reflection and planning next delegation steps."""
    return f"Reflection noted: {reflection}. Proceeding."

supervisor_tools = [ConductResearch, ResearchComplete, think_tool]
supervisor_tools_by_name = {t.name: t for t in supervisor_tools}
supervisor_model_with_tools = supervisor_model.bind_tools(supervisor_tools)


#  STATE SCHEMAS & PROMPTS

class SupervisorState(TypedDict):
    """The working state of the Multi-Agent Supervisor."""
    supervisor_messages: Annotated[List[BaseMessage], add_messages]
    research_brief: str
    research_iterations: int
    notes: Optional[List[str]]
    raw_notes: Optional[List[str]]

max_researcher_iterations = 6
max_concurrent_researchers = 3

LEAD_RESEARCHER_PROMPT = """You are a Lead Research Supervisor coordinating a team of specialized sub-agents.
Current Date: {date}
Max Concurrent Sub-Agents: {max_concurrent_research_units}
Max Iterations: {max_researcher_iterations}

Your job is to analyze the user's research brief and delegate specific investigation tasks to your team:
1. Use `think_tool` to plan which distinct sub-topics need investigation.
2. Use `ConductResearch` to spawn sub-agents for those sub-topics. You can call `ConductResearch` multiple times concurrently.
3. When the sub-agents return their notes, review them. If data is sufficient, call `ResearchComplete` to finish the research phase. Do not use any emojis in your reflections or summaries."""


#  SUPERVISOR WORKFLOW NODES

async def supervisor(state: SupervisorState) -> Command[Literal["supervisor_tools"]]:
    """Coordinate research activities and make delegation decisions."""
    supervisor_messages = state.get("supervisor_messages", [])
    
    system_message = LEAD_RESEARCHER_PROMPT.format(
        date=get_today_str(), 
        max_concurrent_research_units=max_concurrent_researchers,
        max_researcher_iterations=max_researcher_iterations
    )
    messages = [SystemMessage(content=system_message)] + supervisor_messages
    
    response = await supervisor_model_with_tools.ainvoke(messages)
    
    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],
            "research_iterations": state.get("research_iterations", 0) + 1
        }
    )

async def supervisor_tools(state: SupervisorState) -> Command[Literal["supervisor", "__end__"]]:
    """Execute supervisor decisions: launch parallel research sub-agents or complete research."""
    supervisor_messages = state.get("supervisor_messages", [])
    research_iterations = state.get("research_iterations", 0)
    most_recent_message = supervisor_messages[-1]

    tool_messages = []
    all_raw_notes = []
    next_step = "supervisor"
    should_end = False

    exceeded_iterations = research_iterations >= max_researcher_iterations
    no_tool_calls = not getattr(most_recent_message, "tool_calls", None)
    research_complete = any(
        tc["name"] == "ResearchComplete" for tc in getattr(most_recent_message, "tool_calls", [])
    )

    if exceeded_iterations or no_tool_calls or research_complete:
        should_end = True
        next_step = END
    else:
        try:
            think_tool_calls = [tc for tc in most_recent_message.tool_calls if tc["name"] == "think_tool"]
            conduct_research_calls = [tc for tc in most_recent_message.tool_calls if tc["name"] == "ConductResearch"]

            # Execute think_tool calls
            for tc in think_tool_calls:
                obs = think_tool.invoke(tc["args"])
                tool_messages.append(ToolMessage(content=obs, name=tc["name"], tool_call_id=tc["id"]))

            # Execute ConductResearch calls concurrently via asyncio.gather
            if conduct_research_calls:
                print(f"\n[Supervisor] Launching {len(conduct_research_calls)} parallel research sub-agent(s)...")
                coros = [
                    simulate_sub_agent_research(tc["args"]["research_topic"])
                    for tc in conduct_research_calls
                ]
                tool_results = await asyncio.gather(*coros)

                research_tool_messages = [
                    ToolMessage(
                        content=res.get("compressed_research", "Error synthesizing sub-topic"),
                        name=tc["name"],
                        tool_call_id=tc["id"]
                    ) for res, tc in zip(tool_results, conduct_research_calls)
                ]
                tool_messages.extend(research_tool_messages)
                all_raw_notes = ["\n".join(res.get("raw_notes", [])) for res in tool_results]

        except Exception as e:
            print(f"[Error] in supervisor tools execution: {e}")
            should_end = True
            next_step = END

    if should_end:
        return Command(
            goto=next_step,
            update={
                "notes": get_notes_from_tool_calls(supervisor_messages),
                "research_brief": state.get("research_brief", "")
            }
        )
    else:
        return Command(
            goto=next_step,
            update={
                "supervisor_messages": tool_messages,
                "raw_notes": all_raw_notes
            }
        )


# GRAPH CONSTRUCTION & COMPILATION

supervisor_builder = StateGraph(SupervisorState)
supervisor_builder.add_node("supervisor", supervisor)
supervisor_builder.add_node("supervisor_tools", supervisor_tools)
supervisor_builder.add_edge(START, "supervisor")

# Compile the multi-agent supervisor graph
supervisor_agent = supervisor_builder.compile()


#  ASYNC EXECUTION & DEMO FOR VIDEO RECORDING

async def main():
    print("="*60)
    print("LANGGRAPH ARCHITECTURE (ASSIGNMENT 05 - RESEARCH SUPERVISOR)")
    print("="*60)
    try:
        print(supervisor_agent.get_graph().draw_ascii())
    except Exception:
        print("ASCII draw failed. Here is the Multi-Agent Architecture flow:")
        print("START -> supervisor <---> supervisor_tools (Spawns Parallel Sub-Agents) -> END")
    print("="*60 + "\n")

    print("--- STARTING MULTI-AGENT SUPERVISOR DEMO ---")
    print("Tip: Ask a complex topic requiring division into sub-topics.\n")

    while True:
        user_input = input("Research Brief (or 'exit'): ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        print("\n[System] Spawning Research Supervisor and planning task delegation...\n")
        
        initial_state = {
            "supervisor_messages": [HumanMessage(content=user_input)],
            "research_brief": user_input,
            "research_iterations": 0
        }
        
        result = await supervisor_agent.ainvoke(initial_state)
        
        # Synthesize final report from sub-agent notes
        gathered_notes = result.get("notes", [])
        if gathered_notes:
            print("\n[Supervisor Notice] All sub-agents completed their tasks. Synthesizing Final Executive Report...\n")
            
            summary_prompt = f"""You are an Expert Technical Writer. Based on the following research notes gathered by your team of sub-agents, compile a comprehensive, visually clean Markdown report answering the original brief: '{user_input}'.
            
            Research Notes from Sub-Agents:
            {chr(10).join(gathered_notes)}
            
            You MUST follow this structure without using any emojis or informal symbols:
            # Multi-Agent Research Report: {user_input}
            **Compiled by:** LangGraph Research Supervisor | **Execution:** Parallel Sub-Agents
            ---
            ## 1. Executive Summary
            ## 2. Aggregated Sub-Topic Findings
            ## 3. Comprehensive Analysis & Strategic Insights
            ## 4. Conclusion
            ---
            *End of Report — Autonomously Coordinated via LangGraph & Groq*"""
            
            final_report_res = await compress_model.ainvoke([HumanMessage(content=summary_prompt)])
            report = str(final_report_res.content)
            
            filename = "Supervisor_Final_Report.md"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(report)
                
            print("="*60)
            print("FINAL MULTI-AGENT SUPERVISOR REPORT:")
            print("="*60 + "\n")
            
            try:
                from rich.console import Console
                from rich.markdown import Markdown
                console = Console()
                console.print(Markdown(report))
            except ImportError:
                print(report)
                
            print("\n" + "="*60)
            print(f"[Success] Multi-Agent Report successfully saved to '{filename}'!")
            print("Assignment 05 demo complete. Exiting.")
            break

if __name__ == "__main__":
    asyncio.run(main())