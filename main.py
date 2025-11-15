from dotenv import load_dotenv
load_dotenv()

from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent
from langchain_ollama import OllamaLLM
from langchain_tavily import TavilySearch
from langchain_classic.prompts import PromptTemplate
#test
# Define tools
tools = [TavilySearch()]

# Define your Ollama model
llm = OllamaLLM(model="mistral", temperature=0)

# 🧠 Hardcoded ReAct prompt (based on your desired format)
react_prompt = PromptTemplate.from_template(
    """Answer the following questions as best you can. You have access to the following tools:
    
{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}
"""
)

# 🧩 Create the ReAct agent
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=react_prompt,
)

# Create the executor (this is the runnable agent)
chain = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
)


# 🏃 Main function
def main():
    result = chain.invoke(
        {
            "input": "Search for 3 job postings for AI Engineer using LangChain in the area of Stuttgart (Germany) on LinkedIn and list their details."
        }
    )
    print(result)


if __name__ == "__main__":
    main()
