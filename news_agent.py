import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv('GROQ_API_KEY')
TAVILY_API_KEY = os.getenv('TAVILY_API_KEY')


from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages.ai import AIMessage
groq_llm = ChatGroq(temperature=0, groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant")

search_tool =  TavilySearchResults(max_results = 2)
system_prompt = " Act as an AI chatbot whi is smart and friendly"
att = """
Key Takeaways:

Fusion is built for all first responders, whether they subscribe to FirstNet individually or via their agency, and even if they use a different wireless carrier.
Fusion Link makes it easier for first responders to stay connected by seamlessly integrating with virtually any traditional radio system used by public safety.
Fusion will be an open platform that can serve as the foundation for future connections to other critical public safety technology ecosystems like 9-1-1 call-handling and situational awareness platforms.
FirstNet®, Built with AT&T— the only network built with and for first responders—is giving public safety the next generation of information sharing and interoperability with FirstNet Fusion, the first mission-critical communications platform to connect teams across virtually any radio system or U.S. wireless carrier.
"""
# setting up agent 
from langgraph.prebuilt import create_react_agent
agent = create_react_agent(
    model = groq_llm,
    tools=[search_tool],
    state_modifier = system_prompt
)

query = 'top 5 news'
state = {'messages':query}
response = agent.invoke(state)
messages  = response.get("messages")
ai_message = [msg.content for msg in messages if isinstance(msg, AIMessage)]
print(ai_message[-1])
