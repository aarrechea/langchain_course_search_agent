from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

# The llm generates responses based on the tools provided, and decides when a tool should be used.
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
)

tools = [TavilySearch()]

# The mission of the agent is to coordinate the interaction between the user and the tools provided.
# The agent uses the tools to fulfill user requests and provide accurate information.
# The agent interacts with the user through the main function,
# taking user input and providing responses.
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from search-agent!")
    content = """
    Looking for jobs with the title 'Forward Deployed Engineer' that has been posted as
    maximum seven days ago. The jobs should be listed with relevant details and should
    include the company name, location, and posting date. Also, provide a brief description
    of the job role and the link to the job posting. The job should not require more than
    three years of experience.
    """
    result = agent.invoke({"messages": HumanMessage(content=content)})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
