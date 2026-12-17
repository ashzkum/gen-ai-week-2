
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Step 1: Load environment variables
load_dotenv()

# Step 2: Create a prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a stock market educator. "
               "Explain concepts in simple language."),
    ("human", "{question}")
])

# Step 3: Initialize the LLM
llm = ChatOpenAI(model="gpt-4o-mini")

# Step 4: Create an output parser
output_parser = StrOutputParser()

# Step 5: Create a chain using LCEL
chain = prompt | llm | output_parser

# Step 6: Define three different questions
questions = [
    "What is Nifty 50? Answer in one sentence.",

    "Explain the difference between intraday trading "
    "and swing trading in five points.",

    "Explain trend following in stock market trading "
    "in detail. Include entry rules, exit rules, "
    "risk management, position sizing, advantages, "
    "disadvantages and a practical example."
]

# Step 7: Execute the chain
print("=" * 60)
print("LANGCHAIN AND LANGSMITH APPLICATION")
print("Project: caie-week2")
print("=" * 60)

for i, question in enumerate(questions, start=1):

    print(f"\nRUN {i}")
    print(f"Question: {question}")

    response = chain.invoke({"question": question})

    print(f"\nResponse:\n{response}")
    print("-" * 60)

print("\nAll three prompts completed successfully.")
print("Check LangSmith to view the traces.")
