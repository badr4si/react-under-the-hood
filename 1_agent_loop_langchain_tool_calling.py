from dotenv import load_dotenv

load_dotenv(override=True)

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage , SystemMessage , ToolMessage
from langsmith import traceable


MAX_ITERATIONS = 10
MODEL="qwen3:1.7b"



#--------------------Tools (Langchain @tool decorator) --------


@tool
def get_product_price(product:str)->float:
    """Look up the the price of the product in the catalog."""
    print(f"  >> Executing get_product_price(product='{product}')")
    prices = {"laptop" : 1200.25 , "headphones" : 150.56 , "keyboard" : 30.59}
    return prices.get(product , 0)


@tool
def apply_discount(price:float, discount_tier:str)->float:
    """Apply discount on product based on the tier then rerun final price.
       Availabe tier : Bronze , Silver Gold"""
    print(f"  >> Executing apply_discount(price='{price}', discount_tier='{discount_tier}')")
    discounts = {"bronze" : 5, "silver" : 15 , "gold" : 30}
    return round(price * (1 - discounts.get(discount_tier , 0) / 100),2) 



# ---- Agent Loop ----------

@traceable(name="Langchain Agent Loop V2 Checking")
def run_agent(question:str):
    tools=[get_product_price , apply_discount]
    tools_dict={t.name: t for t in tools} 
    llm = init_chat_model(f"ollama:{MODEL}" ,  temperature=0)
    llm_with_tools = llm.bind_tools(tools=tools)
    print(f"Question : {question}")


    messages = [
        SystemMessage(
            content=(
                "You are a Helpful shopping assistant."
                "You have the acces to a product cataog tool"
                "STRICT RULES - you must follow these exactly:\n"
                "1. NEVER guess or assume the price of any product"
                "YOU LUST CALL get_product_price first to get the real price.\n"
                "2. ONLY CALL apply_discount AFTER you have recieved a price from get_product_price."
                "PAss the exact price returned by get_product_price  - DO NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math."
                "Always use the apply_discount tool.\n"
                "4. if the use does not specify a discount tier ask him and never assume it by yourself"
                "5. if the user does not specify the procuct never assume it and ask him again to tell you the product"
            )
        ),HumanMessage(content=question)
    ]

    for iteration in range(1 , MAX_ITERATIONS +1 ):
        print(f"\n ------- Iteration {iteration} -------")
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        #If no Tool cal so no more LLM thinking this is the last result
        if not tool_calls:
            print(f"\n final Answer : {ai_message.content}")
            return ai_message.content
        
        #Process only the First Call - force one tool per itteration

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args",{})
        tool_call_id = tool_call.get("id")

        print(f" [Tool selected] {tool_name} with args {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found on our Dictionary")
        
        obesrvation = tool_to_use.invoke(tool_args)

        print(f" [Tool Result] {obesrvation}")

        messages.append(ai_message)
        messages.append(ToolMessage(tool_call_id=tool_call_id,content=str(obesrvation)))

    print("Error Max Itteration reached without Value and final answer")
    return None

if __name__ == "__main__":
    print("Hello Langchain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of the laptop with gold discount ")