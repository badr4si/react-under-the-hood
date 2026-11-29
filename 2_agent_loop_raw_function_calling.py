from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()

import ollama


MAX_ITERATIONS = 10
MODEL="qwen3:1.7b"


@traceable(run_type="tool")
def get_product_price(product:str)->float:
    """Look up the the price of the product in the catalog."""
    print(f"  >> Executing get_product_price(product='{product}')")
    prices = {"laptop" : 1200.25 , "headphones" : 150.56 , "keyboard" : 30.59}
    return prices.get(product , 0)


@traceable(run_type="tool")
def apply_discount(price:float, discount_tier:str)->float:
    """Apply discount on product based on the tier then rerun final price.
       Availabe tier : Bronze , Silver Gold"""
    print(f"  >> Executing apply_discount(price='{price}', discount_tier='{discount_tier}')")
    discounts = {"bronze" : 5, "silver" : 15 , "gold" : 30}
    return round(price * (1 - discounts.get(discount_tier , 0) / 100),2) 

# Difference 2: Without @tool, we must MANUALLY define the JSON schema for each function.
# This is exactly what LangChain's @tool decorator generates automatically
# from the function's type hints and docstring.
tools_for_llm = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_product_price",
            "description" : "Look up the price of a product in the catalog",
            "parameters" : {
                "type" : "object",
                "propreties" : {
                    "product" : {
                    "type" : "string",
                    "description" : "The product name"
                }
                },
                "required" : ["product"],
            }
        }
    },{
        "type" : "function",
            "function" : {
                "name" : "apply_discount",
                "description" : "Check based on the tier if you could have a discount"
        },
                "parameters" : {
                "type" : "object",
                "propreties" : {
                    "price" : {
                        "type" : "float",
                        "description" : "The price of the product"
                },
                    "discount_tier" : {
                        "type" : "string",
                        "description" : "Type of product to discount"
                }
                },
                "required" : ["price","discount_tier"]
            }
    }
]


# NOTE: Ollama can also auto-generate these schemas if you pass the functions
# directly as tools (similar to LangChain's @tool decorator):
#   tools_for_llm = [get_product_price, apply_discount]
# However, this requires your docstrings to follow the Google docstring format
# so Ollama can parse parameter descriptions from the Args section. For example:
#   def get_product_price(product: str) -> float:
#       """Look up the price of a product in the catalog.
#
#       Args:
#           product: The product name, e.g. 'laptop', 'headphones', 'keyboard'.
#
#       Returns:
#           The price of the product, or 0 if not found.
#       """
# We keep the manual JSON version here so you can see what @tool hides from you.

# --- Helper: traced Ollama call ---
# Difference 3: Without LangChain, we must manually trace LLM calls for LangSmith.

@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(messages):
    return ollama.chat(model=MODEL, tools=tools_for_llm , messages=messages)




# ---- Agent Loop ----------

@traceable(name="Langchain Agent Loop V2 Checking")
def run_agent(question:str):
    tools=[get_product_price , apply_discount]
    tools_dict={
        "get_product_price" : get_product_price,
        "apply_discount" : apply_discount
    } 




    messages = [
        {        
            "role" : "system",
            "content" : (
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
        },
        {"role" : "user" , "content" : question}
    ]

    for iteration in range(1 , MAX_ITERATIONS +1 ):
        print(f"\n ------- Iteration {iteration} -------")

        # Difference 5: ollama.chat() directly instead of llm_with_tools.invoke()
        response = ollama_chat_traced(messages=messages)
        ai_message = response.message

        tool_calls = ai_message.tool_calls
        

        #If no Tool cal so no more LLM thinking this is the last result
        if not tool_calls:
            print(f"\n final Answer : {ai_message.content}")
            return ai_message.content
        
        #Process only the First Call - force one tool per itteration

        tool_call = tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments
        #tool_call_id = tool_call.get("id")

        print(f" [Tool selected] {tool_name} with args {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found on our Dictionary")
        
        obesrvation = tool_to_use(**tool_args)

        print(f" [Tool Result] {obesrvation}")

        messages.append(ai_message)
        messages.append(
            {
                "role": "tool",
                "content": str(obesrvation), 
            }
        )

    print("Error Max Itteration reached without Value and final answer")
    return None



if __name__ == "__main__":
    print("Hello Langchain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of the laptop with gold discount ")