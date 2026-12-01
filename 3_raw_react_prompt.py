import re
import inspect
from dotenv import load_dotenv
from langsmith import traceable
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


tools = {
    "get_product_price" : get_product_price,
    "apply_discount" : apply_discount
}

def get_tool_descriptions(tools_dict):
    descriptions = []
    for tool_name , tool_fuction in tools.items():
        original_function = getattr(tool_fuction , "__wrapped" , tool_fuction)
        signatur = inspect.signature(original_function)
        docstring = inspect.getdoc(tool_fuction) or ""
        descriptions.append(f"{tool_name}{signatur} - {docstring}")
    return "\n".join(descriptions)
    
tool_descriptions = get_tool_descriptions(tools)
tool_names = ",".join(tools.keys())

react_prompt = f"""
STRICT RULES - you must follow these exactly:
                1. NEVER guess or assume the price of any product
                YOU LUST CALL get_product_price first to get the real price.
                2. ONLY CALL apply_discount AFTER you have recieved a price from get_product_price.
                PAss the exact price returned by get_product_price  - DO NOT pass a made-up number.
                3. NEVER calculate discounts yourself using math."
                Always use the apply_discount tool.\n"
                4. if the use does not specify a discount tier ask him and never assume it by yourself"
                5. if the user does not specify the procuct never assume it and ask him again to tell you the product

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:"""



@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(model , messages , options):
    return ollama.chat(model=model, messages=messages , options=options)



# ---- Agent Loop ----------

@traceable(name="Langchain Agent Loop V2 Checking")
def run_agent(question:str):
    print(f"Qusetion asked {question}")
    prompt = react_prompt.format(question=question)
    scratchpad = ""
    for iteration in range(1 , MAX_ITERATIONS +1 ):
        print(f"\n ------- Iteration {iteration} -------")
        full_propmt = prompt + scratchpad

        response = ollama_chat_traced(
            model = MODEL ,
            messages = [{"role" : "user" , "content" : full_propmt}],
            options={"stop": ["\nObservation"], "temperature": 0},
        )

        ai_message = response.message

        # No need  because the LLM will stop on firt observation and return on string the next action 
        #tool_calls = ai_message.tool_calls

        output = ai_message.content


        print(f"Final LLM answer {output}")


        #Process only the First Call - force one tool per itteration
        
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)

        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print(f"  [Parsed] Final Answer: {final_answer}")
            print("\n" + "=" * 60)
            print(f"Final Answer: {final_answer}")
            return final_answer
            
        
        # with regex got the final anwer of llm and get the action input & action
        # as the prompt tell the LLM to return only this as we ask the llm to exit after the observation
        # Example of LLM response the format is following the prompt the result could change depend on the LLM
        # "Action: get_product_price"
        # "Action Input: product='laptop'""
        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        if not action_match or not action_input_match:
            print(
                "  [Parsing] ERROR: Could not parse Action/Action Input from LLM output"
            )
            break

        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()


        print(f"  [Tool Selected] {tool_name} with args: {tool_input_raw}")

        # Split comma-separated args; strip key= prefix if LLM outputs key=value format
        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        print(f"  [Tool Executing] {tool_name}({args})...")

        if tool_name not in tools:
            observation = f"Error: Tool '{tool_name}' not found. Available tools: {list(tools.keys())}"
        else:
            observation = str(tools[tool_name](*args))

        
        print(f"  [Tool Result] {observation}")

        # CHANGE 7: History is one growing string re-sent every iteration (replaces messages.append).
        scratchpad += f"{output}\nObservation: {observation}\nThought:"

    print("ERROR: Max iterations reached without a final answer")
    return None






if __name__ == "__main__":
    print("Hello Langchain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of the laptop with gold discount")
