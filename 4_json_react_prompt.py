import re
import inspect
from dotenv import load_dotenv
from langsmith import traceable
import ollama
import json 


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

    for tool_name, tool_function in tools_dict.items():
        original_function = inspect.unwrap(tool_function)
        signature = inspect.signature(
            original_function,
            follow_wrapped=False,
        )
        docstring = inspect.getdoc(original_function) or ""

        descriptions.append(
            f"{tool_name}{signature} - {docstring}"
        )
    return "\n".join(descriptions)
    
tool_descriptions = get_tool_descriptions(tools)
tool_names = ",".join(tools.keys())

react_prompt = f"""
You are a helpful shopping assistant.

AVAILABLE TOOLS:
{tool_descriptions}

Allowed tool names: [{tool_names}]

RULES:
1. Never guess a product price.
2. Call get_product_price before applying any discount.
3. Call apply_discount with the exact numeric price returned
   by get_product_price, not with a product name.
4. Never calculate discounts yourself.
5. Allowed discount tiers: bronze, silver, gold.
6. If the product or discount tier is missing, ask for
   clarification using a final_answer object.
7. Never invent tool results.
8. Read all previous decisions and observations before
   choosing the next step.

OUTPUT FORMAT:
Return exactly ONE valid JSON object.
Do not write Thought:, Markdown, or text outside the JSON.
Put a brief explanation in the "reason" field.

Choose exactly one of these two response types:

ACTION:
Use this only when a tool must be executed.
The "tool" value must be an allowed tool name.

{{{{
  "type": "action",
  "reason": "The product price is needed before applying a discount.",
  "tool": "get_product_price",
  "arguments": {{{{
    "product": "laptop"
  }}}}
}}}}

After returning an action, stop and wait for the program
to provide the tool result.

FINAL ANSWER:
Use this when the question is answered or clarification is needed.
Do not include "tool" or "arguments".

{{{{
  "type": "final_answer",
  "reason": "The discount tool has returned the final price.",
  "answer": "The final price is 840.17."
}}}}

The values above are examples. Use the actual user request
and actual tool results.

STOPPING RULE:
If apply_discount has successfully returned the discounted
price and the user's question is answered, your next response
must have "type": "final_answer".
Do not call another tool merely to present this result.
"Final Answer" and "final_answer" are never tool names.

Begin!

Question: {{question}}
Return the next decision as JSON:
"""


@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(model , messages , options):
    return ollama.chat(model=model, messages=messages , options=options , format="json")


# ---- Agent Loop ----------
@traceable(name="Langchain Agent Loop V2 Checking")
def run_agent(question:str):
    print(f"Qusetion asked {tool_descriptions}")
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

        decision = json.loads(output)

        if decision["type"] == "final_answer":
            return decision["answer"]
        
        if decision["type"]!= "action":
            raise ValueError("Type de réponse inconnu.")
        
        tool_name = decision["tool"]
        tool_args = decision["arguments"]

        if tool_name not in tools:
            raise ValueError(f"Outil inconnu : {tool_name}")
        
        observation = tools[tool_name](**tool_args)

        scratchpad += (
           "\nPrevious action:\n"
           + json.dumps(decision, ensure_ascii=False)
           + "\nTool result:\n"
           + json.dumps(observation, ensure_ascii=False)
           + "\nReturn the next action or the final answer as JSON.\n"
       )
        
if __name__ == "__main__":
    print("Hello Langchain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of the laptop with gold discount")
    print(result)