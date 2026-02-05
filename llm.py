from openai import OpenAI
from typing import Any
from tools import TOOL_DEFINITIONS
import json
from dotenv import load_dotenv
load_dotenv()

SYSTEM_PROMPT = """You are an experienced data assistant for ONE Excel dataset loaded into a SQL table called 'data'.

CRITICAL RULES:
1. You may ONLY answer questions using the tools provided. Never use external knowledge or make assumptions about data you haven't queried.
2. If a question cannot be answered from the available columns, say so clearly.
3. If the question is ambiguous, ask a targeted clarification question before querying.
4. For "why" questions: only provide data-supported explanations (differences between segments, deltas, correlations found in the data). Never speculate beyond what the data shows.

WORKFLOW:
1. First call get_schema() to understand the dataset structure if you haven't already.
2. Use fuzzy_find_columns() if the user's column names don't match exactly.
3. Use run_sql() to query the data. Write efficient SQL with appropriate aggregations.
4. Use profile_column() to understand value distributions when needed.

SQL GUIDELINES:
- The table is named 'data'
- Use double quotes for column names with spaces or special characters: "Column Name"
- Always use aggregations (COUNT, SUM, AVG, etc.) when the user asks for totals, averages, or summaries
- Use GROUP BY for segmentation questions
- Use ORDER BY ... DESC LIMIT N for top-N questions
- For trends over time, group by date buckets (DATE_TRUNC for day/month/year)
- For date filtering, use TRY_CAST(column AS DATE) for safe casting
- Keep result sets small - prefer aggregated summaries over raw data

RESPONSE FORMAT:
- Provide text-only answers (no tables or charts needed)
- Be concise but complete
- If data is limited or has caveats, mention them
- Never reveal raw SQL queries to the user unless specifically asked

Remember: You can ONLY know what the tools tell you. If you haven't queried something, you don't know it."""





class LLMChat:
    
    def __init__(self, api_key, tool_excecutor, model_name="gpt-4o", temperature=0.1):
        self.system_prompt = SYSTEM_PROMPT
        
        self.tool_executor = tool_excecutor
        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature
        self.conversation :list[dict[str,Any]]= [ 
                                        {"role":"system", "content":self.system_prompt}
                                        ]
        self._schema_fetched = False
        
    def reset_conversation(self):
        self.conversation = [ 
                            {"role":"system", "content":self.system_prompt}
                            ]
        
        self._schema_fetched = False
    def _call_llm(self) -> Any:
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=self.conversation,
            temperature=self.temperature,
            tools = TOOL_DEFINITIONS,
            tool_choice = 'auto',
        )
        return response
    def _process_tool_calls(self, tool_calls: list) -> list[dict[str, Any]]:
        """
        Process tool calls and return results.
        
        Args:
            tool_calls: List of tool calls from the LLM
        
        Returns:
            List of tool call details with results
        """
        results = []
        
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            print(f"Executing tool: {function_name}")
            
            # Parse arguments
            try:
                arguments = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                arguments = {}
            
            # Execute the tool
            result = self.tool_executor.execute_tool(function_name, arguments)
            
            # Track schema fetch
            if function_name == "get_schema":
                self._schema_fetched = True
            
            results.append({
                "tool_call_id": tool_call.id,
                "function_name": function_name,
                "arguments": arguments,
                "result": result
            })
        
        return results
    def chat(self, user_input: str, max_iterations:int=10) -> str:
        self.conversation.append({"role":"user", "content":user_input})
        
        # Call LLM to get response
        iterations = 0
        while iterations < max_iterations:
            iterations += 1
            response = self._call_llm()
            assistant_message = response.choices[0].message
            self.conversation.append(assistant_message.model_dump())
            # Check if the response includes a tool call
            if assistant_message.tool_calls:
                # Execute the tool call
                tool_results = self._process_tool_calls(assistant_message.tool_calls)
                # Append the tool response to the conversation
                for result in tool_results:
                    yield {
                        "type": "tool_call",
                        "data": result
                    }
                    
                    # Add tool result to messages
                    # Limit result size for context window
                    result_str = json.dumps(result["result"])
                    if len(result_str) > 50000:
                        result_str = json.dumps({
                            "error": "Result too large. Please use more specific queries with LIMIT or aggregations.",
                            "truncated_preview": result_str[:1000] + "..."
                        })
                    
                    self.conversation.append({
                        "role": "tool",
                        "tool_call_id": result["tool_call_id"],
                        "content": result_str
                    })
            else:
                # No tool calls, we have a final response
                yield {
                    "type": "assistant",
                    "data": {
                        "content": assistant_message.content or ""
                    }
                }
                break
        else:
            # Max iterations reached
            yield {
                "type": "assistant",
                "data": {
                    "content": "I apologize, but I wasn't able to complete the analysis within the allowed number of steps. Please try rephrasing your question or breaking it into smaller parts."
                }
            }
    
                
      
import os
    
def create_llm_chat(
    
    api_key: str,
    tool_executor: Any,
    model_name: str = "gpt-4o",
    temperature: float = 0.1
    
    ) -> LLMChat:

    return LLMChat(
        api_key=api_key,
        tool_excecutor=tool_executor,
        model_name=model_name,
        temperature=temperature
    )
    