#!/usr/bin/env python3

from anthropic import Anthropic
from anthropic.types import ToolParam
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def calculator(operation, a, b):
    """Simple calculator function"""
    if operation == "add":
        return a + b
    elif operation == "multiply":
        return a * b
    else:
        return "Unsupported operation"


def main():
    # Initialize the client
    client = Anthropic()
    # Define a simple calculator tool
    tools: list[ToolParam] = [
        {
            "name": "calculator",
            "description": "A simple calculator for add or multiply",
            "input_schema": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "description": "The operation (add or multiply)"
                    },
                    "a": {"type": "number", "description": "First number"},
                    "b": {"type": "number", "description": "Second number"}
                },
                "required": ["operation", "a", "b"]
            }
        }
    ]
        
    try:
        response = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=250,
            tools=tools,
            messages=[
                {
                    "role": "user",
                    "content": "What's 15 * 25?"
                }
            ]
        )

        print()
        print("Full response:", response)
        print()

        # Handle tool use - check all content blocks
        for content_block in response.content:
            if content_block.type == "tool_use":
                tool_call = content_block
                print(f"Tool input received: {tool_call.input}")

                # Check if all required keys are present
                required_keys = ["operation", "a", "b"]
                if (isinstance(tool_call.input, dict) and 
                        all(key in tool_call.input for key in required_keys)):
                    result = calculator(
                        tool_call.input["operation"],
                        tool_call.input["a"],
                        tool_call.input["b"]
                    )
                    print(f"Tool used - Result: {result}")
                else:
                    if isinstance(tool_call.input, dict):
                        print(f"Missing keys. Got: {tool_call.input.keys()}")
                    else:
                        print(f"Invalid input format. Got: {tool_call.input}")
            elif content_block.type == "text":
                print("Claude says:", content_block.text)

        # Print token usage
        print(f"Input tokens: {response.usage.input_tokens}")
        print(f"Output tokens: {response.usage.output_tokens}")
        print()

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
