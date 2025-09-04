#!/usr/bin/env python3

from anthropic import Anthropic
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def main():

    # Initialize the client
    client = Anthropic()

    # Send a simple message to Claude
    try:
        response = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=100,
            messages=[
                {
                    "role": "user",
                    "content": "Hello! Say hello back to me."
                }
            ]
        )

        print("Claude says:")
        print(response.content[0].text)

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
