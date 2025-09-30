"""
Car Search and Financing ReAct Agent with Location-Based Delivery

This agent searches for specific car models, extracts pricing information,
and calculates financing options with detailed amortization schedules.
Includes delivery cost calculation based on distance from Prague, Czech Republic.

Features:
- Web search using Tavily for car listings
- Price extraction from web pages
- Loan calculation using Wolfram Alpha
- Detailed amortization with yearly remaining balances
- Location-based delivery cost calculation
- Results formatted in sorted table with delivery penalties
"""

from typing import List, Dict
import json
import re
import pandas as pd

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
from langchain_core.tools import tool, Tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities.wolfram_alpha import WolframAlphaAPIWrapper
from langchain_community.tools.wolfram_alpha.tool import WolframAlphaQueryRun
from langgraph.prebuilt import create_react_agent

# Load environment variables
load_dotenv('../.env')


class CarFinancingAgent:
    """
    Single ReAct Agent for Car Search and Financing Calculations with Location-Based Delivery

    This agent can:
    - Search for car listings using Tavily
    - Extract pricing and dealer information from web pages
    - Calculate loan payments and amortization schedules with Wolfram Alpha
    - Calculate delivery costs based on distance from Prague, Czech Republic
    - Generate sorted comparison tables with delivery penalties
    """

    def __init__(self, model_name: str = "claude-3-haiku-20240307", use_ollama: bool = False, ollama_base_url: str = "http://localhost:11434"):
        # Initialize LLM based on provider
        if use_ollama:
            self.llm = ChatOllama(
                model=model_name if model_name != "claude-3-haiku-20240307" else "llama3.2",
                base_url=ollama_base_url,
                temperature=0.1
            )
            print(f"✓ Using Ollama model: {model_name if model_name != 'claude-3-haiku-20240307' else 'llama3.2'}")
        else:
            self.llm = ChatAnthropic(model=model_name, temperature=0.1)
            print(f"✓ Using Claude model: {model_name}")
            
        self.delivery_location = "Prague, Czech Republic"
        self.max_free_delivery_km = 20
        self.delivery_cost_per_km = 1.0  # EUR per km
        self.tools = self._initialize_tools()
        system_prompt = self._create_system_prompt()
        self.agent = create_react_agent(
            model=self.llm,
            tools=self.tools
        )

    def _create_system_prompt(self) -> str:
        """Create system prompt for the agent"""
        return f"""You are a car search and financing specialist agent with delivery cost calculation. Your job is to:

1. Search for specific car models using web search in specified locations
2. Extract pricing and dealer location information from listings
3. Calculate delivery costs based on distance from {self.delivery_location}
4. Calculate financing options with detailed amortization schedules
5. Create comparison tables sorted by total cost including delivery

DELIVERY PARAMETERS:
- Delivery destination: {self.delivery_location}
- Free delivery within: {self.max_free_delivery_km} km radius
- Delivery cost: {self.delivery_cost_per_km} EUR per km beyond free radius

FINANCING PARAMETERS:
- Down payment: 20% of car price
- Interest rate: 5% annual
- Loan term: 5 years (60 months)

For each car found, calculate:
- Monthly payment
- Remaining loan balance at end of years 1, 2, 3, 4, 5
- Distance from {self.delivery_location}
- Delivery cost (if beyond {self.max_free_delivery_km} km)

IMPORTANT:
- Use Wolfram Alpha for loan calculations AND distance calculations
- Use distance calculator tool to find km distance between dealer location and {self.delivery_location}
- Apply delivery penalty for cars outside {self.max_free_delivery_km} km radius

Present results in a table format with columns:
- Car Model & Year
- Dealer/Source & Location
- Original Price
- Distance from Prague (km)
- Delivery Cost (EUR)
- Total Price (Price + Delivery)
- Down Payment (20% of total)
- Loan Amount
- Monthly Payment
- Remaining Balance Year 1-5
- Source Link

Sort results by total cost (total price + total interest paid) from most economical to least."""

    def _initialize_tools(self) -> List[Tool]:
        """Initialize tools for the agent"""
        tools = []

        # Tavily search for car listings
        try:
            tavily_search = TavilySearchResults(
                max_results=5,
                search_depth="basic",
                include_answer=True,
                include_raw_content=False
            )
            tools.append(tavily_search)
        except Exception as e:
            print(f"Warning: Tavily search not available: {e}")

        # Wolfram Alpha for calculations
        try:
            wolfram = WolframAlphaQueryRun(api_wrapper=WolframAlphaAPIWrapper())
            tools.append(wolfram)
        except Exception as e:
            print(f"Warning: Wolfram Alpha not available: {e}")

        # Custom tools
        tools.extend([
            self._create_price_extractor_tool(),
            self._create_web_content_tool(),
            self._create_table_formatter_tool(),
            self._create_distance_calculator_tool(),
            self._create_delivery_cost_tool(),
        ])

        return tools

    def _create_price_extractor_tool(self) -> Tool:
        """Create tool for extracting car prices from text"""
        def extract_car_prices(text_content: str, car_model: str = "") -> str:
            """
            Extract car prices and dealer information from web content.

            Args:
                text_content: Raw text content from web page
                car_model: Car model being searched for (optional)

            Returns:
                Structured information about cars found
            """
            try:
                # Look for price patterns
                price_patterns = [
                    r'\$[\d,]+',  # $25,000
                    r'\$\s*[\d,]+',  # $ 25,000
                    r'[\d,]+\s*dollars?',  # 25000 dollars
                    r'Price:?\s*\$?[\d,]+',  # Price: $25000
                    r'MSRP:?\s*\$?[\d,]+',  # MSRP: $25000
                ]

                prices_found = []
                for pattern in price_patterns:
                    matches = re.findall(pattern, text_content, re.IGNORECASE)
                    for match in matches:
                        # Clean up the price
                        price_str = re.sub(r'[^\d]', '', match)
                        if price_str and len(price_str) >= 4:  # Reasonable car price
                            price = int(price_str)
                            if 5000 <= price <= 200000:  # Reasonable car price range
                                prices_found.append(price)

                # Remove duplicates and sort
                prices_found = sorted(list(set(prices_found)))

                # Look for dealer/seller information
                dealer_patterns = [
                    r'dealer(?:ship)?[:\s]+([^\n\r.]+)',
                    r'(?:sold by|from|at)\s+([^\n\r.]+)',
                    r'contact[:\s]+([^\n\r.]+)',
                ]

                dealers_found = []
                for pattern in dealer_patterns:
                    matches = re.findall(pattern, text_content, re.IGNORECASE)
                    dealers_found.extend([match.strip() for match in matches])

                result = {
                    "prices_found": prices_found,
                    "dealers_found": dealers_found[:5],  # Limit to 5 dealers
                    "model_searched": car_model,
                    "content_length": len(text_content)
                }

                return json.dumps(result, indent=2)

            except Exception as e:
                return f"Error extracting prices: {str(e)}"

        return Tool(
            name="extract_car_prices",
            description="Extract car prices and dealer information from web page content",
            func=extract_car_prices
        )

    def _create_web_content_tool(self) -> Tool:
        """Create tool for fetching and analyzing web content"""
        def analyze_web_content(url: str) -> str:
            """
            Fetch and analyze content from a car listing URL.

            Args:
                url: URL to fetch and analyze

            Returns:
                Relevant content about car pricing and dealer info
            """
            try:
                # Note: In a real implementation, you'd use requests or similar
                # For this example, we'll simulate the functionality
                return f"Simulated content analysis for {url}. In a real implementation, this would fetch the webpage content and extract relevant car information."

            except Exception as e:
                return f"Error analyzing web content: {str(e)}"

        return Tool(
            name="analyze_web_content",
            description="Fetch and analyze content from car listing URLs",
            func=analyze_web_content
        )

    def _create_table_formatter_tool(self) -> Tool:
        """Create tool for formatting results into a table"""
        def format_results_table(car_data: str) -> str:
            """
            Format car financing data into a sorted comparison table.

            Args:
                car_data: JSON string containing car financing information

            Returns:
                Formatted table with financing comparisons
            """
            try:
                data = json.loads(car_data) if isinstance(car_data, str) else car_data

                if not isinstance(data, list):
                    return "Error: Expected list of car data"

                # Create DataFrame
                df = pd.DataFrame(data)

                # Sort by total cost (if available) or monthly payment
                if 'total_cost' in df.columns:
                    df = df.sort_values('total_cost')
                elif 'monthly_payment' in df.columns:
                    df = df.sort_values('monthly_payment')

                # Format as table
                table_str = df.to_string(index=False, float_format='%.2f')

                return f"Car Financing Comparison Table:\n\n{table_str}"

            except Exception as e:
                return f"Error formatting table: {str(e)}"

        return Tool(
            name="format_results_table",
            description="Format car financing data into a sorted comparison table",
            func=format_results_table
        )

    def _create_distance_calculator_tool(self) -> Tool:
        """Create tool for calculating distance between two locations"""
        def calculate_distance(location1: str, location2: str = "Prague, Czech Republic") -> str:
            """
            Calculate driving distance between two locations.

            Args:
                location1: First location (dealer location)
                location2: Second location (defaults to Prague, Czech Republic)

            Returns:
                Distance in kilometers and additional information
            """
            try:
                # In a real implementation, you would use a mapping service API
                # For this example, we'll simulate using Wolfram Alpha or provide estimates

                # Common European distances to Prague (approximate)
                distance_estimates = {
                    "berlin": 350, "germany": 350,
                    "munich": 385, "münchen": 385,
                    "vienna": 330, "wien": 330, "austria": 330,
                    "stockholm": 1100, "sweden": 1100,
                    "amsterdam": 885, "netherlands": 885, "holland": 885,
                    "brussels": 925, "belgium": 925,
                    "paris": 885, "france": 885,
                    "zurich": 685, "switzerland": 685,
                    "bratislava": 330, "slovakia": 330,
                    "budapest": 530, "hungary": 530,
                    "warsaw": 685, "poland": 685,
                }

                location_clean = location1.lower().strip()
                for key, distance in distance_estimates.items():
                    if key in location_clean:
                        return f"Distance from {location1} to {location2}: approximately {distance} km"

                # If not found, suggest using Wolfram Alpha
                return f"Use Wolfram Alpha to calculate: 'distance from {location1} to {location2}'"

            except Exception as e:
                return f"Error calculating distance: {str(e)}"

        return Tool(
            name="calculate_distance",
            description="Calculate driving distance between dealer location and Prague, Czech Republic",
            func=calculate_distance
        )

    def _create_delivery_cost_tool(self) -> Tool:
        """Create tool for calculating delivery costs based on distance"""
        max_free_km = self.max_free_delivery_km
        cost_per_km = self.delivery_cost_per_km

        def calculate_delivery_cost(distance_km: float, original_price: float) -> str:
            """
            Calculate delivery cost based on distance from Prague.

            Args:
                distance_km: Distance in kilometers
                original_price: Original car price

            Returns:
                Delivery cost information and total price
            """
            try:
                if distance_km <= max_free_km:
                    delivery_cost = 0.0
                    delivery_note = f"Free delivery (within {max_free_km} km)"
                else:
                    extra_distance = distance_km - max_free_km
                    delivery_cost = extra_distance * cost_per_km
                    delivery_note = f"Delivery cost: {extra_distance:.0f} km × {cost_per_km} EUR/km"

                total_price = original_price + delivery_cost

                result = {
                    "distance_km": distance_km,
                    "delivery_cost_eur": delivery_cost,
                    "delivery_note": delivery_note,
                    "original_price": original_price,
                    "total_price": total_price,
                    "free_delivery": distance_km <= max_free_km
                }

                return json.dumps(result, indent=2)

            except Exception as e:
                return f"Error calculating delivery cost: {str(e)}"

        return Tool(
            name="calculate_delivery_cost",
            description="Calculate delivery cost based on distance from Prague, Czech Republic",
            func=calculate_delivery_cost
        )

    def search_and_analyze_cars(self, car_brand: str, car_model: str, year: str = "", search_locations: List[str] = None) -> str:
        """
        Search for cars and perform financing analysis with delivery costs

        Args:
            car_brand: Car brand (e.g., "Toyota")
            car_model: Car model (e.g., "Camry")
            year: Car year (optional, e.g., "2023")
            search_locations: List of countries/regions to search in (e.g., ["Germany", "Netherlands"])

        Returns:
            Comprehensive analysis with financing table including delivery costs
        """

        # Construct search query with locations
        search_query = f"{car_brand} {car_model}"
        if year:
            search_query = f"{year} {search_query}"

        if search_locations:
            location_queries = []
            for location in search_locations:
                location_queries.append(f"{search_query} for sale {location}")
            search_query = " OR ".join(location_queries)
        else:
            search_query += " for sale price dealer financing Europe"

        # Create the user message
        user_message = f"""Please search for cars and create a comprehensive financing analysis with delivery costs.

SEARCH QUERY: {search_query}
DELIVERY DESTINATION: {self.delivery_location}

Steps to follow:
1. Search for car listings using Tavily search in specified locations
2. Extract pricing and dealer location information from the top results
3. For each car found:
   a) Use distance calculator to find km from dealer to {self.delivery_location}
   b) Use delivery cost calculator to determine delivery cost
   c) Use Wolfram Alpha to calculate loan details for TOTAL PRICE (price + delivery)

4. Calculate loan details for total price including delivery:
   - Monthly payment for loan with:
     * Principal: 80% of TOTAL price (after 20% down payment on total)
     * Interest rate: 5% annual (APR)
     * Term: 60 months (5 years)
   - Remaining loan balance at the end of years 1, 2, 3, 4, and 5

5. Create comparison table sorted by total cost (total price + total interest)

Use these Wolfram Alpha query formats:
- Distance: "driving distance from [DEALER_LOCATION] to {self.delivery_location}"
- Loan: "loan payment calculator: principal [TOTAL_LOAN_AMOUNT], annual interest rate 5%, term 60 months, show amortization schedule and remaining balance after 12, 24, 36, 48, 60 months"

DELIVERY RULES:
- Free delivery within {self.max_free_delivery_km} km of {self.delivery_location}
- {self.delivery_cost_per_km} EUR per km beyond {self.max_free_delivery_km} km radius

Make sure to include:
- Car details (model, year if available)
- Dealer location
- Original price
- Distance from {self.delivery_location} (km)
- Delivery cost (EUR)
- Total price (original + delivery)
- Down payment (20% of total price)
- Loan amount (80% of total price)
- Monthly payment
- Remaining balances for years 1-5
- Source link
- Total cost (total price + total interest paid)"""

        # Run the agent
        result = self.agent.invoke({
            "messages": [HumanMessage(content=user_message)]
        })

        # Extract the final response
        if result and "messages" in result:
            for message in reversed(result["messages"]):
                if isinstance(message, AIMessage):
                    return message.content

        return "Unable to generate car financing analysis"

    def get_financing_summary(self, price: float) -> Dict[str, float]:
        """
        Calculate financing summary for a given car price

        Args:
            price: Car price

        Returns:
            Dictionary with financing details
        """
        down_payment = price * 0.20
        loan_amount = price * 0.80
        monthly_rate = 0.05 / 12  # 5% annual / 12 months
        num_payments = 60  # 5 years * 12 months

        # Calculate monthly payment using loan formula
        if monthly_rate > 0:
            monthly_payment = loan_amount * (monthly_rate * (1 + monthly_rate)**num_payments) / ((1 + monthly_rate)**num_payments - 1)
        else:
            monthly_payment = loan_amount / num_payments

        total_payments = monthly_payment * num_payments
        total_interest = total_payments - loan_amount

        return {
            "price": price,
            "down_payment": down_payment,
            "loan_amount": loan_amount,
            "monthly_payment": monthly_payment,
            "total_payments": total_payments,
            "total_interest": total_interest,
            "total_cost": price + total_interest
        }


# Example usage and testing
if __name__ == "__main__":
    # Initialize the agent
    agent = CarFinancingAgent()

    print("Car Financing Agent with Delivery Cost Calculation initialized!")
    print("This agent will search for cars and calculate financing options including delivery to Prague.")
    print("Parameters: 20% down, 5% APR, 5 years")
    print(f"Delivery: Free within {agent.max_free_delivery_km} km of {agent.delivery_location}")
    print(f"Delivery cost: {agent.delivery_cost_per_km} EUR/km beyond free radius")
    print("\nType 'quit' to exit\n")

    while True:
        try:
            print("\nEnter car search details:")
            brand = input("Car brand (e.g., Toyota): ").strip()
            if brand.lower() in ['quit', 'exit', 'q']:
                break

            model = input("Car model (e.g., Camry): ").strip()
            if not model:
                continue

            year = input("Year (optional, e.g., 2023): ").strip()

            # Ask for search locations
            print("\nSearch locations (press Enter to search all Europe):")
            print("Examples: Germany, Sweden, Netherlands, Austria, France")
            locations_input = input("Enter countries separated by commas: ").strip()

            search_locations = None
            if locations_input:
                search_locations = [loc.strip() for loc in locations_input.split(',') if loc.strip()]
                print(f"Will search in: {', '.join(search_locations)}")
            else:
                print("Will search across Europe")

            print(f"\nSearching for {year} {brand} {model} with delivery to {agent.delivery_location}...\n")

            # Perform the search and analysis
            result = agent.search_and_analyze_cars(brand, model, year, search_locations)
            print("=" * 80)
            print(result)
            print("=" * 80)

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")