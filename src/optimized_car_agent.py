"""
Optimized Car Financing Agent - Token Efficient Version

This version reduces token consumption by:
1. Limiting search results to 3 instead of 10
2. Shorter system prompts and instructions  
3. Simplified tool descriptions
4. More focused search queries
5. Cached distance calculations for common locations
"""

from typing import List, Dict, Optional
import json
import re
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool, Tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities.wolfram_alpha import WolframAlphaAPIWrapper
from langchain_community.tools.wolfram_alpha.tool import WolframAlphaQueryRun
from langgraph.prebuilt import create_react_agent

# Load environment variables
load_dotenv('../.env')


class OptimizedCarFinancingAgent:
    """Token-optimized car search and financing agent"""

    def __init__(self, model_name: str = "claude-3-haiku-20240307"):
        self.llm = ChatAnthropic(model=model_name, temperature=0.1)
        self.delivery_location = "Prague, Czech Republic"
        self.max_free_delivery_km = 20
        self.delivery_cost_per_km = 1.0
        
        # Cache common distances to reduce Wolfram Alpha calls
        self.distance_cache = {
            "Berlin, Germany": 350,
            "Munich, Germany": 385,
            "Vienna, Austria": 330,
            "Amsterdam, Netherlands": 1100,
            "Bratislava, Slovakia": 330,
            "Warsaw, Poland": 685,
            "Budapest, Hungary": 530,
        }
        
        self.tools = self._initialize_tools()
        self.agent = create_react_agent(
            model=self.llm,
            tools=self.tools
        )

    def _create_system_prompt(self) -> str:
        """Shortened system prompt"""
        return f"""Car search agent for financing analysis with delivery to {self.delivery_location}.

Search cars → Extract prices + locations → Calculate delivery costs → Format results.

Delivery: Free within {self.max_free_delivery_km}km, then {self.delivery_cost_per_km}€/km.
Financing: 20% down, 5% APR, 60 months.

Output table: Model | Location | Price | Distance | Delivery | Total | Monthly Payment"""

    def _initialize_tools(self) -> List[Tool]:
        """Initialize optimized tools"""
        tools = []

        # Reduced Tavily search results
        try:
            tavily_search = TavilySearchResults(
                max_results=3,  # Reduced from 10 to 3
                search_depth="basic",  # Reduced from advanced
                include_answer=False,  # Don't need AI summary
                include_raw_content=False  # Skip raw HTML
            )
            tools.append(tavily_search)
        except Exception as e:
            print(f"Warning: Tavily search not available: {e}")

        # Wolfram Alpha (unchanged)
        try:
            wolfram = WolframAlphaQueryRun(api_wrapper=WolframAlphaAPIWrapper())
            tools.append(wolfram)
        except Exception as e:
            print(f"Warning: Wolfram Alpha not available: {e}")

        # Add optimized custom tools
        tools.extend([
            self._create_price_extractor_tool(),
            self._create_distance_tool(),
            self._create_financing_tool(),
        ])

        return tools

    def _create_price_extractor_tool(self) -> Tool:
        """Simplified price extraction"""
        def extract_prices(text: str) -> str:
            """Extract car prices from text content"""
            # Simple price pattern matching
            price_patterns = [r'€[\d,]+', r'\$[\d,]+', r'[\d,]+\s*EUR']
            prices = []
            
            for pattern in price_patterns:
                matches = re.findall(pattern, text)
                for match in matches:
                    price_num = int(re.sub(r'[^\d]', '', match))
                    if 5000 <= price_num <= 100000:  # Reasonable range
                        prices.append(price_num)
            
            return json.dumps({"prices": sorted(set(prices))[:3]})  # Max 3 prices

        return Tool(
            name="extract_prices",
            description="Extract car prices from search results",
            func=extract_prices
        )

    def _create_distance_tool(self) -> Tool:
        """Distance calculator with caching"""
        def get_distance(location: str) -> str:
            """Get distance from location to Prague with caching"""
            # Check cache first
            for cached_location, distance in self.distance_cache.items():
                if location.lower() in cached_location.lower() or cached_location.lower() in location.lower():
                    return f"Distance: {distance} km (cached)"
            
            # If not cached, estimate based on country
            country_estimates = {
                "germany": 400,
                "austria": 350, 
                "netherlands": 1100,
                "poland": 600,
                "slovakia": 350,
                "hungary": 550,
            }
            
            location_lower = location.lower()
            for country, est_distance in country_estimates.items():
                if country in location_lower:
                    return f"Distance: ~{est_distance} km (estimated)"
                    
            return "Distance: ~500 km (default estimate)"

        return Tool(
            name="get_distance", 
            description="Get distance from dealer to Prague",
            func=get_distance
        )

    def _create_financing_tool(self) -> Tool:
        """Simple financing calculator"""
        def calculate_financing(price_str: str) -> str:
            """Calculate basic financing details"""
            try:
                price = float(re.sub(r'[^\d.]', '', price_str))
                down_payment = price * 0.20
                loan_amount = price * 0.80
                
                # Simple monthly payment calculation (5% APR, 60 months)
                monthly_rate = 0.05 / 12
                num_payments = 60
                monthly_payment = loan_amount * (monthly_rate * (1 + monthly_rate)**num_payments) / ((1 + monthly_rate)**num_payments - 1)
                
                return f"Price: €{price:,.0f}, Down: €{down_payment:,.0f}, Monthly: €{monthly_payment:.0f}"
            except:
                return "Error calculating financing"

        return Tool(
            name="calculate_financing",
            description="Calculate loan payment for car price", 
            func=calculate_financing
        )

    def search_cars_optimized(self, brand: str, model: str, year: str = "", location: str = "Europe") -> str:
        """Optimized car search with minimal token usage"""
        
        # Simplified search query
        query = f"{year} {brand} {model} price {location}".strip()
        
        # Short user message
        user_message = f"""Search for: {query}

Steps:
1. Search for 3 car listings
2. Extract prices and dealer locations  
3. Calculate distance to Prague and delivery cost
4. Show financing: 20% down, 5% APR, 60 months

Delivery: Free <20km, €1/km beyond.

Output format:
Car | Location | Price | Distance | Delivery | Total | Monthly"""

        # Run agent with minimal context
        result = self.agent.invoke({
            "messages": [HumanMessage(content=user_message)]
        })

        # Extract response
        if result and "messages" in result:
            for message in reversed(result["messages"]):
                if isinstance(message, AIMessage):
                    return message.content

        return "Search failed"

    def calculate_delivery_cost(self, distance_km: int) -> float:
        """Calculate delivery cost"""
        if distance_km <= self.max_free_delivery_km:
            return 0.0
        return (distance_km - self.max_free_delivery_km) * self.delivery_cost_per_km

    def get_financing_summary(self, total_price: float) -> Dict[str, float]:
        """Quick financing calculation"""
        down_payment = total_price * 0.20
        loan_amount = total_price * 0.80
        monthly_rate = 0.05 / 12
        num_payments = 60
        
        monthly_payment = loan_amount * (monthly_rate * (1 + monthly_rate)**num_payments) / ((1 + monthly_rate)**num_payments - 1)
        total_cost = down_payment + (monthly_payment * num_payments)
        
        return {
            "total_price": total_price,
            "down_payment": down_payment,
            "loan_amount": loan_amount, 
            "monthly_payment": monthly_payment,
            "total_cost": total_cost
        }


def main():
    """Demo of optimized agent"""
    print("🚀 Optimized Car Financing Agent Demo")
    print("=" * 50)
    
    try:
        agent = OptimizedCarFinancingAgent()
        print("✓ Agent initialized")
        print(f"✓ Cached locations: {len(agent.distance_cache)}")
        print(f"✓ Search results limited to: 3 (vs 10 in original)")
        print()
        
        # Quick search demo
        print("Demo: 2023 BMW 3 Series in Germany")
        print("-" * 30)
        result = agent.search_cars_optimized("BMW", "3 Series", "2023", "Germany")
        print(result[:500] + "..." if len(result) > 500 else result)
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()