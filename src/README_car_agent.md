# Car Financing Agent with Delivery Cost Calculation

A single ReAct agent that searches for cars in specific locations and calculates detailed financing options with amortization schedules, including delivery costs to Prague, Czech Republic.

## Features

- 🔍 **Location-Based Search**: Search cars in specific countries (Germany, Sweden, Netherlands, etc.)
- 📍 **Delivery Cost Calculation**: Calculates delivery costs to Prague, Czech Republic
- 💰 **Financing Calculations**: Uses Wolfram Alpha for precise loan calculations
- 📊 **Amortization Schedule**: Shows remaining balances for years 1-5
- 📋 **Comparison Table**: Sorts results by total cost including delivery
- 🛠️ **Extensible Tools**: Custom tools for distance, delivery costs, and data formatting
- 🚚 **Delivery Rules**: Free within 20km, 1 EUR/km penalty beyond that

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements_car_agent.txt
   ```

2. **Set Environment Variables**:
   ```bash
   # Required API keys
   export OPENAI_API_KEY="your_openai_key"
   export TAVILY_API_KEY="your_tavily_key"
   export WOLFRAM_ALPHA_APPID="your_wolfram_key"
   ```

3. **Run the Demo**:
   ```bash
   python car_demo.py
   ```

4. **Interactive Usage**:
   ```bash
   python car_financing_agent.py
   ```

## Usage Example

```python
from car_financing_agent import CarFinancingAgent

# Initialize the agent
agent = CarFinancingAgent()

# Search for a specific car
result = agent.search_and_analyze_cars(
    car_brand="Toyota",
    car_model="Camry",
    year="2023"
)

print(result)
```

## Financing Parameters

- **Down Payment**: 20% of car price
- **Interest Rate**: 5% APR
- **Loan Term**: 5 years (60 months)

## Output Format

The agent generates a table with these columns:

| Column | Description |
|--------|-------------|
| Car Model & Year | Vehicle identification |
| Dealer/Source | Where the car is sold |
| Price | Listed price |
| Down Payment | 20% of price |
| Loan Amount | 80% of price |
| Monthly Payment | Calculated payment |
| Remaining Balance Year 1-5 | Outstanding loan balance |
| Source Link | Original listing URL |

## Tools Used

1. **Tavily Search**: Web search for car listings
2. **Wolfram Alpha**: Loan calculations and amortization
3. **Price Extractor**: Custom tool to extract prices from web content
4. **Web Content Analyzer**: Fetch and analyze car listing pages
5. **Table Formatter**: Format results into comparison tables

## Wolfram Alpha Calculations

The agent uses Wolfram Alpha with this query format:
```
loan payment calculator: principal [LOAN_AMOUNT], annual interest rate 5%, term 60 months, show amortization schedule and remaining balance after 12, 24, 36, 48, 60 months
```

This provides:
- Exact monthly payment amount
- Remaining principal balance at end of each year
- Total interest paid over loan term

## Architecture

**Pattern**: Single ReAct Agent
**Framework**: LangGraph with built-in ReAct implementation
**Model**: GPT-4 (configurable)

The agent follows this workflow:
1. **Search** → Find car listings with Tavily
2. **Extract** → Parse prices and dealer info from results
3. **Calculate** → Use Wolfram Alpha for loan math
4. **Format** → Create sorted comparison table
5. **Present** → Return comprehensive analysis

## Customization

### Change Financing Terms
```python
# Modify the system prompt in _create_system_prompt()
# Update these parameters:
# - Down payment percentage
# - Interest rate
# - Loan term
```

### Add New Tools
```python
# Add to _initialize_tools() method
tools.append(your_custom_tool)
```

### Modify Search Criteria
```python
# Customize search query in search_and_analyze_cars()
search_query = f"{car_brand} {car_model} your_criteria"
```

## Error Handling

The agent handles:
- Missing API keys (graceful degradation)
- Web scraping failures
- Invalid price data
- Calculation errors
- Network timeouts

## Limitations

- Requires valid API keys for full functionality
- Web scraping depends on site structure
- Price extraction uses pattern matching (may miss some formats)
- Simulated web content fetching (implement real HTTP requests as needed)

## Future Enhancements

- [ ] Real-time interest rate fetching
- [ ] Multiple financing options comparison
- [ ] Insurance cost estimation
- [ ] Trade-in value calculation
- [ ] Geographic price variations
- [ ] Dealer incentive detection