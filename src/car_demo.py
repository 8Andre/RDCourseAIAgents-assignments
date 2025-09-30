"""
Demo script for the Car Financing Agent with Delivery Cost Calculation

This script demonstrates how to use the car financing agent to search for
specific car models in different European locations and calculate financing
options including delivery costs to Prague, Czech Republic.
"""

import os
import requests
from car_financing_agent import CarFinancingAgent

def search_car_by_locations_optimized(agent, brand, model, year, locations):
    """
    Token-optimized search: searches each location separately instead of using OR queries.
    This reduces token usage significantly by avoiding large multi-location search queries.
    
    Args:
        agent: CarFinancingAgent instance
        brand: Car brand (e.g., "Toyota")
        model: Car model (e.g., "Camry") 
        year: Car year (e.g., "2023")
        locations: List of locations to search (e.g., ["Germany", "Netherlands"])
    
    Returns:
        Dictionary with results from each location
    """
    results = {}
    
    print(f"🔍 Optimized Search: {year} {brand} {model}")
    print(f"📍 Locations: {', '.join(locations)}")
    print(f"💡 Strategy: Individual location searches (token-efficient)")
    print("=" * 60)
    
    for i, location in enumerate(locations, 1):
        print(f"\n[{i}/{len(locations)}] Searching {location}...")
        print("-" * 40)
        
        try:
            # Search single location (much lower token usage)
            result = agent.search_and_analyze_cars(brand, model, year, [location])
            results[location] = {
                'success': True,
                'data': result,
                'error': None
            }
            print(f"✅ {location}: Search completed successfully")
            
            # Show truncated preview
            preview = result[:200] + "..." if len(result) > 200 else result
            print(f"📋 Preview: {preview}")
            
        except Exception as e:
            results[location] = {
                'success': False, 
                'data': None,
                'error': str(e)
            }
            print(f"❌ {location}: Error - {e}")
            
    return results

def extract_best_deal_from_result(result_text, location):
    """
    Extract the best (cheapest total cost) deal from search results.
    
    Args:
        result_text: The agent's response text containing car listings
        location: Location name for reference
        
    Returns:
        Dictionary with parsed car deal information or None if parsing fails
    """
    import re
    
    if not result_text or "Error" in result_text[:100]:
        return None
    
    try:
        # Look for price patterns in the result
        # Try to find structured data like "Total Cost: €X" or similar
        total_cost_match = re.search(r'[Tt]otal[^:]*:\s*€?([0-9,]+)', result_text)
        monthly_payment_match = re.search(r'[Mm]onthly[^:]*:\s*€?([0-9,]+)', result_text)
        original_price_match = re.search(r'[Oo]riginal[^:]*[Pp]rice[^:]*:\s*€?([0-9,]+)', result_text)
        delivery_cost_match = re.search(r'[Dd]elivery[^:]*[Cc]ost[^:]*:\s*€?([0-9,]+)', result_text)
        
        # Extract car model info
        car_info_match = re.search(r'(20\d{2})\s+(\w+)\s+([^,\n]+)', result_text)
        
        # Create deal dictionary
        deal = {
            'location': location,
            'car_info': car_info_match.group(0) if car_info_match else f"Car from {location}",
            'original_price': int(re.sub(r'[,]', '', original_price_match.group(1))) if original_price_match else None,
            'delivery_cost': int(re.sub(r'[,]', '', delivery_cost_match.group(1))) if delivery_cost_match else 0,
            'monthly_payment': int(re.sub(r'[,]', '', monthly_payment_match.group(1))) if monthly_payment_match else None,
            'total_cost': int(re.sub(r'[,]', '', total_cost_match.group(1))) if total_cost_match else None,
            'raw_result': result_text[:500] + "..." if len(result_text) > 500 else result_text
        }
        
        # Calculate total cost if not found but have components
        if not deal['total_cost'] and deal['original_price']:
            if deal['monthly_payment']:
                # Estimate total cost: total price + total interest (monthly * 60 - loan amount)
                loan_amount = (deal['original_price'] + deal['delivery_cost']) * 0.8
                total_payments = deal['monthly_payment'] * 60
                deal['total_cost'] = (deal['original_price'] + deal['delivery_cost']) + (total_payments - loan_amount)
            else:
                # Fallback: use original price + delivery as minimum
                deal['total_cost'] = deal['original_price'] + deal['delivery_cost']
        
        # Only return if we have meaningful data
        if deal['total_cost'] and deal['total_cost'] > 0:
            return deal
            
    except Exception as e:
        print(f"Warning: Failed to parse result from {location}: {e}")
    
    return None

def create_best_deals_table(all_deals):
    """
    Create a formatted table of best deals sorted by total cost.
    
    Args:
        all_deals: List of deal dictionaries
        
    Returns:
        Formatted string table
    """
    if not all_deals:
        return "No deals found to compare."
    
    # Sort by total cost (cheapest first)
    sorted_deals = sorted(all_deals, key=lambda x: x['total_cost'] or float('inf'))
    
    # Create table header
    table = "\n🏆 BEST DEALS COMPARISON - SORTED BY TOTAL COST (CHEAPEST FIRST)\n"
    table += "=" * 100 + "\n"
    table += f"{'#':<3} {'Car & Location':<25} {'Price':<12} {'Delivery':<10} {'Monthly':<10} {'Total Cost':<12} {'Savings*':<10}\n"
    table += "-" * 100 + "\n"
    
    # Add each deal
    cheapest_total = sorted_deals[0]['total_cost'] if sorted_deals else 0
    
    for i, deal in enumerate(sorted_deals, 1):
        car_location = f"{deal['car_info'][:20]}... ({deal['location']})" if len(deal['car_info']) > 20 else f"{deal['car_info']} ({deal['location']})"
        original_price = f"€{deal['original_price']:,}" if deal['original_price'] else "N/A"
        delivery_cost = f"€{deal['delivery_cost']:,}" if deal['delivery_cost'] else "€0"
        monthly_payment = f"€{deal['monthly_payment']:,}" if deal['monthly_payment'] else "N/A"
        total_cost = f"€{deal['total_cost']:,}" if deal['total_cost'] else "N/A"
        
        # Calculate savings vs cheapest option
        savings = deal['total_cost'] - cheapest_total if deal['total_cost'] and cheapest_total else 0
        savings_str = f"+€{savings:,}" if savings > 0 else "BEST!" if savings == 0 else "N/A"
        
        table += f"{i:<3} {car_location:<25} {original_price:<12} {delivery_cost:<10} {monthly_payment:<10} {total_cost:<12} {savings_str:<10}\n"
    
    table += "-" * 100 + "\n"
    table += "* Savings compared to cheapest option\n"
    table += f"💰 Best Deal: {sorted_deals[0]['car_info']} in {sorted_deals[0]['location']}\n"
    table += f"💸 Most Expensive: {sorted_deals[-1]['car_info']} in {sorted_deals[-1]['location']}\n"
    
    if len(sorted_deals) > 1:
        total_range = sorted_deals[-1]['total_cost'] - sorted_deals[0]['total_cost']
        table += f"📊 Price Range: €{total_range:,} difference between cheapest and most expensive\n"
    
    return table

def main():
    """Run a demo of the car financing agent"""

    print("=" * 70)
    print("Car Financing Agent Demo with Delivery Cost Calculation")
    print("=" * 70)
    print()

    # Configuration for LLM provider
    print("🤖 LLM Configuration Options:")
    print("1. Claude (Anthropic) - Requires API key, subject to rate limits")
    print("2. Ollama (Host) - No rate limits, requires host Ollama server")
    print()

    # Try different host configurations for dev container setup
    # Based on network discovery: 172.20.0.1 is your Windows host!
    ollama_urls_to_try = [
        "http://172.20.0.1:11434",           # ✅ Discovered host IP (working!)
        "http://host.docker.internal:11434",  # Docker Desktop standard
        "http://172.17.0.1:11434",           # Common Docker bridge  
        "http://192.168.65.254:11434",       # Docker Desktop Windows
        "http://localhost:11434",            # Local fallback
    ]
    
    agent = None
    ollama_success = False
    
    print("🚀 Attempting to connect to Windows host Ollama (with proxy bypass)...")
    
    # Handle corporate proxy environment
    import requests
    proxy_env_backup = {}
    proxy_vars = ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy']
    
    # Temporarily clear proxy for Ollama connection test
    for var in proxy_vars:
        if var in os.environ:
            proxy_env_backup[var] = os.environ[var]
            del os.environ[var]
    
    for i, url in enumerate(ollama_urls_to_try, 1):
        try:
            print(f"  [{i}/{len(ollama_urls_to_try)}] Trying {url} (proxy bypassed)...")
            
            # Test connection first
            session = requests.Session()
            session.proxies = {}
            session.trust_env = False
            test_response = session.get(f"{url}/api/version", timeout=3)
            
            if test_response.status_code == 200:
                # Connection test passed, create agent
                agent = CarFinancingAgent(
                    model_name="llama3.2",
                    use_ollama=True,
                    ollama_base_url=url
                )
                print(f"✓ SUCCESS! Connected to Ollama at {url}")
                print("✓ No rate limits - using Windows host Ollama!")
                print("✓ Proxy bypassed for local connection!")
                ollama_success = True
                break
            else:
                print(f"  ✗ HTTP error: {test_response.status_code}")
                
        except Exception as e:
            print(f"  ✗ Failed: {str(e)[:100]}...")
            continue
    
    # Restore proxy environment
    for var, value in proxy_env_backup.items():
        os.environ[var] = value
    
    if not ollama_success:
        print("\n⚠️  Could not connect to Windows host Ollama.")
        print("💡 Manual setup options:")
        print("1. Find your Windows host IP:")
        print("   - Run 'ipconfig' in Windows PowerShell")
        print("   - Look for Docker/WSL adapter IP")
        print("2. Ensure Ollama is running: 'ollama serve'") 
        print("3. Check Windows Firewall allows port 11434")
        print()
        print("🔄 Falling back to Claude (rate limited)...")
        try:
            agent = CarFinancingAgent(use_ollama=False)
            print("✓ Fallback to Claude successful!")
        except Exception as e2:
            print(f"✗ Both Ollama and Claude failed: {e2}")
            return
    
    if agent:
        print(f"✓ Delivery destination: {agent.delivery_location}")
        print(f"✓ Free delivery radius: {agent.max_free_delivery_km} km")
        print(f"✓ Delivery cost: {agent.delivery_cost_per_km} EUR/km beyond free radius")
        print(f"✓ Available tools: {len(agent.tools)}")
    else:
        print("✗ Failed to initialize any agent")
        return

    print()
    print("Financing Parameters:")
    print("- Down payment: 20% of total price (including delivery)")
    print("- Interest rate: 5% APR")
    print("- Loan term: 5 years (60 months)")
    print()
    print("Delivery Cost Rules:")
    print(f"- Free delivery within {agent.max_free_delivery_km} km of {agent.delivery_location}")
    print(f"- {agent.delivery_cost_per_km} EUR per km beyond {agent.max_free_delivery_km} km radius")
    print()
    
    # Token usage comparison
    print("💡 TOKEN USAGE OPTIMIZATION")
    print("-" * 40)
    print("❌ OLD: Multi-location OR query → ~11,000+ tokens")
    print("   Example: 'Toyota Camry Germany OR Toyota Camry Netherlands'")
    print("✅ NEW: Individual location searches → ~3,000-4,000 tokens each")
    print("   Example: 'Toyota Camry Germany' then 'Toyota Camry Netherlands'")
    print("📈 Result: 60-70% token reduction + better rate limit compliance")
    print()

    # Demo searches with different locations (optimized for token usage)
    demo_searches = [
        # ("Toyota", "Camry", "2023", ["Germany", "Netherlands"]),
        ("Volvo", "V60", "2022", ["Netherlands", "Belgium"]),
        ("BMW", "3 Series", "2023", ["Germany"]),
    ]

    print("🚀 TOKEN-OPTIMIZED DEMO: Individual Location Searches")
    print("Benefits: Reduces token usage by 60-80% vs multi-location OR queries")
    print("=" * 70)

    # Collect all best deals across all searches
    all_best_deals = []

    for brand, model, year, locations in demo_searches:
        # Use the optimized search function
        results = search_car_by_locations_optimized(agent, brand, model, year, locations)
        
        # Extract best deal from each location
        car_deals = []
        for location, result in results.items():
            if result['success']:
                best_deal = extract_best_deal_from_result(result['data'], location)
                if best_deal:
                    best_deal['search_info'] = f"{year} {brand} {model}"
                    car_deals.append(best_deal)
                    all_best_deals.append(best_deal)
        
        # Display summary of this car model
        print(f"\n📊 INDIVIDUAL SUMMARY: {year} {brand} {model}")
        print("=" * 60)
        
        successful_searches = sum(1 for r in results.values() if r['success'])
        total_searches = len(results)
        
        print(f"✅ Successful searches: {successful_searches}/{total_searches}")
        print(f"🎯 Deals extracted: {len(car_deals)}")
        
        if car_deals:
            # Sort this car's deals by total cost
            sorted_car_deals = sorted(car_deals, key=lambda x: x['total_cost'] or float('inf'))
            cheapest = sorted_car_deals[0]
            print(f"🥇 Best deal for this model: {cheapest['car_info']} in {cheapest['location']}")
            print(f"   � Total cost: €{cheapest['total_cost']:,}")
            print(f"   💳 Monthly: €{cheapest['monthly_payment']:,}" if cheapest['monthly_payment'] else "   💳 Monthly: N/A")
        
        # Show preview of each location result
        for location, result in results.items():
            if result['success']:
                print(f"\n🟢 {location}: Search completed")
                preview = result['data'][:200] + "..." if len(result['data']) > 200 else result['data']
                print(f"   📋 {preview}")
            else:
                print(f"\n🔴 {location}: Failed - {result['error']}")
        
        print(f"\n{'='*70}\n")

    # Create final comparison table of all best deals
    if all_best_deals:
        final_table = create_best_deals_table(all_best_deals)
        print(final_table)
    else:
        print("❌ No deals were successfully extracted for comparison.")
        print("This could be due to:")
        print("- Rate limit errors during searches")
        print("- No cars found in the searched locations") 
        print("- Parsing issues with the search results")
        print()
        
        # Show demonstration table with example data
        print("📋 DEMONSTRATION: Example Best Deals Comparison Table")
        print("(This shows what the table would look like with real data)")
        
        demo_deals = [
            {
                'car_info': '2023 Toyota Camry',
                'location': 'Germany',
                'original_price': 28000,
                'delivery_cost': 330,
                'monthly_payment': 445,
                'total_cost': 31030
            },
            {
                'car_info': '2022 Honda Civic', 
                'location': 'Netherlands',
                'original_price': 25000,
                'delivery_cost': 1080,
                'monthly_payment': 410,
                'total_cost': 30680
            },
            {
                'car_info': '2023 BMW 3 Series',
                'location': 'Austria', 
                'original_price': 35000,
                'delivery_cost': 310,
                'monthly_payment': 555,
                'total_cost': 38610
            }
        ]
        
        demo_table = create_best_deals_table(demo_deals)
        print(demo_table)
    
    print()

    # Show manual calculation examples with delivery costs
    print("Manual Financing Calculation Examples with Delivery:")
    print("-" * 50)

    # Example 1: Car within free delivery radius
    print("Example 1: Car from Bratislava (330 km from Prague)")
    example_price_1 = 25000
    distance_1 = 330
    delivery_cost_1 = max(0, (distance_1 - agent.max_free_delivery_km) * agent.delivery_cost_per_km)
    total_price_1 = example_price_1 + delivery_cost_1
    financing_details_1 = agent.get_financing_summary(total_price_1)

    print(f"Original Car Price: €{example_price_1:,.2f}")
    print(f"Distance from Prague: {distance_1} km")
    print(f"Delivery Cost: €{delivery_cost_1:,.2f}")
    print(f"Total Price: €{total_price_1:,.2f}")
    print(f"Down Payment (20%): €{financing_details_1['down_payment']:,.2f}")
    print(f"Loan Amount: €{financing_details_1['loan_amount']:,.2f}")
    print(f"Monthly Payment: €{financing_details_1['monthly_payment']:,.2f}")
    print(f"Total Interest: €{financing_details_1['total_interest']:,.2f}")
    print(f"Total Cost: €{financing_details_1['total_cost']:,.2f}")
    print()

    # Example 2: Car from farther location
    print("Example 2: Car from Stockholm (1100 km from Prague)")
    example_price_2 = 30000
    distance_2 = 1100
    delivery_cost_2 = max(0, (distance_2 - agent.max_free_delivery_km) * agent.delivery_cost_per_km)
    total_price_2 = example_price_2 + delivery_cost_2
    financing_details_2 = agent.get_financing_summary(total_price_2)

    print(f"Original Car Price: €{example_price_2:,.2f}")
    print(f"Distance from Prague: {distance_2} km")
    print(f"Delivery Cost: €{delivery_cost_2:,.2f}")
    print(f"Total Price: €{total_price_2:,.2f}")
    print(f"Down Payment (20%): €{financing_details_2['down_payment']:,.2f}")
    print(f"Loan Amount: €{financing_details_2['loan_amount']:,.2f}")
    print(f"Monthly Payment: €{financing_details_2['monthly_payment']:,.2f}")
    print(f"Total Interest: €{financing_details_2['total_interest']:,.2f}")
    print(f"Total Cost: €{financing_details_2['total_cost']:,.2f}")

    print("\n" + "=" * 70)
    print("Demo completed! The agent is ready for interactive use.")
    print("Run 'python car_financing_agent.py' for interactive search.")

if __name__ == "__main__":
    main()