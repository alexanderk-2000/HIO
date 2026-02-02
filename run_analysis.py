"""
Run Analysis Script for District Heating Technology Ranking
============================================================

Main entry point to run the MCDA analysis and generate all visualizations.

Usage:
    python run_analysis.py

Output:
    - Console: Technology rankings and utility breakdown
    - PNG files: All 5 visualization diagrams
"""

import os
import yaml
from heat_supply_model import (
    create_sample_technologies,
    rank_technologies,
    simulate_scenario,
    run_sensitivity_analysis,
    DEFAULT_WEIGHTS,
    ANALYSIS_YEARS
)
from visualization import (
    generate_all_visualizations,
    plot_radar_chart,
    plot_utility_timeline,
    plot_cumulative_utility,
    plot_quality_vs_generation,
    plot_sensitivity
)


def print_separator(title: str = ""):
    """Print a formatted separator line."""
    print()
    print("=" * 70)
    if title:
        print(f"  {title}")
        print("=" * 70)


def print_rankings(results: list):
    """Print technology rankings to console."""
    print_separator("FINAL TECHNOLOGY RANKINGS (by Total Utility)")
    
    print(f"\n{'Rank':<6}{'Technology':<28}{'Total Utility':<15}{'Avg Quality':<12}{'Avg Gen.':<10}")
    print("-" * 70)
    
    for result in results:
        avg_q = sum(result["yearly_quality"].values()) / len(result["yearly_quality"])
        avg_g = sum(result["yearly_generation"].values()) / len(result["yearly_generation"])
        
        print(f"{result['rank']:<6}"
              f"{result['technology_name']:<28}"
              f"{result['total_utility']:<15.4f}"
              f"{avg_q:<12.3f}"
              f"{avg_g:<10.3f}")


def print_yearly_breakdown(results: list, top_n: int = 5):
    """Print yearly utility breakdown for top technologies."""
    print_separator(f"YEARLY UTILITY BREAKDOWN (Top {top_n} Technologies)")
    
    for result in results[:top_n]:
        print(f"\n{result['technology_name']} (Rank #{result['rank']})")
        print("-" * 50)
        print(f"{'Year':<10}{'Quality (Q)':<15}{'Generation (G)':<18}{'Utility (U)':<12}")
        
        for year in ANALYSIS_YEARS:
            if year in result["yearly_utility"]:
                Q = result["yearly_quality"][year]
                G = result["yearly_generation"][year]
                U = result["yearly_utility"][year]
                print(f"{year:<10}{Q:<15.3f}{G:<18.3f}{U:<12.3f}")


def print_model_summary():
    """Print model configuration summary."""
    print_separator("MODEL CONFIGURATION")
    
    print("\n📊 Criterion Weights:")
    print("-" * 40)
    for criterion, weight in DEFAULT_WEIGHTS.items():
        print(f"  {criterion.replace('_', ' ').title():<25} {weight:>6.1%}")
    
    print(f"\n⏱️  Time Horizon: {ANALYSIS_YEARS[0]} - {ANALYSIS_YEARS[-1]} ({len(ANALYSIS_YEARS)} periods)")
    print(f"📍 Geographic Scope: Germany (District Heating Focus)")
    print(f"🎯 Goal: Net Zero by 2050")


def print_interpretation():
    """Print diagram interpretation guide."""
    print_separator("DIAGRAM INTERPRETATION GUIDE")
    
    interpretations = {
        "1. Radar Charts (radar_charts.png)": 
            "Shows WHY each technology scores high or low across all criteria.\n"
            "   → Full coverage = balanced technology\n"
            "   → Spiky = specialized (strong/weak areas)",
        
        "2. Utility Timeline (utility_timeline.png)":
            "Shows how technologies evolve over time.\n"
            "   → Crossing lines = tipping points (ranking changes)\n"
            "   → Steep slopes = rapid improvement/decline",
        
        "3. Cumulative Utility (cumulative_utility.png)":
            "Final ranking for policy prioritization.\n"
            "   → Longer bars = higher priority\n"
            "   → Q̄/Ḡ labels show quality vs. scalability balance",
        
        "4. Trade-off Scatter (quality_generation_tradeoff.png)":
            "Reveals trade-off between quality and scalability.\n"
            "   → Top-right = IDEAL (high quality, high scale)\n"
            "   → Bubble size/color = CO₂ intensity",
        
        "5. Sensitivity Analysis (sensitivity_analysis.png)":
            "Shows ranking robustness to weight changes.\n"
            "   → Long bars = sensitive criteria (handle carefully)\n"
            "   → Short bars = robust to weight variations"
    }
    
    for title, description in interpretations.items():
        print(f"\n{title}")
        print(f"   {description}")


def main():
    """Main analysis execution."""
    # Output directory
    output_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("\n" + "🔥" * 35)
    print("  DISTRICT HEATING TECHNOLOGY RANKING MODEL (MCDA)")
    print("  Net Zero Transition Analysis | Germany | 2025-2050")
    print("🔥" * 35)
    
    # Print model configuration
    print_model_summary()
    
    # Create sample technologies
    print_separator("LOADING TECHNOLOGIES")
    technologies = create_sample_technologies()
    print(f"\nLoaded {len(technologies)} technologies:")
    for tech in technologies:
        print(f"  • {tech.name} ({tech.category})")
    
    # Load configuration
    config_path = os.path.join(output_dir, "config.yaml")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        print(f"Loaded configuration from {config_path}")
    except FileNotFoundError:
        print(f"Warning: {config_path} not found. Using defaults.")
        config = {}

    # Rank technologies via Dynamic Simulation
    print_separator("RUNNING DYNAMIC SCENARIO SIMULATION")
    print("\nApplying dynamic constraints:")
    print("  1. Fossil Fuel Ban (from Config)")
    print("  2. Workforce Limit (MW/year)")
    print("  3. Heat Demand Saturation")
    print("\nCalculating yearly utilities and total discounted utility...")
    
    # Run Simulation
    simulation_results = simulate_scenario(technologies, config, DEFAULT_WEIGHTS)
    
    # Process results into list for visualization compatibility
    # The visualization functions expect a list of result dicts, one per technology, containing 'yearly_utility' etc.
    # We need to aggregate the yearly simulation results back into a technology-centric view.
    
    results = []
    # Initialize result containers
    tech_results_map = {tech.id: {
        "technology_id": tech.id,
        "technology_name": tech.name,
        "yearly_quality": {},
        "yearly_generation": {},
        "yearly_utility": {},
        "yearly_new_installations": {}, # NEW
        "total_utility": 0.0
    } for tech in technologies}
    
    # Aggregate from simulation years
    # Calculate total utility (discounted sum)
    time_discount = 1.0 # Or read from config
    
    for year, year_results in simulation_results.items():
        year_idx = ANALYSIS_YEARS.index(year)
        alpha = time_discount ** year_idx
        
        for res in year_results:
            tid = res["technology_id"]
            if tid in tech_results_map:
                tech_results_map[tid]["yearly_quality"][year] = res["Q"]
                tech_results_map[tid]["yearly_generation"][year] = res["G"]
                tech_results_map[tid]["yearly_utility"][year] = res["U"]
                tech_results_map[tid]["yearly_new_installations"][year] = res.get("added_mw", 0.0) # Capture MW
                tech_results_map[tid]["total_utility"] += alpha * res["U"]
                
    # Convert map to list and sort
    results = list(tech_results_map.values())
    results.sort(key=lambda x: x["total_utility"], reverse=True)
    
    # Add Rank
    for i, res in enumerate(results):
        res["rank"] = i + 1
    
    # Print results
    print_rankings(results)
    print_yearly_breakdown(results, top_n=5)
    
    # Generate visualizations
    print_separator("GENERATING VISUALIZATIONS")
    print(f"\nOutput directory: {output_dir}")
    
    generate_all_visualizations(
        technologies=technologies,
        results=results,
        output_dir=output_dir,
        year=2050
    )
    
    # Print interpretation guide
    print_interpretation()
    
    # Final summary
    print_separator("SUMMARY")
    print(f"""
Key Findings:
  • Top Technology: {results[0]['technology_name']} (Utility: {results[0]['total_utility']:.4f})
  • Runner-up: {results[1]['technology_name']} (Utility: {results[1]['total_utility']:.4f})
  • Lowest Ranked: {results[-1]['technology_name']} (Utility: {results[-1]['total_utility']:.4f})

The multiplicative utility function (U = Q × G) ensures that technologies 
must excel in BOTH quality AND scalability to rank highly. This reflects
policy reality: a perfect technology without scale has limited impact.

Use the generated diagrams for seminar discussion and scenario exploration.
    """)
    
    print("=" * 70)
    print("  Analysis complete. Check output directory for visualization files.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
