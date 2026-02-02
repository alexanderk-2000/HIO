"""
Visualization Module for District Heating MCDA Model
=====================================================

This module provides plotting functions for analyzing and presenting
technology rankings for Net Zero district heating systems.

Diagrams:
1. Radar Chart - Technology score breakdown by criteria
2. Line Chart - Utility dynamics over time (2025-2050)
3. Bar Chart - Cumulative utility rankings
4. Scatter Plot - Generation vs. Quality trade-off
5. Tornado Chart - Sensitivity analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from typing import List, Dict, Optional
import warnings

# Import from core model
from heat_supply_model import (
    Technology, YearlyTechnologyData, 
    calculate_quality_score, normalize_ordinal, normalize_cost,
    ANALYSIS_YEARS, DEFAULT_WEIGHTS
)


# =============================================================================
# STYLE CONFIGURATION
# =============================================================================

# Color palette for technologies (colorblind-friendly)
TECH_COLORS = {
    "hp_air": "#1f77b4",        # Blue
    "hp_river": "#17becf",      # Cyan
    "geothermal_deep": "#9467bd", # Purple
    "waste_heat": "#8c564b",    # Brown
    "solar_thermal": "#ff7f0e", # Orange

    "gas_boiler": "#7f7f7f",    # Gray
    "gas_chp": "#bcbd22",       # Yellow-green
}

# Default plot style
plt.style.use('seaborn-v0_8-whitegrid')


def get_tech_color(tech_id: str) -> str:
    """Get color for a technology, with fallback."""
    return TECH_COLORS.get(tech_id, "#333333")





# =============================================================================
# 2. LINE CHART - Utility Over Time
# =============================================================================

def plot_utility_timeline(
    results: List[Dict],
    years: List[int] = None,
    figsize: tuple = (12, 7),
    save_path: str = None
) -> plt.Figure:
    """
    Plot yearly utility U_{t,y} over time for all technologies.
    
    Purpose: Shows dynamic evolution and identifies tipping points where
    technologies overtake each other in the ranking.
    
    Args:
        results: List of ranking result dictionaries from rank_technologies()
        years: Years to plot (default: ANALYSIS_YEARS)
        figsize: Figure dimensions
        save_path: If provided, save figure to this path
    
    Returns:
        matplotlib Figure object
    """
    if years is None:
        years = ANALYSIS_YEARS
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for result in results:
        tech_id = result["technology_id"]
        tech_name = result["technology_name"]
        color = get_tech_color(tech_id)
        
        # Extract yearly utility values
        utilities = [result["yearly_utility"].get(y, np.nan) for y in years]
        
        ax.plot(years, utilities, 'o-', linewidth=2.5, markersize=8,
                label=tech_name, color=color)
    
    # Styling
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Yearly Utility $U_{t,y}$', fontsize=12)
    ax.set_title('Technology Utility Over Time (2025-2050)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(years)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, None)
    
    # Add annotations for key years
    ax.axvline(x=2035, color='gray', linestyle='--', alpha=0.5)
    ax.text(2035, ax.get_ylim()[1]*0.95, '2035 Target', 
            ha='center', fontsize=9, color='gray')
    
    ax.axvline(x=2045, color='gray', linestyle='--', alpha=0.5)
    ax.text(2045, ax.get_ylim()[1]*0.95, 'Near Net Zero', 
            ha='center', fontsize=9, color='gray')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved utility timeline to: {save_path}")
    
    return fig


# =============================================================================
# 3. BAR CHART - Cumulative Utility
# =============================================================================

def plot_cumulative_utility(
    results: List[Dict],
    figsize: tuple = (12, 7),
    save_path: str = None,
    show_components: bool = True
) -> plt.Figure:
    """
    Bar chart of total utility U_t for technology ranking.
    
    Purpose: Provides final ranking for prioritization and policy decisions.
    Optionally shows quality vs. generation contribution breakdown.
    
    Args:
        results: List of ranking result dictionaries (sorted by utility)
        figsize: Figure dimensions
        save_path: If provided, save figure to this path
        show_components: If True, show stacked breakdown
    
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Sort by total utility (should already be sorted)
    sorted_results = sorted(results, key=lambda x: x["total_utility"], reverse=True)
    
    names = [r["technology_name"] for r in sorted_results]
    utilities = [r["total_utility"] for r in sorted_results]
    colors = [get_tech_color(r["technology_id"]) for r in sorted_results]
    
    # Create bars
    bars = ax.barh(names, utilities, color=colors, edgecolor='white', linewidth=1.5)
    
    # Add value labels
    for bar, utility in zip(bars, utilities):
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                f'{utility:.3f}', ha='left', va='center', fontsize=10)
    
    # Calculate and display average quality/generation (for interpretation)
    if show_components:
        # Add text annotations for Q and G averages
        for i, result in enumerate(sorted_results):
            avg_q = np.mean(list(result["yearly_quality"].values()))
            avg_g = np.mean(list(result["yearly_generation"].values()))
            ax.text(0.01, i, f'Q̄={avg_q:.2f} Ḡ={avg_g:.2f}', 
                   ha='left', va='center', fontsize=8, color='white', fontweight='bold')
    
    # Styling
    ax.set_xlabel('Total Utility $U_t$', fontsize=12)
    ax.set_title('Technology Ranking: Cumulative Utility (2025-2050)', 
                 fontsize=14, fontweight='bold')
    ax.invert_yaxis()  # Highest rank at top
    ax.grid(axis='x', alpha=0.3)
    
    # Add rank numbers
    for i, name in enumerate(names):
        ax.text(-0.02, i, f'#{i+1}', ha='right', va='center', 
                fontsize=10, fontweight='bold', color='gray')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved cumulative utility chart to: {save_path}")
    
    return fig


# =============================================================================
# 4. SCATTER PLOT - Generation vs. Quality Trade-off
# =============================================================================

def plot_quality_vs_generation(
    technologies: List[Technology],
    results: List[Dict],
    year: int = 2050,
    figsize: tuple = (12, 8),
    save_path: str = None
) -> plt.Figure:
    """
    Scatter plot of Quality vs. Cumulative Generation with CO₂ as bubble size.
    
    Purpose: Reveals trade-offs between technology quality and scalability.
    Helps identify:
    - High-quality but low-scale technologies (top-left)
    - Scalable but lower-quality options (bottom-right)
    - Ideal technologies (top-right)
    - CO₂ intensity (bubble size shows environmental impact)
    
    Args:
        technologies: List of Technology objects
        results: Ranking results for quality scores
        year: Year for snapshot (affects quality score)
        figsize: Figure dimensions
        save_path: If provided, save figure to this path
    
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Prepare data
    for tech, result in zip(technologies, results):
        if year not in tech.yearly_data:
            continue
        
        data = tech.yearly_data[year]
        
        # Quality score (average across years or specific year)
        quality = result["yearly_quality"].get(year, 0)
        
        # Cumulative generation potential
        cumulative_gen = sum(
            tech.yearly_data[y].realizable_generation 
            for y in ANALYSIS_YEARS if y in tech.yearly_data
        )
        
        # CO₂ intensity for bubble size (normalized)
        co2 = data.co2_intensity
        bubble_size = 100 + co2 * 2  # Scale for visibility
        
        # Color by CO₂ intensity (use colormap)
        color = get_tech_color(tech.id)
        
        # Plot bubble
        scatter = ax.scatter(quality, cumulative_gen, s=bubble_size,
                           c=[co2], cmap='RdYlGn_r', vmin=0, vmax=250,
                           alpha=0.7, edgecolors='black', linewidths=1.5)
        
        # Add label
        ax.annotate(tech.name, (quality, cumulative_gen),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, fontweight='bold')
    
    # Colorbar for CO₂ intensity
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label('CO₂ Intensity (kg CO₂/MWh)', fontsize=10)
    
    # Add quadrant labels
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(y=150, color='gray', linestyle='--', alpha=0.5)
    
    # Quadrant annotations
    ax.text(0.2, 250, 'Low Quality\nHigh Scale', ha='center', va='center',
           fontsize=10, alpha=0.5, style='italic')
    ax.text(0.8, 250, 'High Quality\nHigh Scale\n(IDEAL)', ha='center', va='center',
           fontsize=10, alpha=0.7, fontweight='bold', color='green')
    ax.text(0.2, 50, 'Low Quality\nLow Scale\n(AVOID)', ha='center', va='center',
           fontsize=10, alpha=0.7, fontweight='bold', color='red')
    ax.text(0.8, 50, 'High Quality\nLow Scale', ha='center', va='center',
           fontsize=10, alpha=0.5, style='italic')
    
    # Styling
    ax.set_xlabel(f'Quality Score Q(t,{year})', fontsize=12)
    ax.set_ylabel('Cumulative Generation Potential (TWh, 2025-2050)', fontsize=12)
    ax.set_title(f'Technology Trade-offs: Quality vs. Scalability ({year})',
                fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3)
    
    # Add bubble size legend
    legend_sizes = [50, 100, 200]
    legend_labels = ['0', '100', '200+ kg CO₂/MWh']
    for size, label in zip([100, 300, 500], legend_labels):
        ax.scatter([], [], s=size, c='gray', alpha=0.5, 
                  label=f'CO₂: {label}', edgecolors='black')
    ax.legend(loc='lower right', title='Bubble Size', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved trade-off scatter to: {save_path}")
    
    return fig


# =============================================================================
# 5. SENSITIVITY ANALYSIS - Tornado Chart
# =============================================================================

def plot_sensitivity(
    technologies: List[Technology],
    base_weights: Dict[str, float] = None,
    criteria_to_vary: List[str] = None,
    variation_range: tuple = (-0.15, 0.15),
    figsize: tuple = (12, 8),
    save_path: str = None
) -> plt.Figure:
    """
    Tornado chart showing ranking sensitivity to weight changes.
    
    Purpose: Demonstrates robustness of rankings. Shows how the top-ranked
    technology's utility changes when criterion weights are varied.
    
    Args:
        technologies: List of Technology objects
        base_weights: Base case weights (default: DEFAULT_WEIGHTS)
        criteria_to_vary: List of criteria to test (default: all main criteria)
        variation_range: (min_delta, max_delta) for weight variation
        figsize: Figure dimensions
        save_path: If provided, save figure to this path
    
    Returns:
        matplotlib Figure object
    """
    from heat_supply_model import rank_technologies
    
    if base_weights is None:
        base_weights = DEFAULT_WEIGHTS.copy()
    
    if criteria_to_vary is None:
        criteria_to_vary = ["co2_intensity", "lcoh", "capex", "public_acceptance", 
                           "maturity", "reliability", "flexibility"]
    
    # Get base case results
    base_results = rank_technologies(technologies, base_weights)
    base_top = base_results[0]["technology_name"]
    base_utility = base_results[0]["total_utility"]
    
    # Test each criterion variation
    sensitivity_data = []
    
    for criterion in criteria_to_vary:
        if criterion not in base_weights:
            continue
        
        base_w = base_weights[criterion]
        
        # Test low and high variations
        results_range = []
        for delta in [variation_range[0], variation_range[1]]:
            new_w = max(0.01, min(0.5, base_w + delta))
            
            # Adjust other weights proportionally
            modified_weights = base_weights.copy()
            adjustment = new_w - base_w
            other_sum = sum(w for c, w in base_weights.items() if c != criterion)
            
            for c in modified_weights:
                if c == criterion:
                    modified_weights[c] = new_w
                else:
                    modified_weights[c] -= adjustment * (modified_weights[c] / other_sum)
                    modified_weights[c] = max(0.01, modified_weights[c])
            
            # Re-rank
            new_results = rank_technologies(technologies, modified_weights)
            new_utility = new_results[0]["total_utility"]
            results_range.append(new_utility)
        
        sensitivity_data.append({
            "criterion": criterion,
            "base_weight": base_w,
            "low_utility": results_range[0],
            "high_utility": results_range[1],
            "swing": results_range[1] - results_range[0]
        })
    
    # Sort by swing (impact)
    sensitivity_data.sort(key=lambda x: abs(x["swing"]), reverse=True)
    
    # Create tornado plot
    fig, ax = plt.subplots(figsize=figsize)
    
    criteria_labels = [d["criterion"].replace("_", " ").title() 
                       for d in sensitivity_data]
    
    # Plot bars
    y_pos = np.arange(len(sensitivity_data))
    
    for i, data in enumerate(sensitivity_data):
        low = data["low_utility"] - base_utility
        high = data["high_utility"] - base_utility
        
        # Draw bar from low to high
        ax.barh(i, high - low, left=low, height=0.6, 
               color='steelblue' if data["swing"] > 0 else 'coral',
               edgecolor='black', alpha=0.7)
        
        # Add weight info
        ax.text(high + 0.002 if high > 0 else low - 0.002, i,
               f'w={data["base_weight"]:.0%}', 
               ha='left' if high > 0 else 'right',
               va='center', fontsize=8)
    
    # Reference line at base utility
    ax.axvline(x=0, color='black', linewidth=2)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(criteria_labels, fontsize=10)
    ax.set_xlabel(f'Change in Top Technology Utility (from base: {base_utility:.3f})', 
                 fontsize=11)
    ax.set_title(f'Sensitivity Analysis: Weight Variation ±{abs(variation_range[0]):.0%}\n'
                f'Base Top Technology: {base_top}',
                fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add interpretation text
    ax.text(0.02, -0.12, 
           'Longer bars = Higher sensitivity to weight changes\n'
           'Blue = Positive impact when weight increases | Red = Negative impact',
           transform=ax.transAxes, fontsize=9, alpha=0.7,
           verticalalignment='top', style='italic')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved sensitivity analysis to: {save_path}")
    
    return fig


# =============================================================================
# 6. NEW INSTALLATIONS - Stacked Bar Chart
# =============================================================================

def plot_new_installations(
    results: List[Dict],
    figsize: tuple = (12, 7),
    save_path: str = None
) -> plt.Figure:
    """
    Stacked bar chart of NEW installations per period (MW).
    
    Purpose: Shows how the workforce budget (e.g., 2000 MW per 5-year period)
    is distributed among technologies.
    
    Args:
        results: List of ranking result dictionaries
        figsize: Figure dimensions
        save_path: If provided, save figure to this path
    
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Check if 'yearly_new_installations' exists in results
    # If not, we can't plot.
    if not results or "yearly_new_installations" not in results[0]:
        print("Warning: No new installation data found for plotting.")
        return fig
        
    years = sorted(list(results[0]["yearly_new_installations"].keys()))
    tech_ids = [r["technology_id"] for r in results]
    tech_names = [r["technology_name"] for r in results]
    
    # Prepare data for stacking
    # We need a matrix: rows = periods (years), cols = technologies
    # But pyplot.bar 'bottom' needs iteration by tech.
    
    bottoms = np.zeros(len(years))
    
    for result in results:
        tech_id = result["technology_id"]
        tech_name = result["technology_name"]
        color = get_tech_color(tech_id)
        
        values = [result["yearly_new_installations"].get(y, 0.0) for y in years]
        
        ax.bar(years, values, bottom=bottoms, width=3.5, # slightly narrower than 5y gap
               label=tech_name, color=color, edgecolor='white', alpha=0.9)
        
        bottoms += np.array(values)
        
    # Styling
    ax.set_xlabel('Period Ending Year', fontsize=12)
    ax.set_ylabel('New Installed Capacity (MW / Period)', fontsize=12)
    ax.set_title('New Installations per Period (Workforce Limit Analysis)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(years)
    
    # Add limit line (approximate) - user has 400 MW/year -> 2000 MW/5years
    # We can assume 5 year steps.
    ax.axhline(y=2000, color='red', linestyle='--', linewidth=2, label='Limit (~400 MW/a)')
    
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved new installations chart to: {save_path}")
    
    return fig


# =============================================================================
# COMBINED VISUALIZATION FUNCTION
# =============================================================================

def generate_all_visualizations(
    technologies: List[Technology],
    results: List[Dict],
    output_dir: str = ".",
    year: int = 2050
) -> Dict[str, plt.Figure]:
    """
    Generate standard visualizations, including New Installations.
    """
    import os
    
    figures = {}
    
    # 1. New Installations (REPLACING OLD CAPACITY LOGIC)
    print("Generating new installations chart...")
    figures["installations"] = plot_new_installations(
        results,
        save_path=os.path.join(output_dir, "new_installations.png")
    )
    
    # 2. Radar Chart
    print("Generating radar chart...")
    figures["radar"] = plot_radar_chart(
        technologies, year=year,
        save_path=os.path.join(output_dir, "radar_charts.png")
    )
    
    # 2. Utility Timeline
    print("Generating utility timeline...")
    figures["timeline"] = plot_utility_timeline(
        results,
        save_path=os.path.join(output_dir, "utility_timeline.png")
    )
    
    # 3. Cumulative Utility Bar Chart
    print("Generating cumulative utility chart...")
    figures["bar"] = plot_cumulative_utility(
        results,
        save_path=os.path.join(output_dir, "cumulative_utility.png")
    )
    
    # 4. Quality vs Generation Scatter
    print("Generating trade-off scatter plot...")
    figures["scatter"] = plot_quality_vs_generation(
        technologies, results, year=year,
        save_path=os.path.join(output_dir, "quality_generation_tradeoff.png")
    )
    
    # 5. Sensitivity Analysis
    print("Generating sensitivity analysis...")
    figures["sensitivity"] = plot_sensitivity(
        technologies,
        save_path=os.path.join(output_dir, "sensitivity_analysis.png")
    )
    
    print(f"\nAll visualizations saved to: {output_dir}")
    
    return figures


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    from heat_supply_model import create_sample_technologies, rank_technologies
    
    # Create sample data
    technologies = create_sample_technologies()
    results = rank_technologies(technologies)
    
    # Generate all visualizations
    figures = generate_all_visualizations(technologies, results, year=2050)
    
    # Show plots
    plt.show()
