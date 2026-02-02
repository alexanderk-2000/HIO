"""
District Heating Technology Utility Model (MCDA)
=================================================

A multi-criteria decision analysis model for ranking heat supply technologies
for Net Zero district heating by 2050.

Mathematical Foundation:
- Yearly utility: U_{t,y} = Q_{t,y} × G_{t,y}
- Total utility:  U_t = Σ_y α_y × U_{t,y}

Author: Energy Systems Modeling
Scope: Germany / Large cities (e.g., Berlin)
Time Horizon: 2025-2050 (5-year steps)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum


# =============================================================================
# ENUMERATIONS & CONSTANTS
# =============================================================================

class CriterionDimension(Enum):
    """The four main criteria dimensions for technology assessment."""
    TECHNOLOGICAL = "technological"
    ECONOMIC = "economic"
    ENVIRONMENTAL = "environmental"
    SOCIAL = "social"


# Default years for analysis (5-year steps from 2025 to 2050)
ANALYSIS_YEARS = [2025, 2030, 2035, 2040, 2045, 2050]

# Default criterion weights (must sum to 1.0)
# Rationale: Economic and Environmental weighted highest for Net Zero transition
DEFAULT_WEIGHTS = {
    "maturity": 0.10,        # Technological
    "flexibility": 0.08,     # Technological
    "reliability": 0.07,     # Technological
    "lcoh": 0.15,            # Economic (Levelized Cost of Heat)
    "capex": 0.15,           # Economic
    "co2_intensity": 0.30,   # Environmental (highest weight for Net Zero)
    "public_acceptance": 0.15  # Social
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class Criterion:
    """
    Represents a single evaluation criterion.
    
    Attributes:
        name: Identifier for the criterion
        dimension: Which of the 4 dimensions this belongs to
        weight: Importance weight (0-1)
        is_cost: If True, lower values are better (inverted normalization)
        min_value: Minimum possible value (for normalization)
        max_value: Maximum possible value (for normalization)
    """
    name: str
    dimension: CriterionDimension
    weight: float
    is_cost: bool = False
    min_value: float = 0.0
    max_value: float = 6.0  # Default for ordinal 0-6 scale


@dataclass
class YearlyTechnologyData:
    """
    Technology performance data for a specific year.
    
    All ordinal scores use 0-6 scale:
    0 = very poor/immature
    6 = excellent/fully mature
    """
    year: int
    
    # Technological criteria (0-6 ordinal scale)
    maturity: float         # Technology maturity level
    flexibility: float      # Operational flexibility (ramp rates, part-load)
    reliability: float      # System reliability / availability
    
    # Economic criteria (actual values)
    lcoh: float             # Levelized Cost of Heat (€/MWh)
    capex: float            # Capital expenditure (€/kW)
    
    # Environmental criteria
    co2_intensity: float    # kg CO2/MWh (0 = carbon neutral)
    
    # Social criteria (0-6 ordinal scale)
    public_acceptance: float
    
    # Generation potential
    realizable_generation: float  # TWh/year for Germany


@dataclass
class Technology:
    """
    A heat supply technology with performance data over time.
    
    Attributes:
        id: Unique identifier
        name: Human-readable name
        category: Technology category (e.g., "heat_pump", "boiler", "chp")
        yearly_data: Dictionary mapping years to YearlyTechnologyData
    """
    id: str
    name: str
    category: str
    yearly_data: Dict[int, YearlyTechnologyData] = field(default_factory=dict)


# =============================================================================
# NORMALIZATION FUNCTIONS
# =============================================================================

def normalize_ordinal(value: float, max_scale: float = 6.0) -> float:
    """
    Normalize ordinal score (0-6) to [0, 1].
    
    Linear normalization preserves the interval interpretation
    of ordinal scales commonly used in expert assessments.
    
    Args:
        value: Raw ordinal score
        max_scale: Maximum of the ordinal scale (default: 6)
    
    Returns:
        Normalized score in [0, 1]
    """
    return min(max(value / max_scale, 0.0), 1.0)


def normalize_cost(value: float, min_val: float, max_val: float) -> float:
    """
    Normalize cost criterion (lower is better).
    
    Uses inverted min-max normalization so that the lowest cost
    receives score 1.0 and highest cost receives score 0.0.
    
    Args:
        value: Raw cost value
        min_val: Minimum cost in the dataset
        max_val: Maximum cost in the dataset
    
    Returns:
        Normalized score in [0, 1] where higher is better
    """
    if max_val == min_val:
        return 1.0
    normalized = (value - min_val) / (max_val - min_val)
    return 1.0 - min(max(normalized, 0.0), 1.0)  # Invert: low cost = high score


def normalize_generation_saturating(
    g: float, 
    g_ref: float = 50.0
) -> float:
    """
    Normalize generation potential with saturating function.
    
    Uses exponential saturation: G = 1 - exp(-g/g_ref)
    
    Rationale:
    - Diminishing returns at large scales
    - First 10 TWh matters more than going from 100 to 110 TWh
    - Prevents overly large systems from dominating the ranking
    
    Args:
        g: Realizable generation (TWh/year)
        g_ref: Reference scale parameter (default: 50 TWh)
    
    Returns:
        Normalized generation utility in [0, 1]
    """
    return 1.0 - np.exp(-g / g_ref)


def normalize_generation_linear(
    g: float, 
    g_max: float = 100.0
) -> float:
    """
    Alternative: Linear normalization for generation.
    
    Use when linear scaling is appropriate (e.g., for policy scenarios
    where every TWh of low-carbon heat is equally valuable).
    
    Args:
        g: Realizable generation (TWh/year)
        g_max: Maximum expected generation for normalization
    
    Returns:
        Normalized generation utility in [0, 1]
    """
    return min(g / g_max, 1.0)


# =============================================================================
# UTILITY CALCULATION
# =============================================================================

def calculate_quality_score(
    data: YearlyTechnologyData,
    weights: Dict[str, float],
    lcoh_range: tuple = (30, 200),
    capex_range: tuple = (200, 2000),
    co2_range: tuple = (0, 400)
) -> float:
    """
    Calculate weighted quality score Q_{t,y} for a technology in a given year.
    
    Q = Σ_c w_c × q_c
    
    where w_c are criterion weights and q_c are normalized criterion scores.
    
    Args:
        data: YearlyTechnologyData for the technology
        weights: Dictionary of criterion weights
        lcoh_range: (min, max) for LCOH normalization
        capex_range: (min, max) for CAPEX normalization
        co2_range: (min, max) for CO2 intensity normalization
    
    Returns:
        Weighted quality score in [0, 1]
    """
    # Normalize each criterion
    scores = {
        # Technological (ordinal 0-6)
        "maturity": normalize_ordinal(data.maturity),
        "flexibility": normalize_ordinal(data.flexibility),
        "reliability": normalize_ordinal(data.reliability),
        
        # Economic (cost criteria - lower is better)
        "lcoh": normalize_cost(data.lcoh, lcoh_range[0], lcoh_range[1]),
        "capex": normalize_cost(data.capex, capex_range[0], capex_range[1]),
        
        # Environmental (lower CO2 is better)
        "co2_intensity": normalize_cost(data.co2_intensity, co2_range[0], co2_range[1]),
        
        # Social (ordinal 0-6)
        "public_acceptance": normalize_ordinal(data.public_acceptance),
    }
    
    # Calculate weighted sum
    quality_score = sum(
        weights.get(criterion, 0.0) * score 
        for criterion, score in scores.items()
    )
    
    return quality_score


def calculate_yearly_utility(
    data: YearlyTechnologyData,
    weights: Dict[str, float],
    g_ref: float = 50.0,
    use_saturating: bool = True,
    **normalization_ranges
) -> tuple:
    """
    Calculate yearly utility U_{t,y} = Q_{t,y} × G_{t,y}.
    
    The multiplicative structure ensures that technologies must perform
    well on BOTH quality AND generation potential. A technology with
    excellent quality but no scalability (or vice versa) will score poorly.
    
    Args:
        data: YearlyTechnologyData for the technology
        weights: Criterion weights
        g_ref: Reference generation for saturating normalization
        use_saturating: If True, use saturating normalization for generation
        **normalization_ranges: Optional overrides for normalization ranges
    
    Returns:
        Tuple of (quality_score, generation_utility, yearly_utility)
    """
    # Calculate quality score
    Q = calculate_quality_score(data, weights, **normalization_ranges)
    
    # Calculate normalized generation
    if use_saturating:
        G = normalize_generation_saturating(data.realizable_generation, g_ref)
    else:
        G = normalize_generation_linear(data.realizable_generation)
    
    # Multiplicative utility
    U = Q * G
    
    return Q, G, U


def calculate_total_utility(
    technology: Technology,
    weights: Dict[str, float],
    years: List[int] = None,
    time_discount: float = 1.0,
    **kwargs
) -> Dict:
    """
    Calculate total utility U_t = Σ_y α_y × U_{t,y} for a technology.
    
    Args:
        technology: Technology object with yearly data
        weights: Criterion weights
        years: List of years to consider (default: ANALYSIS_YEARS)
        time_discount: Annual discount factor (e.g., 0.95 for 5% discount)
        **kwargs: Additional arguments passed to calculate_yearly_utility
    
    Returns:
        Dictionary with:
        - yearly_quality: Dict[year, Q score]
        - yearly_generation: Dict[year, G score]
        - yearly_utility: Dict[year, U score]
        - total_utility: Discounted sum of yearly utilities
    """
    if years is None:
        years = ANALYSIS_YEARS
    
    result = {
        "technology_id": technology.id,
        "technology_name": technology.name,
        "yearly_quality": {},
        "yearly_generation": {},
        "yearly_utility": {},
        "total_utility": 0.0
    }
    
    for i, year in enumerate(years):
        if year not in technology.yearly_data:
            continue
        
        data = technology.yearly_data[year]
        Q, G, U = calculate_yearly_utility(data, weights, **kwargs)
        
        # Apply time discount factor: α_y = discount^(year_index)
        # For 5-year steps, we apply discount per step
        alpha = time_discount ** i
        
        result["yearly_quality"][year] = Q
        result["yearly_generation"][year] = G
        result["yearly_utility"][year] = U
        result["total_utility"] += alpha * U
    
    return result


def rank_technologies(
    technologies: List[Technology],
    weights: Dict[str, float] = None,
    **kwargs
) -> List[Dict]:
    """
    Rank all technologies by total utility.
    
    Args:
        technologies: List of Technology objects
        weights: Criterion weights (default: DEFAULT_WEIGHTS)
        **kwargs: Additional arguments for utility calculation
    
    Returns:
        List of result dictionaries, sorted by total_utility descending
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS
    
    results = []
    for tech in technologies:
        result = calculate_total_utility(tech, weights, **kwargs)
        results.append(result)
    
    # Sort by total utility (descending)
    results.sort(key=lambda x: x["total_utility"], reverse=True)
    
    # Add rank
    for i, result in enumerate(results):
        result["rank"] = i + 1
    
    return results


# =============================================================================
# SAMPLE DATA: GERMAN DISTRICT HEATING TECHNOLOGIES
# =============================================================================

# =============================================================================
# TECH CONSTANTS
# =============================================================================

# Full Load Hours (FLH) for capacity calculation (TWh -> MW)
TECH_FLH = {
    "hp_river": 3000,
    "hp_waste": 4000,
    "hp_deep_geo": 5000,
    "hp_shallow_geo": 2500,
    "hp_air": 2200,
    "solar_thermal": 900,
    "gas_boiler": 2000,  # Peak load
    "gas_chp": 3500
}


def simulate_scenario(
    technologies: List[Technology],
    config: Dict,
    weights: Dict[str, float]
) -> Dict[int, List[Dict]]:
    """
    Simulate the scenario year by year, applying dynamic constraints:
    1. Fossil Ban (Phase-out)
    2. Workforce Limit (MW capacity expansion)
    3. Heat Demand (Total generation cap)
    
    Args:
        technologies: List of Technology objects
        config: Configuration dictionary (loaded from yaml)
        weights: Criterion weights
        
    Returns:
        Dict mapping Year -> List of result dicts (ranked techs for that year)
    """
    years = ANALYSIS_YEARS
    fossil_ban_year = config.get("fossil_ban_year", 2045)
    fossil_techs = config.get("fossil_tech_list", ["gas_boiler", "gas_chp"])
    heat_demand_twh = config.get("heat_demand_twh", 32)
    
    # Workforce settings
    # Default to 400 MW if not specified
    install_limits = config.get("installation_limits", {}).get("install_limit_by_year", {})
    default_limit = 400
    
    # Track state
    results_by_year = {}
    prev_year_g_max = {tech.id: 0.0 for tech in technologies} # TWh
    fossil_ban_stocks = {} # tech_id -> capacity_at_ban_start
    
    for year in years:
        current_results = []
        
        # --- PASS 1: Base Potential & Fossil Ban ---
        temp_data = {} # tech_id -> {g_max, data, original_g}
        total_potential_twh = 0.0
        
        workforce_limit_mw = install_limits.get(year, default_limit)
        
        for tech in technologies:
            if year not in tech.yearly_data:
                continue
                
            data = tech.yearly_data[year]
            g_max = data.realizable_generation
            
            # Apply Fossil Ban Logic (Ban of NEW installations)
            # Existing capacity decays over lifetime (e.g. 25 years)
            if tech.id in fossil_techs:
                if year >= fossil_ban_year:
                    # Determine base capacity at the moment of ban
                    if tech.id not in fossil_ban_stocks:
                        # Only capture it once, the first time we hit >= ban_year
                        # Use the capacity from the PREVIOUS simulation step (stock)
                        # If ban is 2040, we take 2035 value.
                        fossil_ban_stocks[tech.id] = prev_year_g_max.get(tech.id, g_max)
                    
                    base_capacity = fossil_ban_stocks[tech.id]
                    lifetime = 25 # years
                    years_since_ban = year - fossil_ban_year
                    
                    # Linear Decay: Capacity = Base * (1 - age/lifetime)
                    decay_factor = max(0.0, 1.0 - (years_since_ban / lifetime))
                    
                    # Ensure we don't accidentally INCREASE if input data says so
                    decayed_g = base_capacity * decay_factor
                    g_max = min(g_max, decayed_g) # Take the stricter of data vs ban
                    
                    # If effectively zero
                    if g_max < 0.01: g_max = 0.0
                
            # (See block below for actual implementation)
            
            temp_data[tech.id] = {
                "g_max": g_max,
                "data": data,
                "tech_name": tech.name
            }
            total_potential_twh += g_max

        # --- PASS 2: Workforce Limit (MW) ---
        # Calculate required expansion in MW
        total_added_mw = 0.0
        tech_expansions_twh = {} # tech_id -> added TWh
        
        # We need the year difference to calculate annual rate constraint
        # For first year (2025), we assume a 5-year ramp up or raw check
        prev_year_val = years[years.index(year)-1] if year > years[0] else year-5
        year_diff = year - prev_year_val
        current_period_limit_mw = workforce_limit_mw * year_diff
        
        for tech in technologies:
            if tech.id not in temp_data: continue
            
            curr_g = temp_data[tech.id]["g_max"]
            prev_g = prev_year_g_max.get(tech.id, 0.0)
            
            if curr_g > prev_g:
                added_twh = curr_g - prev_g
                flh = TECH_FLH.get(tech.id, 2500)
                # TWh -> MWh -> MW: (TWh * 1e6) / FLH
                added_mw = (added_twh * 1e6) / flh
                
                total_added_mw += added_mw
                tech_expansions_twh[tech.id] = added_twh
        
        # Check Limit
        scaling_factor = 1.0
        if total_added_mw > current_period_limit_mw:
            scaling_factor = current_period_limit_mw / total_added_mw
            # print(f"  [Constraint] Year {year}: Workforce Limited! Scale: {scaling_factor:.2f} (Req: {total_added_mw:.0f} MW, Limit: {current_period_limit_mw:.0f} MW)")
            
        # --- PASS 3: Heat Demand Limit ---
        # If total potential > demand, we might need to scale down too?
        # Frontend logic: "demandScale = demand / yearTotalPotential"
        # We should apply constraints cumulatively.
        
        # First apply workforce scaling
        sum_g_after_workforce = 0.0
        constrained_g_map = {}
        
        for tech in technologies:
            if tech.id not in temp_data: continue
            
            curr_g = temp_data[tech.id]["g_max"]
            prev_g = prev_year_g_max.get(tech.id, 0.0)
            
            # Apply Workforce Constraint
            if tech.id in tech_expansions_twh:
                added_twh = tech_expansions_twh[tech.id]
                effective_added = added_twh * scaling_factor
                effective_g = prev_g + effective_added
            else:
                effective_g = curr_g # Decreasing or constant
            
            constrained_g_map[tech.id] = effective_g
            sum_g_after_workforce += effective_g
            
        # Now check Heat Demand
        demand_scale = 1.0
        if sum_g_after_workforce > heat_demand_twh:
            demand_scale = heat_demand_twh / sum_g_after_workforce
            # print(f"  [Constraint] Year {year}: Demand Saturated! Scale: {demand_scale:.2f}")

        # --- PASS 4: Final Calculation & Ranking ---
        for tech in technologies:
            if tech.id not in temp_data: continue
            
            # Final G Max
            final_g = constrained_g_map[tech.id] * demand_scale
            
            # Update state for next year
            prev_year_g_max[tech.id] = final_g
            
            # Calculate Utility with this constrained G
            # Note: We pass the *original* data to quality calc, but we should update
            # the pot_score if we want to be 100% exact with frontend.
            # Frontend: "newPotScore = getScore(..., finalGMax)"
            # For this backend model, Q depends on 'realizable_generation' inside data object.
            # We create a temporary data object with the constrained generation.
            
            original_data = temp_data[tech.id]["data"]
            
            # Create a copy/update of data for calculation
            # We assume Q calculation reads 'realizable_generation' directly?
            # Let's check calculate_yearly_utility... yes it uses data.realizable_generation for G.
            # But Q might depend on 'pot_score' which is ordinal.
            # Backend Q calc uses 'realizable_generation' IS NOT USED for Q currently in my check?
            # Let's check calculate_quality_score... 
            # It uses maturity, flexibility... NO 'potential_score' there! 
            # Wait, backend Q definition in 'calculate_quality_score' (line 213) does NOT seem to include 'potential' as a criterion?
            # Check DEFAULT_WEIGHTS (line 40): maturity, flexibility, reliability, lcoh, capex, co2, acceptance.
            # Correct. In this backend model, 'potential' is NOT part of Q. 
            # Potential IS 'G'.
            # So U = Q * G is strictly separated.
            # This simplifies things: We just need to use 'final_g' for the G part.
            
            # Make a temporary data object with updated generation
            # We can't easily deepcopy dataclass here without import, so we modify the arg passed
            # Actually, `calculate_yearly_utility` takes `data`.
            # We can just call the internal functions or create a dummy object.
            
            # Hack: modify the generation in the data object temporarily or use a proxy
            # Start with raw Q calculation
            Q = calculate_quality_score(original_data, weights)
            
            # Calculate G manually using final_g
            # Default saturating Ref is 50.0
            G = normalize_generation_saturating(final_g, g_ref=50.0)
            
            U = Q * G
            
            current_results.append({
                "technology_id": tech.id,
                "technology_name": tech.name,
                "year": year,
                "Q": Q,
                "G": G,
                "U": U,
                "g_max": final_g,
                "installed_gw": (final_g * 1000) / TECH_FLH.get(tech.id, 2500),
                "added_mw": tech_expansions_twh.get(tech.id, 0.0) * 1e6 / TECH_FLH.get(tech.id, 2500) * scaling_factor * demand_scale 
                            if tech.id in tech_expansions_twh else 0.0
            })
            
        # Rank for this year
        current_results.sort(key=lambda x: x["U"], reverse=True)
        # Add rank
        for i, res in enumerate(current_results):
            res["rank"] = i + 1
            
        results_by_year[year] = current_results

    return results_by_year


def create_sample_technologies() -> List[Technology]:
    """
    Create sample technology database for German district heating.
    
    Data reflects realistic trajectories for:
    - Technology maturity improvements
    - Cost reductions (learning curves)
    - CO2 intensity reductions (decarbonization)
    - Generation potential expansion
    
    Note: These are illustrative values for modeling purposes.
    Actual values should come from detailed scenario studies.
    """
    
    technologies = []
    
    # -------------------------------------------------------------------------
    # 1. Large-scale Air-Source Heat Pump
    # -------------------------------------------------------------------------
    hp_air = Technology(
        id="hp_air",
        name="Air-Source Heat Pump",
        category="heat_pump"
    )
    hp_air.yearly_data = {
        2025: YearlyTechnologyData(
            year=2025, maturity=4, flexibility=5, reliability=5,
            lcoh=80, capex=800, co2_intensity=120,  # Grid electricity ~400g/kWh, COP=3.3
            public_acceptance=5, realizable_generation=5
        ),
        2030: YearlyTechnologyData(
            year=2030, maturity=5, flexibility=5, reliability=5,
            lcoh=70, capex=700, co2_intensity=70,
            public_acceptance=5, realizable_generation=15
        ),
        2035: YearlyTechnologyData(
            year=2035, maturity=5, flexibility=5, reliability=6,
            lcoh=60, capex=600, co2_intensity=40,
            public_acceptance=5, realizable_generation=30
        ),
        2040: YearlyTechnologyData(
            year=2040, maturity=6, flexibility=5, reliability=6,
            lcoh=55, capex=550, co2_intensity=20,
            public_acceptance=5, realizable_generation=45
        ),
        2045: YearlyTechnologyData(
            year=2045, maturity=6, flexibility=6, reliability=6,
            lcoh=50, capex=500, co2_intensity=10,
            public_acceptance=5, realizable_generation=60
        ),
        2050: YearlyTechnologyData(
            year=2050, maturity=6, flexibility=6, reliability=6,
            lcoh=45, capex=450, co2_intensity=0,  # Carbon-neutral electricity
            public_acceptance=5, realizable_generation=80
        ),
    }
    technologies.append(hp_air)
    
    # -------------------------------------------------------------------------
    # 3. Deep Geothermal (Direct Use)
    # -------------------------------------------------------------------------
    geothermal_deep = Technology(
        id="geothermal_deep",
        name="Deep Geothermal",
        category="geothermal"
    )
    geothermal_deep.yearly_data = {
        2025: YearlyTechnologyData(
            year=2025, maturity=3, flexibility=2, reliability=5,
            lcoh=90, capex=1800, co2_intensity=20,
            public_acceptance=4, realizable_generation=2
        ),
        2030: YearlyTechnologyData(
            year=2030, maturity=4, flexibility=2, reliability=5,
            lcoh=75, capex=1500, co2_intensity=15,
            public_acceptance=4, realizable_generation=5
        ),
        2035: YearlyTechnologyData(
            year=2035, maturity=4, flexibility=3, reliability=5,
            lcoh=65, capex=1300, co2_intensity=10,
            public_acceptance=5, realizable_generation=10
        ),
        2040: YearlyTechnologyData(
            year=2040, maturity=5, flexibility=3, reliability=6,
            lcoh=55, capex=1100, co2_intensity=5,
            public_acceptance=5, realizable_generation=18
        ),
        2045: YearlyTechnologyData(
            year=2045, maturity=5, flexibility=3, reliability=6,
            lcoh=50, capex=1000, co2_intensity=2,
            public_acceptance=5, realizable_generation=25
        ),
        2050: YearlyTechnologyData(
            year=2050, maturity=6, flexibility=4, reliability=6,
            lcoh=45, capex=900, co2_intensity=0,
            public_acceptance=5, realizable_generation=35
        ),
    }
    technologies.append(geothermal_deep)
    
    # -------------------------------------------------------------------------
    # 4. Waste Heat Recovery (Industrial)
    # -------------------------------------------------------------------------
    waste_heat = Technology(
        id="waste_heat",
        name="Industrial Waste Heat",
        category="waste_heat"
    )
    waste_heat.yearly_data = {
        2025: YearlyTechnologyData(
            year=2025, maturity=5, flexibility=2, reliability=4,
            lcoh=40, capex=400, co2_intensity=30,  # Credited as waste
            public_acceptance=5, realizable_generation=8
        ),
        2030: YearlyTechnologyData(
            year=2030, maturity=5, flexibility=2, reliability=5,
            lcoh=35, capex=350, co2_intensity=20,
            public_acceptance=5, realizable_generation=12
        ),
        2035: YearlyTechnologyData(
            year=2035, maturity=5, flexibility=3, reliability=5,
            lcoh=32, capex=300, co2_intensity=10,
            public_acceptance=5, realizable_generation=15
        ),
        2040: YearlyTechnologyData(
            year=2040, maturity=6, flexibility=3, reliability=5,
            lcoh=30, capex=280, co2_intensity=5,
            public_acceptance=6, realizable_generation=18
        ),
        2045: YearlyTechnologyData(
            year=2045, maturity=6, flexibility=3, reliability=5,
            lcoh=28, capex=260, co2_intensity=2,
            public_acceptance=6, realizable_generation=20
        ),
        2050: YearlyTechnologyData(
            year=2050, maturity=6, flexibility=3, reliability=6,
            lcoh=25, capex=250, co2_intensity=0,
            public_acceptance=6, realizable_generation=22
        ),
    }
    technologies.append(waste_heat)
    
    # -------------------------------------------------------------------------
    # 5. Solar Thermal (Large-scale with storage)
    # -------------------------------------------------------------------------
    solar_thermal = Technology(
        id="solar_thermal",
        name="Solar Thermal",
        category="solar"
    )
    solar_thermal.yearly_data = {
        2025: YearlyTechnologyData(
            year=2025, maturity=4, flexibility=2, reliability=4,
            lcoh=60, capex=600, co2_intensity=15,
            public_acceptance=6, realizable_generation=2
        ),
        2030: YearlyTechnologyData(
            year=2030, maturity=5, flexibility=2, reliability=4,
            lcoh=50, capex=500, co2_intensity=10,
            public_acceptance=6, realizable_generation=5
        ),
        2035: YearlyTechnologyData(
            year=2035, maturity=5, flexibility=3, reliability=5,
            lcoh=45, capex=450, co2_intensity=5,
            public_acceptance=6, realizable_generation=10
        ),
        2040: YearlyTechnologyData(
            year=2040, maturity=5, flexibility=3, reliability=5,
            lcoh=40, capex=400, co2_intensity=2,
            public_acceptance=6, realizable_generation=15
        ),
        2045: YearlyTechnologyData(
            year=2045, maturity=6, flexibility=3, reliability=5,
            lcoh=35, capex=350, co2_intensity=0,
            public_acceptance=6, realizable_generation=20
        ),
        2050: YearlyTechnologyData(
            year=2050, maturity=6, flexibility=4, reliability=5,
            lcoh=30, capex=300, co2_intensity=0,
            public_acceptance=6, realizable_generation=25
        ),
    }
    technologies.append(solar_thermal)
    

    
    # -------------------------------------------------------------------------
    # 7. Natural Gas Boiler (Reference/Baseline)
    # -------------------------------------------------------------------------
    gas_boiler = Technology(
        id="gas_boiler",
        name="Gas Boiler",
        category="boiler"
    )
    gas_boiler.yearly_data = {
        2025: YearlyTechnologyData(
            year=2025, maturity=6, flexibility=6, reliability=6,
            lcoh=50, capex=200, co2_intensity=220,
            public_acceptance=3, realizable_generation=60
        ),
        2030: YearlyTechnologyData(
            year=2030, maturity=6, flexibility=6, reliability=6,
            lcoh=60, capex=200, co2_intensity=220,  # Higher CO2 price
            public_acceptance=2, realizable_generation=50
        ),
        2035: YearlyTechnologyData(
            year=2035, maturity=6, flexibility=6, reliability=6,
            lcoh=75, capex=200, co2_intensity=220,
            public_acceptance=2, realizable_generation=35
        ),
        2040: YearlyTechnologyData(
            year=2040, maturity=6, flexibility=6, reliability=6,
            lcoh=90, capex=200, co2_intensity=220,
            public_acceptance=1, realizable_generation=20
        ),
        2045: YearlyTechnologyData(
            year=2045, maturity=6, flexibility=6, reliability=6,
            lcoh=110, capex=200, co2_intensity=220,
            public_acceptance=1, realizable_generation=10
        ),
        2050: YearlyTechnologyData(
            year=2050, maturity=6, flexibility=6, reliability=6,
            lcoh=130, capex=200, co2_intensity=220,  # Carbon price impact
            public_acceptance=0, realizable_generation=5  # Phase-out
        ),
    }
    technologies.append(gas_boiler)
    
    # -------------------------------------------------------------------------
    # 8. Gas CHP (Combined Heat and Power)
    # -------------------------------------------------------------------------
    gas_chp = Technology(
        id="gas_chp",
        name="Gas CHP",
        category="chp"
    )
    gas_chp.yearly_data = {
        2025: YearlyTechnologyData(
            year=2025, maturity=6, flexibility=4, reliability=5,
            lcoh=55, capex=800, co2_intensity=180,  # Lower due to electricity credit
            public_acceptance=3, realizable_generation=40
        ),
        2030: YearlyTechnologyData(
            year=2030, maturity=6, flexibility=4, reliability=5,
            lcoh=65, capex=800, co2_intensity=180,
            public_acceptance=2, realizable_generation=35
        ),
        2035: YearlyTechnologyData(
            year=2035, maturity=6, flexibility=4, reliability=5,
            lcoh=80, capex=800, co2_intensity=180,
            public_acceptance=2, realizable_generation=25
        ),
        2040: YearlyTechnologyData(
            year=2040, maturity=6, flexibility=4, reliability=5,
            lcoh=95, capex=750, co2_intensity=180,
            public_acceptance=1, realizable_generation=15
        ),
        2045: YearlyTechnologyData(
            year=2045, maturity=6, flexibility=4, reliability=5,
            lcoh=110, capex=700, co2_intensity=180,
            public_acceptance=1, realizable_generation=8
        ),
        2050: YearlyTechnologyData(
            year=2050, maturity=6, flexibility=4, reliability=5,
            lcoh=130, capex=650, co2_intensity=180,
            public_acceptance=0, realizable_generation=3
        ),
    }
    technologies.append(gas_chp)
    
    # -------------------------------------------------------------------------
    # 9. River Water Heat Pump
    # -------------------------------------------------------------------------
    hp_river = Technology(
        id="hp_river",
        name="River Water Heat Pump",
        category="heat_pump"
    )
    hp_river.yearly_data = {
        2025: YearlyTechnologyData(
            year=2025, maturity=4, flexibility=4, reliability=5,
            lcoh=70, capex=900, co2_intensity=100,
            public_acceptance=5, realizable_generation=4
        ),
        2030: YearlyTechnologyData(
            year=2030, maturity=5, flexibility=4, reliability=5,
            lcoh=60, capex=800, co2_intensity=60,
            public_acceptance=5, realizable_generation=10
        ),
        2035: YearlyTechnologyData(
            year=2035, maturity=5, flexibility=4, reliability=5,
            lcoh=52, capex=700, co2_intensity=35,
            public_acceptance=5, realizable_generation=20
        ),
        2040: YearlyTechnologyData(
            year=2040, maturity=6, flexibility=5, reliability=6,
            lcoh=45, capex=600, co2_intensity=18,
            public_acceptance=5, realizable_generation=30
        ),
        2045: YearlyTechnologyData(
            year=2045, maturity=6, flexibility=5, reliability=6,
            lcoh=40, capex=550, co2_intensity=8,
            public_acceptance=5, realizable_generation=40
        ),
        2050: YearlyTechnologyData(
            year=2050, maturity=6, flexibility=5, reliability=6,
            lcoh=35, capex=500, co2_intensity=0,
            public_acceptance=5, realizable_generation=55
        ),
    }
    technologies.append(hp_river)
    
    return technologies


# =============================================================================
# SENSITIVITY ANALYSIS
# =============================================================================

def run_sensitivity_analysis(
    technologies: List[Technology],
    base_weights: Dict[str, float] = None,
    weight_variations: Dict[str, List[float]] = None
) -> Dict:
    """
    Run sensitivity analysis by varying criterion weights.
    
    Args:
        technologies: List of technologies to analyze
        base_weights: Base case weights (default: DEFAULT_WEIGHTS)
        weight_variations: Dict mapping criterion name to list of alternative weights
    
    Returns:
        Dictionary with rankings for each weight scenario
    """
    if base_weights is None:
        base_weights = DEFAULT_WEIGHTS.copy()
    
    if weight_variations is None:
        # Default: vary CO2 weight from 0.1 to 0.5
        weight_variations = {
            "co2_intensity": [0.10, 0.20, 0.30, 0.40, 0.50]
        }
    
    results = {"base": rank_technologies(technologies, base_weights)}
    
    for criterion, variations in weight_variations.items():
        for new_weight in variations:
            # Create modified weights
            modified_weights = base_weights.copy()
            old_weight = modified_weights[criterion]
            delta = new_weight - old_weight
            
            # Redistribute delta across other weights proportionally
            other_sum = sum(w for c, w in modified_weights.items() if c != criterion)
            
            for c in modified_weights:
                if c == criterion:
                    modified_weights[c] = new_weight
                else:
                    modified_weights[c] -= delta * (modified_weights[c] / other_sum)
            
            scenario_name = f"{criterion}_{new_weight:.2f}"
            results[scenario_name] = rank_technologies(technologies, modified_weights)
    
    return results


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Create sample technologies
    technologies = create_sample_technologies()
    
    print("=" * 60)
    print("DISTRICT HEATING TECHNOLOGY RANKING MODEL")
    print("=" * 60)
    print()
    
    # Rank technologies
    rankings = rank_technologies(technologies)
    
    print("FINAL RANKINGS (by Total Utility)")
    print("-" * 60)
    for result in rankings:
        print(f"{result['rank']:2d}. {result['technology_name']:25s}  "
              f"Total Utility: {result['total_utility']:.4f}")
    
    print()
    print("YEARLY UTILITY BREAKDOWN")
    print("-" * 60)
    
    for result in rankings[:3]:  # Top 3
        print(f"\n{result['technology_name']}:")
        for year in ANALYSIS_YEARS:
            if year in result['yearly_utility']:
                Q = result['yearly_quality'][year]
                G = result['yearly_generation'][year]
                U = result['yearly_utility'][year]
                print(f"  {year}: Q={Q:.3f}, G={G:.3f}, U={U:.3f}")
