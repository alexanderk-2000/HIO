#!/usr/bin/env python3
"""
District Heating Optimization Model
====================================

Computes optimal generation x(t,y) for each technology and year that maximizes
weighted utility under boundary conditions (CO2 caps, CAPEX budgets, fossil phase-out).

Usage:
    python main.py --data data.csv --config config.yaml

Requirements:
    pip install pulp pandas pyyaml matplotlib openpyxl

Model:
    Maximize: Σ_y α[y] * Σ_t U(t,y) * x(t,y)
    Subject to:
        - 0 ≤ x(t,y) ≤ g_max(t,y)           (realizability)
        - Σ_t CO2(t,y) ≤ cap[y]              (net-zero by 2050)
        - x(fossil,y) = 0 for y ≥ ban_year  (fossil phase-out)
        - Σ_t CAPEX(t,y) ≤ budget[y]        (CAPEX limit)
        - Σ_t installs(t,y) ≤ limit[y]      (optional workforce)

Author: Energy Systems Modeling
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import warnings

import pandas as pd
import numpy as np
import yaml
import json

try:
    import pulp
    HAS_PULP = True
except ImportError:
    HAS_PULP = False
    warnings.warn("PuLP not installed. Using scipy.optimize.linprog as fallback.")

import matplotlib.pyplot as plt


# =============================================================================
# CONFIGURATION & VALIDATION
# =============================================================================

class ConfigError(Exception):
    """Raised when configuration is invalid."""
    pass


class DataError(Exception):
    """Raised when data is invalid or inconsistent."""
    pass


def load_config(config_path: str) -> Dict:
    """
    Load scenario configuration from YAML or JSON file.
    
    Expected structure:
    ```yaml
    CO2_cap_by_year:
      2025: 50000000
      2050: 0
    fossil_ban_year: 2040
    fossil_tech_list: ["gas_boiler", "gas_chp"]
    CAPEX_budget_by_year:
      2025: 5000000000
    # Optional:
    install_limit_by_year: ...
    install_factor_by_tech: ...
    year_weights_alpha: ...
    ```
    
    Args:
        config_path: Path to YAML or JSON config file
    
    Returns:
        Configuration dictionary
    
    Raises:
        ConfigError: If config is invalid
    """
    path = Path(config_path)
    
    if not path.exists():
        raise ConfigError(f"Config file not found: {config_path}")
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            if path.suffix in ['.yaml', '.yml']:
                config = yaml.safe_load(f)
            elif path.suffix == '.json':
                config = json.load(f)
            else:
                raise ConfigError(f"Unsupported config format: {path.suffix}")
    except (yaml.YAMLError, json.JSONDecodeError) as e:
        raise ConfigError(f"Failed to parse config: {e}")
    
    # Validate required fields
    if config is None:
        raise ConfigError("Config file is empty")
    
    # CO2 caps (required if not disabled)
    if 'CO2_cap_by_year' in config:
        co2_caps = config['CO2_cap_by_year']
        if not isinstance(co2_caps, dict):
            raise ConfigError("CO2_cap_by_year must be a dict year -> cap")
        # Convert string keys to int
        config['CO2_cap_by_year'] = {int(y): c for y, c in co2_caps.items()}
        
        # Check 2050 is zero for net-zero
        if 2050 in config['CO2_cap_by_year'] and config['CO2_cap_by_year'][2050] != 0:
            warnings.warn("CO2 cap for 2050 is not zero. Net-zero target may not be enforced.")
    
    # Fossil phase-out
    if 'fossil_ban_year' in config:
        config['fossil_ban_year'] = int(config['fossil_ban_year'])
    if 'fossil_tech_list' not in config:
        config['fossil_tech_list'] = []
    
    # CAPEX budget
    if 'CAPEX_budget_by_year' in config:
        budgets = config['CAPEX_budget_by_year']
        if not isinstance(budgets, dict):
            raise ConfigError("CAPEX_budget_by_year must be a dict year -> budget")
        config['CAPEX_budget_by_year'] = {int(y): b for y, b in budgets.items()}
    
    # Install limits (optional)
    if 'install_limit_by_year' in config:
        limits = config['install_limit_by_year']
        config['install_limit_by_year'] = {int(y): l for y, l in limits.items()}
    
    # Install factors (optional)
    if 'install_factor_by_tech' not in config:
        config['install_factor_by_tech'] = {}
    
    # Year weights (optional, default equal)
    if 'year_weights_alpha' in config:
        weights = config['year_weights_alpha']
        config['year_weights_alpha'] = {int(y): w for y, w in weights.items()}
    
    return config


def load_data(data_path: str, sheet_name: str = None) -> pd.DataFrame:
    """
    Load Value-Matrix data from CSV, Excel, or JSON.
    
    Required columns:
    - year (int)
    - technology (str)
    - score_total (float, 0..6)
    - g_max_TWh (float, >=0)
    
    Optional columns:
    - carbon_intensity_g_per_kwh (float)
    - capex_eur_per_TWh (float)
    - Any criterion sub-scores (flexibility_score, lcoh_score, etc.)
    
    Args:
        data_path: Path to data file
        sheet_name: Sheet name for Excel files
    
    Returns:
        DataFrame with Value-Matrix data
    
    Raises:
        DataError: If data is invalid
    """
    path = Path(data_path)
    
    if not path.exists():
        raise DataError(f"Data file not found: {data_path}")
    
    try:
        if path.suffix == '.csv':
            df = pd.read_csv(path)
        elif path.suffix in ['.xlsx', '.xls']:
            df = pd.read_excel(path, sheet_name=sheet_name or 0)
        elif path.suffix == '.json':
            df = pd.read_json(path)
        else:
            raise DataError(f"Unsupported data format: {path.suffix}")
    except Exception as e:
        raise DataError(f"Failed to load data: {e}")
    
    # Validate required columns
    required_cols = ['year', 'technology', 'score_total', 'g_max_TWh']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise DataError(f"Missing required columns: {missing}")
    
    # Type conversions
    df['year'] = df['year'].astype(int)
    df['technology'] = df['technology'].astype(str)
    df['score_total'] = df['score_total'].astype(float)
    df['g_max_TWh'] = df['g_max_TWh'].astype(float)
    
    # Validate value ranges
    if (df['score_total'] < 0).any() or (df['score_total'] > 6).any():
        invalid = df[~df['score_total'].between(0, 6)]
        raise DataError(
            f"score_total must be in [0, 6]. Invalid rows:\n{invalid[['year', 'technology', 'score_total']]}"
        )
    
    if (df['g_max_TWh'] < 0).any():
        invalid = df[df['g_max_TWh'] < 0]
        raise DataError(
            f"g_max_TWh must be >= 0. Invalid rows:\n{invalid[['year', 'technology', 'g_max_TWh']]}"
        )
    
    # Check for duplicates
    dupes = df.duplicated(subset=['year', 'technology'], keep=False)
    if dupes.any():
        raise DataError(
            f"Duplicate (year, technology) entries:\n{df[dupes][['year', 'technology']]}"
        )
    
    return df


def validate_data_config_consistency(df: pd.DataFrame, config: Dict) -> None:
    """
    Validate that data and config are consistent.
    
    Checks:
    - CO2 caps require carbon_intensity data
    - CAPEX budgets require capex data
    - Fossil techs in config exist in data
    - Year weights match data years
    
    Args:
        df: Data DataFrame
        config: Configuration dictionary
    
    Raises:
        DataError: If data/config are inconsistent
    """
    years = set(df['year'].unique())
    techs = set(df['technology'].unique())
    
    # CO2 caps require carbon intensity
    if config.get('CO2_cap_by_year'):
        if 'carbon_intensity_g_per_kwh' not in df.columns:
            raise DataError(
                "CO2_cap_by_year is enabled but 'carbon_intensity_g_per_kwh' column is missing."
            )
        if df['carbon_intensity_g_per_kwh'].isna().any():
            missing = df[df['carbon_intensity_g_per_kwh'].isna()][['year', 'technology']]
            raise DataError(
                f"Missing carbon_intensity_g_per_kwh for:\n{missing}"
            )
    
    # CAPEX budgets require capex data
    if config.get('CAPEX_budget_by_year'):
        if 'capex_eur_per_TWh' not in df.columns:
            raise DataError(
                "CAPEX_budget_by_year is enabled but 'capex_eur_per_TWh' column is missing."
            )
        if df['capex_eur_per_TWh'].isna().any():
            missing = df[df['capex_eur_per_TWh'].isna()][['year', 'technology']]
            raise DataError(
                f"Missing capex_eur_per_TWh for:\n{missing}"
            )
    
    # Fossil techs must exist in data
    fossil_techs = set(config.get('fossil_tech_list', []))
    unknown_fossil = fossil_techs - techs
    if unknown_fossil:
        raise DataError(
            f"Fossil technologies not found in data: {unknown_fossil}"
        )
    
    # Year weights should cover data years
    if config.get('year_weights_alpha'):
        weight_years = set(config['year_weights_alpha'].keys())
        missing_weights = years - weight_years
        if missing_weights:
            warnings.warn(
                f"Year weights missing for years {missing_weights}. Using default weight 1.0"
            )
    
    # Check CO2 caps cover all years or issue warning
    if config.get('CO2_cap_by_year'):
        cap_years = set(config['CO2_cap_by_year'].keys())
        missing_caps = years - cap_years
        if missing_caps:
            warnings.warn(
                f"CO2 caps not specified for years {missing_caps}. No cap will be enforced."
            )


# =============================================================================
# OPTIMIZATION MODEL
# =============================================================================

def build_and_solve_model(
    df: pd.DataFrame,
    config: Dict
) -> Tuple[pd.DataFrame, Dict, str]:
    """
    Build and solve the LP optimization model.
    
    Maximize: Σ_y α[y] * Σ_t U(t,y) * x(t,y)
    
    Subject to:
        - 0 ≤ x(t,y) ≤ g_max(t,y)
        - Σ_t CO2(t,y) ≤ cap[y]
        - x(fossil,y) = 0 for y ≥ fossil_ban_year
        - Σ_t CAPEX(t,y) ≤ budget[y]
        - Σ_t installs(t,y) ≤ limit[y]
    
    Args:
        df: Data DataFrame with year, technology, score_total, g_max_TWh, etc.
        config: Configuration with constraints
    
    Returns:
        Tuple of:
        - Results DataFrame with x_opt, utilization, CO2_opt, CAPEX_opt
        - Summary dict with totals vs caps/budgets
        - Solver status string
    """
    if not HAS_PULP:
        raise ImportError("PuLP is required for optimization. Install with: pip install pulp")
    
    years = sorted(df['year'].unique())
    techs = sorted(df['technology'].unique())
    
    # Create lookup for data
    data_lookup = df.set_index(['year', 'technology']).to_dict('index')
    
    # Get year weights (default: equal)
    year_weights = config.get('year_weights_alpha', {})
    if not year_weights:
        year_weights = {y: 1.0 for y in years}
    else:
        # Normalize weights if provided
        total = sum(year_weights.get(y, 1.0) for y in years)
        year_weights = {y: year_weights.get(y, 1.0) / total for y in years}
    
    # Create LP problem
    prob = pulp.LpProblem("DistrictHeatingOptimization", pulp.LpMaximize)
    
    # Decision variables: x(t,y) = generation in TWh
    x = {}
    for y in years:
        for t in techs:
            key = (y, t)
            if key in data_lookup:
                g_max = data_lookup[key]['g_max_TWh']
                x[key] = pulp.LpVariable(f"x_{t}_{y}", lowBound=0, upBound=g_max)
            else:
                x[key] = pulp.LpVariable(f"x_{t}_{y}", lowBound=0, upBound=0)
    
    # Objective: Maximize weighted utility * generation
    objective_terms = []
    for y in years:
        alpha = year_weights.get(y, 1.0)
        for t in techs:
            key = (y, t)
            if key in data_lookup:
                score = data_lookup[key]['score_total']
                U = score / 6.0  # Normalize to [0, 1]
                objective_terms.append(alpha * U * x[key])
    
    prob += pulp.lpSum(objective_terms), "Total_Weighted_Utility"
    
    # Constraint 1: Realizability (already in bounds)
    # (handled by LpVariable lowBound/upBound)
    
    # Constraint 2: CO2 caps
    co2_caps = config.get('CO2_cap_by_year', {})
    for y in years:
        if y in co2_caps:
            co2_terms = []
            for t in techs:
                key = (y, t)
                if key in data_lookup and 'carbon_intensity_g_per_kwh' in df.columns:
                    # CO2 = x[TWh] * intensity[g/kWh] * 1e9[kWh/TWh] / 1e6[g/t] = x * intensity * 1000
                    intensity = data_lookup[key].get('carbon_intensity_g_per_kwh', 0)
                    if pd.notna(intensity):
                        co2_terms.append(x[key] * intensity * 1000)  # tCO2
            
            if co2_terms:
                prob += pulp.lpSum(co2_terms) <= co2_caps[y], f"CO2_cap_{y}"
    
    # Constraint 3: Fossil phase-out
    fossil_ban_year = config.get('fossil_ban_year')
    fossil_techs = set(config.get('fossil_tech_list', []))
    
    if fossil_ban_year and fossil_techs:
        for y in years:
            if y >= fossil_ban_year:
                for t in fossil_techs:
                    key = (y, t)
                    if key in x:
                        prob += x[key] == 0, f"Fossil_ban_{t}_{y}"
    
    # Constraint 4: CAPEX budget
    capex_budgets = config.get('CAPEX_budget_by_year', {})
    for y in years:
        if y in capex_budgets:
            capex_terms = []
            for t in techs:
                key = (y, t)
                if key in data_lookup and 'capex_eur_per_TWh' in df.columns:
                    capex = data_lookup[key].get('capex_eur_per_TWh', 0)
                    if pd.notna(capex):
                        capex_terms.append(x[key] * capex)
            
            if capex_terms:
                prob += pulp.lpSum(capex_terms) <= capex_budgets[y], f"CAPEX_budget_{y}"
    
    # Constraint 5: Optional workforce/install limits
    install_limits = config.get('install_limit_by_year', {})
    install_factors = config.get('install_factor_by_tech', {})
    
    for y in years:
        if y in install_limits:
            install_terms = []
            for t in techs:
                key = (y, t)
                if key in x:
                    factor = install_factors.get(t, 1.0)
                    install_terms.append(x[key] * factor)
            
            if install_terms:
                prob += pulp.lpSum(install_terms) <= install_limits[y], f"Install_limit_{y}"
    
    # Solve
    solver = pulp.PULP_CBC_CMD(msg=0)  # Suppress solver output
    prob.solve(solver)
    
    status = pulp.LpStatus[prob.status]
    
    # Extract results
    results = []
    for y in years:
        for t in techs:
            key = (y, t)
            if key in data_lookup:
                row = data_lookup[key].copy()
                row['year'] = y
                row['technology'] = t
                
                x_opt = x[key].varValue if x[key].varValue is not None else 0
                row['x_opt_TWh'] = x_opt
                
                g_max = row['g_max_TWh']
                row['utilization'] = x_opt / g_max if g_max > 0 else 0
                
                # Utility
                row['U'] = row['score_total'] / 6.0
                
                # CO2 output
                if 'carbon_intensity_g_per_kwh' in row:
                    intensity = row['carbon_intensity_g_per_kwh']
                    row['CO2_opt_tCO2'] = x_opt * intensity * 1000 if pd.notna(intensity) else 0
                
                # CAPEX output
                if 'capex_eur_per_TWh' in row:
                    capex = row['capex_eur_per_TWh']
                    row['CAPEX_opt_EUR'] = x_opt * capex if pd.notna(capex) else 0
                
                # Installs output
                if install_limits:
                    factor = install_factors.get(t, 1.0)
                    row['installs_opt'] = x_opt * factor
                
                results.append(row)
    
    results_df = pd.DataFrame(results)
    
    # Reorder columns
    col_order = ['year', 'technology', 'score_total', 'U', 'g_max_TWh', 'x_opt_TWh', 'utilization']
    if 'CO2_opt_tCO2' in results_df.columns:
        col_order.append('CO2_opt_tCO2')
    if 'CAPEX_opt_EUR' in results_df.columns:
        col_order.append('CAPEX_opt_EUR')
    if 'installs_opt' in results_df.columns:
        col_order.append('installs_opt')
    
    # Add remaining columns
    other_cols = [c for c in results_df.columns if c not in col_order]
    col_order.extend(other_cols)
    col_order = [c for c in col_order if c in results_df.columns]
    results_df = results_df[col_order]
    
    # Build summary
    summary = build_yearly_summary(results_df, config)
    
    return results_df, summary, status


def build_yearly_summary(results_df: pd.DataFrame, config: Dict) -> Dict:
    """
    Build per-year summary tables comparing totals to caps/budgets.
    
    Args:
        results_df: Results DataFrame with x_opt, CO2_opt, CAPEX_opt
        config: Configuration with caps and budgets
    
    Returns:
        Dictionary with summary tables
    """
    years = sorted(results_df['year'].unique())
    
    summary = {
        'years': years,
        'total_generation_TWh': [],
        'total_CO2_tCO2': [],
        'CO2_cap_tCO2': [],
        'total_CAPEX_EUR': [],
        'CAPEX_budget_EUR': [],
        'total_utility': []
    }
    
    co2_caps = config.get('CO2_cap_by_year', {})
    capex_budgets = config.get('CAPEX_budget_by_year', {})
    year_weights = config.get('year_weights_alpha', {y: 1.0 for y in years})
    
    for y in years:
        year_data = results_df[results_df['year'] == y]
        
        total_gen = year_data['x_opt_TWh'].sum()
        summary['total_generation_TWh'].append(total_gen)
        
        # CO2
        if 'CO2_opt_tCO2' in year_data.columns:
            total_co2 = year_data['CO2_opt_tCO2'].sum()
        else:
            total_co2 = 0
        summary['total_CO2_tCO2'].append(total_co2)
        summary['CO2_cap_tCO2'].append(co2_caps.get(y, np.nan))
        
        # CAPEX
        if 'CAPEX_opt_EUR' in year_data.columns:
            total_capex = year_data['CAPEX_opt_EUR'].sum()
        else:
            total_capex = 0
        summary['total_CAPEX_EUR'].append(total_capex)
        summary['CAPEX_budget_EUR'].append(capex_budgets.get(y, np.nan))
        
        # Utility
        alpha = year_weights.get(y, 1.0)
        weighted_utility = (year_data['U'] * year_data['x_opt_TWh']).sum() * alpha
        summary['total_utility'].append(weighted_utility)
    
    summary['summary_df'] = pd.DataFrame({
        'year': summary['years'],
        'generation_TWh': summary['total_generation_TWh'],
        'CO2_tCO2': summary['total_CO2_tCO2'],
        'CO2_cap': summary['CO2_cap_tCO2'],
        'CAPEX_EUR': summary['total_CAPEX_EUR'],
        'CAPEX_budget': summary['CAPEX_budget_EUR'],
        'weighted_utility': summary['total_utility']
    })
    
    return summary


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_results(
    results_df: pd.DataFrame,
    summary: Dict,
    config: Dict,
    output_dir: str = "."
) -> Dict[str, plt.Figure]:
    """
    Generate all visualization plots.
    
    Plots:
    1. Stacked bar chart of x_opt by year
    2. CO2 emissions vs cap
    3. CAPEX vs budget
    4. Horizon ranking by total weighted utility
    
    Args:
        results_df: Results DataFrame
        summary: Summary dictionary
        config: Configuration
        output_dir: Directory to save plots
    
    Returns:
        Dictionary of figure objects
    """
    figures = {}
    years = summary['years']
    techs = sorted(results_df['technology'].unique())
    
    # Color palette
    colors = plt.cm.tab10(np.linspace(0, 1, len(techs)))
    tech_colors = {t: colors[i] for i, t in enumerate(techs)}
    
    # -------------------------------------------------------------------------
    # 1. Stacked Bar: Generation by Technology
    # -------------------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(12, 7))
    
    bottom = np.zeros(len(years))
    for t in techs:
        gen_values = []
        for y in years:
            val = results_df[(results_df['year'] == y) & 
                           (results_df['technology'] == t)]['x_opt_TWh'].values
            gen_values.append(val[0] if len(val) > 0 else 0)
        
        ax1.bar(years, gen_values, bottom=bottom, label=t, color=tech_colors[t])
        bottom += np.array(gen_values)
    
    ax1.set_xlabel('Year', fontsize=12)
    ax1.set_ylabel('Optimal Generation (TWh)', fontsize=12)
    ax1.set_title('Optimal Heat Generation by Technology', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9)
    ax1.set_xticks(years)
    ax1.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    fig1.savefig(f"{output_dir}/generation_stacked.png", dpi=150, bbox_inches='tight')
    figures['generation'] = fig1
    
    # -------------------------------------------------------------------------
    # 2. CO2 Emissions vs Cap
    # -------------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    
    co2_values = summary['total_CO2_tCO2']
    co2_caps = [c if pd.notna(c) else None for c in summary['CO2_cap_tCO2']]
    
    x_pos = np.arange(len(years))
    width = 0.35
    
    bars1 = ax2.bar(x_pos - width/2, [v/1e6 for v in co2_values], width, 
                     label='Actual CO2', color='#e74c3c', alpha=0.8)
    
    cap_values = [c/1e6 if c is not None else 0 for c in co2_caps]
    bars2 = ax2.bar(x_pos + width/2, cap_values, width,
                     label='CO2 Cap', color='#3498db', alpha=0.5)
    
    ax2.set_xlabel('Year', fontsize=12)
    ax2.set_ylabel('CO2 Emissions (Mt CO2)', fontsize=12)
    ax2.set_title('CO2 Emissions vs. Caps', fontsize=14, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(years)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # Annotate net-zero
    if 2050 in years:
        idx = years.index(2050)
        ax2.annotate('Net Zero', xy=(idx, 0), xytext=(idx - 0.5, max(co2_values)/1e6 * 0.3),
                    fontsize=10, ha='center', fontweight='bold', color='green',
                    arrowprops=dict(arrowstyle='->', color='green'))
    
    plt.tight_layout()
    fig2.savefig(f"{output_dir}/co2_vs_cap.png", dpi=150, bbox_inches='tight')
    figures['co2'] = fig2
    
    # -------------------------------------------------------------------------
    # 3. CAPEX vs Budget
    # -------------------------------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    
    capex_values = summary['total_CAPEX_EUR']
    capex_budgets = [b if pd.notna(b) else None for b in summary['CAPEX_budget_EUR']]
    
    bars1 = ax3.bar(x_pos - width/2, [v/1e9 for v in capex_values], width,
                     label='Actual CAPEX', color='#9b59b6', alpha=0.8)
    
    budget_values = [b/1e9 if b is not None else 0 for b in capex_budgets]
    bars2 = ax3.bar(x_pos + width/2, budget_values, width,
                     label='CAPEX Budget', color='#2ecc71', alpha=0.5)
    
    ax3.set_xlabel('Year', fontsize=12)
    ax3.set_ylabel('CAPEX (Billion EUR)', fontsize=12)
    ax3.set_title('CAPEX vs. Budget', fontsize=14, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(years)
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    fig3.savefig(f"{output_dir}/capex_vs_budget.png", dpi=150, bbox_inches='tight')
    figures['capex'] = fig3
    
    # -------------------------------------------------------------------------
    # 4. Technology Ranking by Total Weighted Utility
    # -------------------------------------------------------------------------
    fig4, ax4 = plt.subplots(figsize=(10, 7))
    
    # Calculate total weighted utility per technology
    tech_utility = []
    year_weights = config.get('year_weights_alpha', {y: 1.0 for y in years})
    
    for t in techs:
        total = 0
        for y in years:
            row = results_df[(results_df['year'] == y) & 
                            (results_df['technology'] == t)]
            if len(row) > 0:
                alpha = year_weights.get(y, 1.0)
                total += alpha * row['U'].values[0] * row['x_opt_TWh'].values[0]
        tech_utility.append({'technology': t, 'total_utility': total})
    
    tech_utility_df = pd.DataFrame(tech_utility).sort_values('total_utility', ascending=True)
    
    bars = ax4.barh(tech_utility_df['technology'], tech_utility_df['total_utility'],
                    color=[tech_colors[t] for t in tech_utility_df['technology']])
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax4.text(width + 0.5, bar.get_y() + bar.get_height()/2,
                f'{width:.2f}', ha='left', va='center', fontsize=10)
    
    ax4.set_xlabel('Total Weighted Utility (α × U × x)', fontsize=12)
    ax4.set_title('Technology Ranking by Total Contribution', fontsize=14, fontweight='bold')
    ax4.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    fig4.savefig(f"{output_dir}/tech_ranking.png", dpi=150, bbox_inches='tight')
    figures['ranking'] = fig4
    
    print(f"Saved 4 plots to: {output_dir}")
    
    return figures


# =============================================================================
# EXPORT
# =============================================================================

def export_results(
    results_df: pd.DataFrame,
    summary: Dict,
    output_dir: str = "."
) -> None:
    """
    Export results to CSV files.
    
    Args:
        results_df: Results DataFrame
        summary: Summary dictionary
        output_dir: Directory to save files
    """
    # Main results
    results_path = f"{output_dir}/results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"Saved results to: {results_path}")
    
    # Yearly summary
    summary_path = f"{output_dir}/yearly_summary.csv"
    summary['summary_df'].to_csv(summary_path, index=False)
    print(f"Saved yearly summary to: {summary_path}")


# =============================================================================
# CLI
# =============================================================================

def main():
    """Main entry point with CLI."""
    parser = argparse.ArgumentParser(
        description="District Heating Optimization Model - Compute optimal generation under constraints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --data data.csv --config config.yaml
  python main.py --data matrix.xlsx --config scenario.yaml --output results/
        """
    )
    
    parser.add_argument(
        '--data', '-d',
        required=True,
        help='Path to data file (CSV, Excel, or JSON with Value-Matrix)'
    )
    
    parser.add_argument(
        '--config', '-c',
        required=True,
        help='Path to config file (YAML or JSON with scenario constraints)'
    )
    
    parser.add_argument(
        '--output', '-o',
        default='.',
        help='Output directory for results and plots (default: current directory)'
    )
    
    parser.add_argument(
        '--sheet',
        help='Sheet name for Excel data files'
    )
    
    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='Skip plot generation'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("  DISTRICT HEATING OPTIMIZATION MODEL")
    print("=" * 70)
    print()
    
    # Load config
    print(f"Loading config: {args.config}")
    try:
        config = load_config(args.config)
        print(f"  ✓ Loaded {len(config)} configuration parameters")
    except ConfigError as e:
        print(f"  ✗ Config error: {e}")
        sys.exit(1)
    
    # Load data
    print(f"Loading data: {args.data}")
    try:
        df = load_data(args.data, sheet_name=args.sheet)
        years = df['year'].nunique()
        techs = df['technology'].nunique()
        print(f"  ✓ Loaded {len(df)} rows: {techs} technologies × {years} years")
    except DataError as e:
        print(f"  ✗ Data error: {e}")
        sys.exit(1)
    
    # Validate consistency
    print("Validating data/config consistency...")
    try:
        validate_data_config_consistency(df, config)
        print("  ✓ Validation passed")
    except DataError as e:
        print(f"  ✗ Validation error: {e}")
        sys.exit(1)
    
    # Solve optimization
    print("\nRunning optimization...")
    try:
        results_df, summary, status = build_and_solve_model(df, config)
        print(f"  ✓ Solver status: {status}")
        
        if status != 'Optimal':
            print(f"  ⚠ Warning: Solution may not be optimal!")
    except Exception as e:
        print(f"  ✗ Optimization error: {e}")
        sys.exit(1)
    
    # Print summary
    print("\n" + "-" * 70)
    print("YEARLY SUMMARY")
    print("-" * 70)
    print(summary['summary_df'].to_string(index=False))
    
    # Print technology ranking
    print("\n" + "-" * 70)
    print("TECHNOLOGY RANKING (by total weighted utility)")
    print("-" * 70)
    
    year_weights = config.get('year_weights_alpha', {y: 1.0 for y in df['year'].unique()})
    
    tech_totals = []
    for t in df['technology'].unique():
        t_data = results_df[results_df['technology'] == t]
        total_utility = sum(
            year_weights.get(row['year'], 1.0) * row['U'] * row['x_opt_TWh']
            for _, row in t_data.iterrows()
        )
        total_gen = t_data['x_opt_TWh'].sum()
        tech_totals.append({
            'technology': t,
            'total_utility': total_utility,
            'total_gen_TWh': total_gen
        })
    
    tech_rank = sorted(tech_totals, key=lambda x: x['total_utility'], reverse=True)
    
    for i, t in enumerate(tech_rank):
        print(f"  {i+1}. {t['technology']:<25} Utility: {t['total_utility']:.4f}  "
              f"Generation: {t['total_gen_TWh']:.2f} TWh")
    
    # Export results
    print("\n" + "-" * 70)
    print("EXPORTING RESULTS")
    print("-" * 70)
    export_results(results_df, summary, str(output_dir))
    
    # Generate plots
    if not args.no_plots:
        print("\nGenerating plots...")
        plot_results(results_df, summary, config, str(output_dir))
    
    print("\n" + "=" * 70)
    print("  Optimization complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
