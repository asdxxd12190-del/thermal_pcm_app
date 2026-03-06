"""
Smart Multi-Layer Thermal Insulation System with Phase Change Material (PCM)
==========================================================================
1. Engineering Design:
   Simulates 5 layers: Exterior Coating (SiO2) -> Structural (Aluminum) -> 
   Thermal Storage (PCM) -> Insulation (Polyurethane) -> Interior Wall.

2. Thermal Equations (1D Transient Heat Conduction):
   Heat flux between layers is calculated using Fourier's Law of Thermal Conduction:
       q = -k * (dT/dx)
   By using a Finite Difference Method (RC thermal network analogy), this translates to:
       q = (T1 - T2) / R_thermal
       where R_thermal = L / (2*k) for each half-layer.

   Temperature change over time for normal layers is governed by:
       rho * c_p * (dT/dt) = k * (d^2T/dx^2)
   In the Finite Difference form, we update temperature iteratively (Explicit Euler):
       T_new = T_old + (q_in - q_out) * dt / C_thermal
       where Thermal Capacitance C_thermal = rho * c_p * L

   For the PCM layer, we must account for Latent Heat (Phase Change).
   The equation becomes:
       rho * c_p * (dT/dt) = k * (d^2T/dx^2) + Q_latent

   We solve this using the "Apparent Heat Capacity Method". When the PCM's temperature 
   is within its melting range (T_m ± delta_T), we artificially increase its specific 
   heat (c_p) to encompass the latent heat of fusion:
       C_eff = mass * (c_p + Q_latent / (2 * delta_T))

3. Machine Learning (Predictive Features):
   Uses scikit-learn's Linear Regression to find the correlation mapping between Time, 
   Ambient Temperature, and the resulting Interior Wall Temperature.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ==========================================
# PAGE CONFIGURATION & UI SETUP
# ==========================================
st.set_page_config(page_title="Smart Thermal Insulation System", layout="wide", page_icon="🌡️")

st.title("🌡️ Smart Multi-Layer Thermal Insulation System with PCM")
st.markdown("""
This physical simulation models heat transfer through a multi-layer wall containing a Phase Change Material (PCM).
It solves 1D transient thermal conduction equations over a 24-hour cycle.
""")
st.write("---")

# ==========================================
# SIDEBAR: USER INPUTS (Interactive Interface)
# ==========================================
# 1. Environmental Boundary Conditions
st.sidebar.header("1. Environmental Conditions")
T_max = st.sidebar.slider("Daytime Max Temp (°C)", 30.0, 60.0, 45.0, help="Peak ambient temp during the day.")
T_min = st.sidebar.slider("Nighttime Min Temp (°C)", 10.0, 30.0, 25.0, help="Minimum ambient temp at night.")
T_indoor = st.sidebar.slider("Indoor Temp (°C)", 18.0, 26.0, 22.0)

# 2. Layer Thicknesses setup
st.sidebar.header("2. Layer Thicknesses (m)")
L_sio2 = st.sidebar.number_input("Exterior Coating (SiO2)", min_value=0.001, max_value=0.1, value=0.02, step=0.005)
L_al = st.sidebar.number_input("Structural Support (Aluminum)", min_value=0.001, max_value=0.05, value=0.01, step=0.005)
L_pcm = st.sidebar.number_input("Thermal Storage (PCM)", min_value=0.01, max_value=0.2, value=0.05, step=0.01)
L_pu = st.sidebar.number_input("Insulation (Polyurethane)", min_value=0.01, max_value=0.2, value=0.05, step=0.01)
L_wall = st.sidebar.number_input("Interior Wall", min_value=0.01, max_value=0.1, value=0.02, step=0.01)

# 3. Input Physical Properties for PCM
st.sidebar.header("3. PCM Physical Properties")
pcm_rho = st.sidebar.number_input("Density (kg/m³)", value=900.0)
pcm_cp = st.sidebar.number_input("Specific Heat (J/kg·K)", value=2100.0)
pcm_latent = st.sidebar.number_input("Latent Heat (J/kg)", value=200000.0)
pcm_k = st.sidebar.number_input("Thermal Conductivity (W/m·K)", value=0.2)
pcm_tm = st.sidebar.number_input("Melting Temperature (°C)", value=28.0)
pcm_delta_t = st.sidebar.number_input("Phase Change Temp Range (±°C)", value=1.0)

# ==========================================
# CONSTANTS & FIXED PROPERTIES
# ==========================================
# Properties format: [thermal_conductivity k (W/mK), density rho (kg/m3), specific_heat cp (J/kgK)]
props = {
    'SiO2': [1.4, 2200, 730],
    'Al': [205.0, 2700, 900],
    'PU': [0.03, 40, 1500],
    'Wall': [0.17, 800, 1090]
}

# Convective heat transfer coefficients
h_ext = 25.0  # W/m2K (Exterior wind)
h_int = 8.0   # W/m2K (Interior still air)

def C_eff(T, pcm_rho, pcm_cp, L_pcm, pcm_latent, pcm_tm, delta_t):
    """
    Apparent Heat Capacity Method for PCM.
    Calculates the effective thermal capacitance to absorb Latent heat during phase transition.
    Equation: ρ * cp * (dT/dt) = k*(d2T/dx2) + Q_latent  is simplified by replacing cp with C_eff/mass.
    """
    mass = pcm_rho * L_pcm  # kg per m^2 area
    if (pcm_tm - delta_t) <= T <= (pcm_tm + delta_t):
        # We are inside the melting phase; energy is stored as latent heat
        # We spread the latent heat over the temperature window (2*delta_t)
        return mass * (pcm_cp + pcm_latent / (2 * delta_t))
    else:
        # Sensible heating state (solid or liquid completely)
        return mass * pcm_cp

# ==========================================
# NUMERICAL SIMULATION FUNCTION (FDM)
# ==========================================
def run_simulation(include_pcm=True):
    # Simulate for 48 hours to reach a steady periodic cycle, but we only record the last 24h
    hours = 48  
    dt = 10     # seconds (small time step is required for explicit stability)
    steps = int((hours * 3600) / dt)
    
    # Extract layer arrays
    Ls = [L_sio2, L_al, L_pcm, L_pu, L_wall]
    ks = [props['SiO2'][0], props['Al'][0], pcm_k, props['PU'][0], props['Wall'][0]]
    rhos = [props['SiO2'][1], props['Al'][1], pcm_rho, props['PU'][1], props['Wall'][1]]
    cps = [props['SiO2'][2], props['Al'][2], pcm_cp, props['PU'][2], props['Wall'][2]]
    
    # 1. Calculate Thermal Resistances between the center of each node (layer)
    # R = L / (2*k) -> Half thickness resistance from center to boundary
    Rs = np.zeros(6) 
    Rs[0] = (1 / h_ext) + (Ls[0] / (2 * ks[0]))                    # Ambient Air to Center of SiO2
    Rs[1] = (Ls[0] / (2 * ks[0])) + (Ls[1] / (2 * ks[1]))          # SiO2 to Aluminum
    Rs[2] = (Ls[1] / (2 * ks[1])) + (Ls[2] / (2 * ks[2]))          # Aluminum to PCM
    Rs[3] = (Ls[2] / (2 * ks[2])) + (Ls[3] / (2 * ks[3]))          # PCM to PU
    Rs[4] = (Ls[3] / (2 * ks[3])) + (Ls[4] / (2 * ks[4]))          # PU to Interior Wall
    Rs[5] = (Ls[4] / (2 * ks[4])) + (1 / h_int)                    # Interior Wall to Indoor Ambient Space
    
    # 2. Calculate Thermal Capacitances for non-PCM materials (Joules/K per m2)
    Cs = np.zeros(5)
    for i in range(5):
        if i != 2:
            Cs[i] = rhos[i] * cps[i] * Ls[i]
            
    current_latent = pcm_latent if include_pcm else 0.0

    # Initial condition arrays
    T = np.full(5, T_min) # Start cold
    
    time_arr = []
    T_history = []
    Energy_stored_history = []
    accumulated_energy = 0.0 # Track energy inside PCM
    
    # Explicit Finite Difference Time Loop
    for step in range(steps):
        t_sec = step * dt
        t_hour = t_sec / 3600.0
        
        # External temperature: Modulated sine wave spanning T_min to T_max over 24h
        T_amb = ((T_max + T_min) / 2) - ((T_max - T_min) / 2) * np.cos(2 * np.pi * (t_hour - 4) / 24)
        
        # Update Effective Capacitance for PCM dynamically based on its current Temp
        Cs[2] = C_eff(T[2], rhos[2], cps[2], Ls[2], current_latent, pcm_tm, pcm_delta_t)
        
        # Calculate heat fluxes via conduction equation: q = -k(dT/dx) represented as q = delta_T / Resistance
        q = np.zeros(6)
        q[0] = (T_amb - T[0]) / Rs[0]
        q[1] = (T[0] - T[1]) / Rs[1]
        q[2] = (T[1] - T[2]) / Rs[2]
        q[3] = (T[2] - T[3]) / Rs[3]
        q[4] = (T[3] - T[4]) / Rs[4]
        q[5] = (T[4] - T_indoor) / Rs[5]
        
        # Update Temperatures for the next time-step (Explicit Method)
        # dT/dt = (q_in - q_out) / Thermal_Capacitance
        T[0] += (q[0] - q[1]) * dt / Cs[0]
        T[1] += (q[1] - q[2]) * dt / Cs[1]
        T[2] += (q[2] - q[3]) * dt / Cs[2]
        T[3] += (q[3] - q[4]) * dt / Cs[3]
        T[4] += (q[4] - q[5]) * dt / Cs[4]
        
        # Keep track of the net thermal energy accumulating inside the PCM layer
        accumulated_energy += (q[2] - q[3]) * dt
        
        # Record output metrics every 5 minutes during the 2nd day cycle (hours 24 to 48)
        if t_sec % 300 == 0 and t_hour >= 24:
            time_arr.append(t_hour - 24)
            T_history.append(T.copy())
            Energy_stored_history.append(accumulated_energy / 1000.0) # Convert to kJ/m2
            
    return np.array(time_arr), np.array(T_history), np.array(Energy_stored_history), T_amb

st.write("### ⚙️ Running Thermal Simulation...")

# Simulate with and without Latent Heat configuration to show comparison
time_arr, T_hist_pcm, E_hist, _ = run_simulation(include_pcm=True)
_, T_hist_no_pcm, _, _ = run_simulation(include_pcm=False)

# Rebuild exact Ambient Array for graphing purposes against the output array length
T_amb_arr = ((T_max + T_min) / 2) - ((T_max - T_min) / 2) * np.cos(2 * np.pi * (time_arr - 4) / 24)

# ==========================================
# GRAPHS AND ANALYSIS
# ==========================================
st.markdown("## 📊 Thermal Analysis & Graphs")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Temperature Profile with PCM")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time_arr, T_amb_arr, '--', label='Ambient Temp', color='orange')
    ax.plot(time_arr, T_hist_pcm[:, 0], label='SiO2 Layer')
    ax.plot(time_arr, T_hist_pcm[:, 2], label='PCM Layer', linewidth=2, color='red')
    ax.plot(time_arr, T_hist_pcm[:, 4], label='Interior Wall', linewidth=2, color='blue')
    ax.axhline(pcm_tm, color='gray', linestyle=':', label='PCM Melting Temp')
    ax.set_xlabel("Time (Hours of the Day)")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(loc='upper right', fontsize='small')
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

with col2:
    st.subheader("Energy Storage inside PCM")
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.plot(time_arr, E_hist, label='Stored Energy', color='purple', linewidth=2)
    ax2.set_xlabel("Time (Hours of the Day)")
    ax2.set_ylabel("Accumulated Energy (kJ/m²)")
    ax2.fill_between(time_arr, E_hist, alpha=0.3, color='purple')
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

st.write("---")
st.subheader("Comparison: Interior Wall Temperature (With vs Without PCM)")
fig3, ax3 = plt.subplots(figsize=(10, 4))
ax3.plot(time_arr, T_hist_pcm[:, 4], label='With PCM (Latent Absorbed)', color='green', linewidth=2)
ax3.plot(time_arr, T_hist_no_pcm[:, 4], label='Without PCM (Sensible Only)', color='red', linestyle='--', linewidth=2)
ax3.plot(time_arr, [T_indoor]*len(time_arr), 'k:', label='Target Indoor Temp')
ax3.set_xlabel("Time (Hours of the Day)")
ax3.set_ylabel("Interior Wall Temperature (°C)")
ax3.legend()
ax3.grid(True, alpha=0.3)
st.pyplot(fig3)

# ==========================================
# MACHINE LEARNING (PREDICTIVE FEATURES)
# ==========================================
st.markdown("## 🤖 Machine Learning Predictive Model (Scikit-Learn)")
st.markdown("""
Using generated data simulation as a physical reality, we train a predictive model mapping inputs (`Time`, `Ambient_Temp`) 
outright to the `Interior_Wall_Temp`. In building HVAC integration, this prevents running real-time heavy thermal equations.
""")

# Convert matrix tracking array into Pandas DataFrame for Scikit-Learn
df = pd.DataFrame({
    'Time': time_arr,
    'Ambient_Temp': T_amb_arr,
    'Interior_Wall_Temp': T_hist_pcm[:, 4]
})

# Define the ML characteristics mapping Phase input to Output Target Variable
X = df[['Time', 'Ambient_Temp']]
y = df['Interior_Wall_Temp']

# Fit Ordinary Least Squares Linear Regression model
model = LinearRegression()
model.fit(X, y)

# Build user prediction testing columns
pred_col1, pred_col2 = st.columns(2)
with pred_col1:
    test_time = st.slider("Select Time of Day (Hour) to Predict", 0.0, 24.0, 12.0)
    # Recover exact corresponding Ambient temperature at that time phase
    test_amb = ((T_max + T_min) / 2) - ((T_max - T_min) / 2) * np.cos(2 * np.pi * (test_time - 4) / 24)
    st.write(f"Ambient Temp boundary at that hour: **{test_amb:.1f} °C**")

with pred_col2:
    # Inference generation bypassing simulation mechanics
    prediction = model.predict([[test_time, test_amb]])[0]
    st.success(f"🤖 Scikit-Learn Predicted Interior Wall Temp: **{prediction:.2f} °C**")
    st.caption("This model is trained exclusively on the numeric data points generated dynamically via physical layout formulas above.")

st.markdown("### 📝 Core Reference Equations Setup:")
st.latex(r"q = -k \frac{dT}{dx}")
st.latex(r"\rho c_p \frac{dT}{dt} = k \frac{d^2T}{dx^2} + Q_{latent}")
