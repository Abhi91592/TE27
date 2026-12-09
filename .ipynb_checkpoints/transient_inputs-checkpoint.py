"""
transient_inputs.py
===================
All inputs of the transient run (MSLoop_Transient.ipynb, Cell 7 reads this file).
Edit the numbers here, save, then run Cells 7-10 again (no kernel restart needed).
For another case, copy this file (e.g. transient_pump_trip.py) and set INPUT_FILE in Cell 7.

The model uses ONLY these inputs. The rig data at the end of this file are used only in Cell 10,
to validate the result. The loop, pump and HX design are in Cells 2-4 of the notebook.

Schedules
---------
Each input is a list of (time [min from start], value).
    - Straight lines between the points: the rate of change = (change in value) / (time between points).
    - The last value is held after the last point.
    - The same time twice = a sudden step.
Examples (pump speed):
    [(0, 0.0), (2, 0.0), (2, 30.0)]                    step 0 -> 30 Hz at 2 min
    [(0, 0.0), (2, 0.0), (3, 30.0)]                    ramp 0 -> 30 Hz over 1 min   (30 Hz/min)
    [(0, 0.0), (2, 0.0), (7, 30.0)]                    ramp 0 -> 30 Hz over 5 min   ( 6 Hz/min)
    [(0, 30.0), (20, 30.0), (20, 0.0)]                 pump trip at 20 min

Default case = start-up from idle, then a pump stop:
    0-1 min   idle: pump off, the loop is empty (salt in the tank), heaters hold the empty pipes warm
    1-2 min   pump ramps 0 -> 30 Hz: the salt column climbs the riser; once the pump head is high enough
              (about 23-24 Hz) the salt passes the top, runs down through the HX and the return line at the
              flow speed, the tank level drops, and the loop circulates
    3-4 min   sCO2 flow ramps 0 -> 1.612 kg/min
    10 min    pump stops: gravity drains the loop back to the tank (DRAIN_S), the tank level rises
"""

# =====================================================================
#  Run length
# =====================================================================
RUN_MIN = 150.0                    # length of the run [min], from t = 0

# =====================================================================
#  Salt flow
# =====================================================================
SALT_FLOW_MODE = "pump"           # "pump"  = salt flow from IN_PUMP_HZ and the pump curve (+ buoyancy);
                                  #           no flow while the pump cannot lift the salt (about < 7.5 Hz)
                                  # "typed" = salt flow from IN_M_SALT (like a flow controller); the pump
                                  #           curve is not used and IN_PUMP_HZ only sets up the model
IN_PUMP_HZ = [(0, 0.0), (1, 30.0), (2, 50.0), (150, 50.0), (150, 0.0)]   # pump (VFD) speed [Hz]; 0 = off

# =====================================================================
#  Tank (salt entering the pump)
# =====================================================================
TANK_MODEL = "mixed"              # "mixed" = the tank temperature is computed: one well-mixed box of salt
                                  #           (+ tank steel); the salt returning from the loop mixes in, the
                                  #           furnace heats it through the tank wall, salt that drains back mixes in
                                  # "input" = the tank temperature follows IN_T_TANK
IN_T_TANK = [(0, 325.98)]         # "input": tank salt T [°C];  "mixed": start value only

# Furnace around the tank ("mixed" only): heat into the salt = FURNACE_UA_W_K * (T_furnace - T_tank)
IN_T_FURNACE   = [(0, 500.0)]     # furnace temperature [°C] (11/20 log: 400-525 °C while testing)
FURNACE_UA_W_K = 6.2              # furnace -> salt conductance [W/K]: from the 11/20 heat-up 11:05-11:40
                                  # (pump off; bath +1 K/min with the furnace 172 K hotter; 35 kg salt + 10 kJ/K steel)
TANK_STEEL_J_K = 10000.0          # heat capacity of the tank steel [J/K] (ESTIMATE: about 20 kg of steel)
TANK_UA_W_K    = 0.0              # extra tank loss to the room [W/K] (0: the fitted FURNACE_UA is already net of it)

# =====================================================================
#  sCO2 side
# =====================================================================
IN_M_CO2    = [(0, 1.612)]        # sCO2 mass flow [kg/min]; 0 = no sCO2 flow
IN_T_CO2_IN = [(0, 44.61)]                            # sCO2 entering the HX [°C]
IN_P_CO2    = [(0, 98.10)]                            # sCO2 pressure at the HX inlet [bar abs]

# =====================================================================
#  Filling and draining
# =====================================================================
FILL_MODEL = True                 # True  = the pump lifts the salt from the tank and fills the loop; when the
                                  #         pump can no longer hold it, gravity drains it back to the tank
                                  # False = the loop is always full
DRAIN_S    = 10.0                 # time for the loop to drain back to the tank after a pump stop [s]

# =====================================================================
#  Tape heaters (powers in Cell 3)
# =====================================================================
TAPE_SET_C  = 300.0               # set temperature of the tape heaters [°C]: full power below
                                  # TAPE_SET_C - TAPE_BAND_K/2, off above TAPE_SET_C + TAPE_BAND_K/2.
                                  # None = always the full Cell 3 power
TAPE_BAND_K = 10.0                # proportional band [K]

# =====================================================================
#  Initial condition (t = 0)
# =====================================================================
INIT = "idle"                     # "idle"   = pump off. With FILL_MODEL: the loop is empty (salt in the tank);
                                  #            without: the loop is full of still salt at INIT_T_SALT
                                  # "steady" = the steady loop at the t = 0 inputs
                                  #            (needs salt flow > 0 and sCO2 flow > 0 at t = 0)
INIT_T_SALT = 325.98              # still salt in the loop at t = 0 [°C] (only without FILL_MODEL)
INIT_T_WALL    = 300.0            # loop pipe walls at t = 0 [°C] (pre-heated by the tape heaters)
INIT_T_WALL_HX = 44.61            # HX inner and outer tube walls at t = 0 [°C] (not pre-heated: on 11/20 the
                                  # sCO2 outlet TC read 42 °C and the HX inlet TC 26 °C before the pump start)
INIT_T_CO2     = 44.61            # sCO2 standing in the HX at t = 0 [°C]

# =====================================================================
#  Model
# =====================================================================
HX_SUB_T      = 4                 # HX segments per 5 cm loop cell in the transient (Cell 4 uses 32)
DT_OUT_S      = 1.0               # results stored every ... [s]
FLOW_UPDATE_S = 1.0               # salt flow updated every ... [s] (pump curve or typed schedule)
T_FREEZE      = 142.0             # HITEC freezing point [°C] (facility paper: 140 °C)

# =====================================================================
#  Validation data (Cell 10 only; the model never reads these)
# =====================================================================
T_START  = "2026-11-20 12:10"     # rig time that matches t = 0 of the run (set it to the rig's start-up time)
T_END    = "2026-11-20 13:30"     # rig time that matches the end of the run (T_START + RUN_MIN)
T_SPLIT  = "2026-11-20 12:40"     # calibration before, validation after
SALT_LOG = "HX_Test_Run_11_20/Molten_Salt_HX_Test_1120.csv"
# Model thermocouple (Cell 3 name) <- rig logger column
TC_COMPARE = {"Salt, HX inlet (TC-2)":    ("TC-2",      "Immersion TC 2"),
              "Salt, HX outlet (TC-5)":   ("TC-3",      "Immersion TC 5"),
              "Salt, return line (TC-6)": ("TC-4",      "Immersion TC 6"),
              "sCO2, HX outlet (TC-4)":   ("T_co2_out", "Immersion TC 4")}
