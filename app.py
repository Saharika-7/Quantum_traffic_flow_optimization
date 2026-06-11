import streamlit as st
import numpy as np
import joblib
import dimod

st.set_page_config(page_title="Quantum Traffic Optimizer", layout="centered")
st.title("🚦 Quantum-Enhanced Traffic Flow Optimizer")
st.markdown("Predict next-hour avg speed from last 12 readings and run a QUBO decision (demo).")

MODEL_FILE = "traffic_model.pkl"
try:
    model = joblib.load(MODEL_FILE)
    st.success("Loaded trained model.")
except Exception as e:
    st.error(f"Model file not found ({MODEL_FILE}). Run training cell first.")
    st.stop()

st.markdown("### Enter last 12 speed values (km/h)")
user_input = st.text_area("12 comma-separated numbers (example):", value="65,62,60,59,69,67,68,66,70,72,69,65", height=80)

def parse_input(s):
    try:
        arr = [float(x.strip()) for x in s.split(",") if x.strip()!='']
        if len(arr) != 12:
            return None
        return np.array(arr).reshape(1,-1)
    except:
        return None

if st.button("Predict & Optimize"):
    x = parse_input(user_input)
    if x is None:
        st.error("Please enter exactly 12 numbers separated by commas.")
    else:
        pred_speed = float(model.predict(x)[0])
        st.metric("Predicted Next-Hour Average Speed (km/h)", f"{pred_speed:.2f}")

        # Convert speed -> NS load
        max_speed = st.sidebar.number_input("Max speed for scaling (km/h)", value=80.0)
        max_load = st.sidebar.number_input("Max load scale", value=20.0)
        ns_load = max(0, max_load*(1 - pred_speed/max_speed))
        st.write(f"NS load (derived from prediction): {ns_load:.3f}")

        # Demo: allow user to supply EW load
        ew_load = st.number_input("EW load (for demo)", value=5.0, min_value=0.0, step=0.1)
        st.write(f"EW load: {ew_load:.3f}")

        # QUBO: simple linear cost
        linear = ew_load - ns_load
        bqm = dimod.BinaryQuadraticModel({'x': linear}, {}, 0.0, dimod.Vartype.BINARY)
        solver = dimod.ExactSolver()
        sample = solver.sample(bqm).first
        x_opt = int(sample.sample['x'])
        decision = "NS GREEN (x=1)" if x_opt==1 else "EW GREEN (x=0)"
        st.subheader("🚦 QUBO Decision")
        st.write(f"Decision: **{decision}**")
        st.write(f"QUBO energy: {sample.energy:.5f}")
        st.write("Binary: x=1 → NS green; x=0 → EW green")
