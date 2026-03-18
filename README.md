import os
import re
import numpy as np
import csv

DATA_DIR = r"c:\Project\65160057_predictive_maintain\data"
OUTPUT_DIR = r"c:\Project\65160057_predictive_maintain"

# ISO 10816-3 Thresholds
# Defaulting to Groups 2 and 4, Rigid Foundation
THRESHOLDS = {
    "green": 1.4,
    "yellow": 2.8,
    "orange": 4.5
}

def get_severity(rms_vel):
    if rms_vel <= THRESHOLDS["green"]: return "Green"
    if rms_vel <= THRESHOLDS["yellow"]: return "Yellow"
    if rms_vel <= THRESHOLDS["orange"]: return "Orange"
    return "Red"

def parse_float(s):
    # Handle Fortran-style exponents without 'e' (e.g. 5.9-5)
    s = s.strip()
    if 'e' not in s.lower():
        s = re.sub(r'(?<=\d)([-+])(?=\d)', r'e\1', s)
    # Handle implicit zeros (e.g. .159 -> 0.159)
    if s.startswith('.'):
        s = '0' + s
    if s.startswith('-.') or s.startswith('+.'):
        s = s[0] + '0' + s[1:]
    return float(s)

def parse_vibration_file(filepath):
    data_points = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    start_parsing = False
    for line in lines:
        if '--------- ---------' in line:
            start_parsing = True
            continue
            
        if start_parsing:
            parts = line.strip().split()
            if not parts:
                continue
            
            for i in range(0, len(parts), 2):
                if i + 1 < len(parts):
                    try:
                        t = parse_float(parts[i])
                        a = parse_float(parts[i+1])
                        data_points.append((t, a))
                    except ValueError:
                        pass
                        
    # Sort and enforce uniqueness
    data_points.sort(key=lambda x: x[0])
    
    unique_points = []
    last_t = -1
    for t, a in data_points:
        if t > last_t:
            unique_points.append((t, a))
            last_t = t
            
    if not unique_points:
        return None, None
        
    t_arr = np.array([x[0] for x in unique_points]) / 1000.0 # mS to seconds
    a_arr = np.array([x[1] for x in unique_points])
    return t_arr, a_arr

def calculate_velocity_rms(t_arr, a_arr):
    N = len(t_arr)
    if N < 2: return 0.0
    
    # Average time step
    dt = (t_arr[-1] - t_arr[0]) / (N - 1)
    if dt == 0: return 0.0
    
    # Convert Acceleration G to mm/s^2 (1 G = 9806.65 mm/s^2)
    a_mm_s2 = a_arr * 9806.65
    
    freqs = np.fft.rfftfreq(N, d=dt)
    fft_acc = np.fft.rfft(a_mm_s2)
    
    # Integration V(f) = A(f) / (j * 2 * pi * f)
    fft_vel = np.zeros_like(fft_acc, dtype=complex)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        omega = 2j * np.pi * freqs
        fft_vel = fft_acc / omega
        fft_vel[0] = 0 # Remove DC component (f=0)
        
    # Bandpass filter 10 Hz to 1000 Hz, required by ISO 10816-3
    for i, f in enumerate(freqs):
        if f < 10 or f > 1000:
            fft_vel[i] = 0
            
    # Compute the inverse FFT to get the velocity waveform
    v_time = np.fft.irfft(fft_vel, n=N)
    
    # Calculate RMS from the time-domain waveform
    rms_vel = np.sqrt(np.mean(v_time**2))
    return float(rms_vel)

def predict_next_month(months_data):
    # Predict Nov24 based on Jun24, Sep24, Oct24
    # Map months to roughly linear time steps (e.g. Jun=0, Sep=3, Oct=4, Nov=5)
    time_map = {"Jun24": 0, "Sep24": 3, "Oct24": 4}
    x = []
    y = []
    
    for m in ["Jun24", "Sep24", "Oct24"]:
        if m in months_data:
            x.append(time_map[m])
            y.append(months_data[m]["rms_velocity"])
            
    if len(x) < 2:
        # Cannot predict reliably with less than 2 points
        return None
        
    x = np.array(x)
    y = np.array(y)
    
    # Linear Regression: y = mx + c
    A = np.vstack([x, np.ones(len(x))]).T
    m, c = np.linalg.lstsq(A, y, rcond=None)[0]
    
    # Nov24 is t=5
    pred_y = m * 5.0 + c
    
    # Ensure prediction is not negative
    return max(0.0, pred_y)

def main():
    results = {}
    
    for filename in os.listdir(DATA_DIR):
        if not filename.endswith(".txt"): continue
        
        # Parse Equipment Name and Month from filename
        # Pattern: A_<EQUIP>_<MONTH>24.txt
        # e.g. A_CH-06 A_NAA_1490__Jun24.txt
        match = re.search(r'A_(.*?)_*(Jun24|Sep24|Oct24)\.txt', filename)
        if match:
            equip = match.group(1).rstrip('_')
            month = match.group(2)
        else:
            continue
            
        filepath = os.path.join(DATA_DIR, filename)
        t_arr, a_arr = parse_vibration_file(filepath)
        
        if t_arr is not None:
            rms = calculate_velocity_rms(t_arr, a_arr)
            severity = get_severity(rms)
            
            if equip not in results:
                results[equip] = {}
            results[equip][month] = {
                "rms_velocity": rms,
                "severity": severity
            }
            print(f"[{equip}] {month}: {rms:.2f} mm/s RMS -> {severity}")
            
    for equip, months_data in results.items():
        # Add Prediction for Nov24
        pred_rms = predict_next_month(months_data)
        if pred_rms is not None:
            months_data["Nov24 (Predicted)"] = {
                "rms_velocity": pred_rms,
                "severity": get_severity(pred_rms)
            }
            print(f"[{equip}] Nov24 (Predicted): {pred_rms:.2f} mm/s RMS -> {months_data['Nov24 (Predicted)']['severity']}")
            
    # Generate HTML Dashboard
    html_content = generate_html(results)
    
    dash_path = os.path.join(OUTPUT_DIR, "dashboard.html")
    with open(dash_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
        
    print(f"\nDashboard successfully generated at {dash_path}")
    
    # Save as CSV
    csv_path = os.path.join(OUTPUT_DIR, "predict_results.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Equipment', 'Month', 'Velocity (mm/s RMS)', 'Severity Zone'])
        
        for equip, months_data in results.items():
            # Ensure consistent month ordering in CSV
            for month in ["Jun24", "Sep24", "Oct24", "Nov24 (Predicted)"]:
                if month in months_data:
                    writer.writerow([
                        equip,
                        month,
                        f'{months_data[month]["rms_velocity"]:.2f}',
                        months_data[month]["severity"]
                    ])
                    
    print(f"Results successfully saved to {csv_path}")

def generate_html(results):
    ordered_months = ["Jun24", "Sep24", "Oct24", "Nov24 (Predicted)"]
    
    html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Vibration Analysis Trend - ISO 10816-3</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f8f9fa; color: #343a40; margin: 0; padding: 30px; }
        h1 { text-align: center; color: #212529; margin-bottom: 5px; }
        .subtitle { text-align: center; color: #6c757d; margin-bottom: 40px; }
        .container { max-width: 1100px; margin: 0 auto; }
        .card { background: white; padding: 25px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); margin-bottom: 30px; transition: transform 0.2s ease; }
        .card:hover { transform: translateY(-3px); }
        .machine-title { font-size: 1.5rem; border-bottom: 2px solid #e9ecef; padding-bottom: 15px; margin-bottom: 20px; color: #495057; display: flex; justify-content: space-between; align-items: center; }
        
        table { width: 100%; border-collapse: separate; border-spacing: 0; }
        th, td { padding: 15px; text-align: left; }
        th { background-color: #f8f9fa; font-weight: 600; color: #495057; border-bottom: 2px solid #dee2e6; }
        td { border-bottom: 1px solid #dee2e6; color: #495057; font-weight: 500;}
        tr:last-child td { border-bottom: none; }
        
        .status-badge { display: inline-flex; align-items: center; justify-content: center; padding: 6px 12px; border-radius: 20px; font-weight: 700; font-size: 0.85rem; color: #fff; text-transform: uppercase; letter-spacing: 1px; }
        .bg-Green { background-color: #28a745; box-shadow: 0 2px 4px rgba(40,167,69,0.3); }
        .bg-Yellow { background-color: #ffc107; color: #212529; box-shadow: 0 2px 4px rgba(255,193,7,0.3); }
        .bg-Orange { background-color: #fd7e14; box-shadow: 0 2px 4px rgba(253,126,20,0.3); }
        .bg-Red { background-color: #dc3545; box-shadow: 0 2px 4px rgba(220,53,69,0.3); }
        
        .chart-container { display: flex; align-items: flex-end; gap: 30px; height: 180px; margin-top: 25px; padding-bottom: 10px; border-bottom: 3px solid #dee2e6; }
        .bar-wrapper { display: flex; flex-direction: column; align-items: center; width: 70px; }
        .bar { width: 50px; border-radius: 6px 6px 0 0; transition: height 1s cubic-bezier(0.4, 0, 0.2, 1);  display: flex; justify-content: center; }
        .bar-label { margin-top: 10px; font-size: 0.95rem; font-weight: 600; color: #6c757d; }
        .bar-val { margin-bottom: 8px; font-size: 0.9rem; font-weight: 700; color: #495057; }
        .bar-wrapper.prediction .bar { opacity: 0.7; clip-path: polygon(0 0, 100% 0, 100% 100%, 0 100%); background-image: repeating-linear-gradient(45deg, transparent, transparent 5px, rgba(255,255,255,0.4) 5px, rgba(255,255,255,0.4) 10px); }
        .bar-wrapper.prediction .bar-label { color: #17a2b8; font-style: italic;}
        
        .flex-row { display: flex; gap: 40px; align-items: center; }
        .chart-section { flex: 1; }
        .table-section { flex: 1; min-width: 400px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Vibration Analysis Trend Model</h1>
        <div class="subtitle">Evaluated according to ISO 10816-3 (Groups 2 and 4, Rigid Foundation)</div>
        
'''
    
    for equip, months_data in results.items():
        html += f'<div class="card"><div class="machine-title"><span>{equip}</span></div><div class="flex-row">'
        
        # Chart section
        html += '<div class="chart-section"><div class="chart-container">'
        max_rms = max([data["rms_velocity"] for data in months_data.values()] + [5.0])
        scale_max = max(max_rms * 1.2, THRESHOLDS["orange"])
        
        for m in ordered_months:
            if m in months_data:
                rms = months_data[m]["rms_velocity"]
                sev = months_data[m]["severity"]
                height_pct = min(100, (rms / scale_max) * 100)
                
                is_pred_class = " prediction" if "Predicted" in m else ""
                short_m = m.replace(" (Predicted)", "*")
                
                html += f'''
                    <div class="bar-wrapper{is_pred_class}">
                        <span class="bar-val">{rms:.2f}</span>
                        <div class="bar bg-{sev}" style="height: {height_pct}%;"></div>
                        <span class="bar-label">{short_m}</span>
                    </div>
                '''
        html += '</div></div>'
        
        # Table section
        html += '''
        <div class="table-section">
            <table>
                <tr><th>Month</th><th>Velocity (mm/s RMS)</th><th>Severity Zone</th></tr>
        '''
        for m in ordered_months:
            if m in months_data:
                rms = months_data[m]["rms_velocity"]
                sev = months_data[m]["severity"]
                is_pred = " (Pred)" if "Predicted" in m else ""
                html += f'''
                <tr>
                    <td><strong>{m.replace(" (Predicted)", "")}{is_pred}</strong></td>
                    <td>{rms:.2f}</td>
                    <td><span class="status-badge bg-{sev}">{sev}</span></td>
                </tr>
                '''
        html += '</table></div></div></div>'
        
    html += '''
    </div>
    <script>
        // Trigger generic animation on load
        window.onload = function() {
            const bars = document.querySelectorAll('.bar');
            bars.forEach(bar => {
                const targetHeight = bar.style.height;
                bar.style.height = '0%';
                setTimeout(() => {
                    bar.style.height = targetHeight;
                }, 100);
            });
        }
    </script>
</body>
</html>
'''
    return html

if __name__ == "__main__":
    main()
