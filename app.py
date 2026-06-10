from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_socketio import SocketIO, emit
import joblib
import numpy as np
import pandas as pd
import os
import threading
import time
import random
import sqlite3
from functools import wraps

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# --- Configuration ---
ADMIN_USERNAME = 'admin'
ADMIN_PASSWORD = 'password'

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('logged_in'):
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function
# Database setup
DB_PATH = 'detections.db'

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS detections
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  source_ip TEXT,
                  dest_ip TEXT,
                  protocol TEXT,
                  attack_type TEXT,
                  is_attack INTEGER)''')
    conn.commit()
    conn.close()

def save_detection(data):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''INSERT INTO detections (timestamp, source_ip, dest_ip, protocol, attack_type, is_attack)
                     VALUES (?, ?, ?, ?, ?, ?)''',
                  (data['timestamp'], data['source_ip'], data['dest_ip'], 
                   data['protocol'], data['attack_type'], 1 if data['is_attack'] else 0))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Database error: {e}")

init_db()

# Global variables for simulation control
monitoring_active = False
simulation_thread = None

# Try to load files, handle case where they don't exist yet
try:
    model = joblib.load("model/trained_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    label_encoder = joblib.load("model/label_encoder.pkl")
    feature_columns = joblib.load("model/feature_columns.pkl")
    test_sample = joblib.load("model/test_sample.pkl")
    
    # Try to load simulation data
    archive_dir = "dataset/archive (2)"
    if os.path.exists(archive_dir) and os.path.isdir(archive_dir):
        print("Loading archive dataset for real-time simulation...")
        csv_files = [os.path.join(archive_dir, f) for f in os.listdir(archive_dir) if f.endswith('.csv')]
        if csv_files:
            # Let's pick a file that likely contains a mix of traffic
            file_path = csv_files[0]
            for f in csv_files:
                if "DDos" in f or "WebAttacks" in f:
                    file_path = f
                    break
            print(f"Loading {file_path} for simulation...")
            full_df = pd.read_csv(file_path)
        else:
            full_df = None
    elif os.path.exists("sample_test_data.csv"):
        print("Loading sample dataset for real-time simulation...")
        full_df = pd.read_csv("sample_test_data.csv")
    else:
        full_df = None

    if full_df is not None:
        full_df.columns = full_df.columns.str.strip()
        target_col = "Attack Type" if "Attack Type" in full_df.columns else "Label"
        
        # Create a sample for simulation (Mixed Traffic)
        if len(full_df) > 5000:
            simulation_data = full_df.sample(n=5000).reset_index(drop=True)
        else:
            simulation_data = full_df.reset_index(drop=True)
        
        # Keep track of target column for "based on dataset" monitoring
        simulation_target_col = target_col
        print(f"Simulation data loaded with {len(simulation_data)} rows.")
    else:
        simulation_data = None
        simulation_target_col = None
        
    print("Model and assets loaded successfully.")
except Exception as e:
    print(f"Warning: Could not load model assets. Error: {e}")
    model = None
    scaler = None
    label_encoder = None
    feature_columns = []
    test_sample = None
    simulation_data = None

def run_simulation():
    global monitoring_active
    while monitoring_active:
        if model is not None and simulation_data is not None:
            idx = random.randint(0, len(simulation_data) - 1)
            row = simulation_data.iloc[idx:idx+1]
            
            # Use label from dataset if available
            if simulation_target_col in row.columns:
                attack_type = row[simulation_target_col].values[0]
            else:
                # Fallback to model prediction
                features_scaled = scaler.transform(row[feature_columns])
                prediction_encoded = model.predict(features_scaled)
                attack_type = label_encoder.inverse_transform(prediction_encoded)[0]
            
            is_attack = str(attack_type).upper() not in ["NORMAL", "BENIGN", "NORMAL TRAFFIC"]
            display_type = "Malicious Traffic" if is_attack else "Normal Traffic"
            
            flow_info = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source_ip": f"192.168.1.{random.randint(1, 254)}",
                "dest_ip": f"10.0.0.{random.randint(1, 254)}",
                "protocol": random.choice(["TCP", "UDP", "HTTP"]),
                "attack_type": display_type,
                "is_attack": bool(is_attack)
            }
            
            save_detection(flow_info)
            socketio.emit('new_detection', flow_info)
            
        time.sleep(random.uniform(1.0, 3.0))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        if request.form['username'] == ADMIN_USERNAME and request.form['password'] == ADMIN_PASSWORD:
            session['logged_in'] = True
            flash('You were successfully logged in', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid credentials. Try again.', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    flash('You were successfully logged out', 'success')
    return redirect(url_for('login'))

@app.route('/')
@login_required
def home():
    sample_data_str = ""
    if test_sample is not None:
        sample_data_str = ",".join(map(str, test_sample.values[0]))
        
    return render_template('index.html', 
                           feature_count=len(feature_columns) if feature_columns else 0,
                           sample_data=sample_data_str)

@app.route('/api/history')
@login_required
def get_history():
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM detections ORDER BY id DESC LIMIT 50')
        rows = c.fetchall()
        history = [dict(row) for row in rows]
        # Convert 1/0 is_attack to boolean
        for item in history:
            item['is_attack'] = bool(item['is_attack'])
            # Standardize labels for display
            if item['is_attack']:
                item['attack_type'] = "Malicious Traffic"
            else:
                item['attack_type'] = "Normal Traffic"
        conn.close()
        return jsonify(history)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/stats')
@login_required
def get_stats():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # 1. Attack type distribution - Match the dashboard's system status (last 50)
        c.execute('''
            SELECT is_attack, COUNT(*) FROM (
                SELECT is_attack FROM detections ORDER BY id DESC LIMIT 50
            ) GROUP BY is_attack
        ''')
        counts = dict(c.fetchall())
        distribution = {
            "Normal Traffic": counts.get(0, 0),
            "Malicious Traffic": counts.get(1, 0)
        }
        
        # 2. Hourly trend
        c.execute("SELECT strftime('%H:00', timestamp) as hour, COUNT(*) FROM detections GROUP BY hour ORDER BY hour DESC LIMIT 12")
        trend = dict(c.fetchall())
        
        # 3. Top Source IPs
        c.execute('SELECT source_ip, COUNT(*) FROM detections GROUP BY source_ip ORDER BY COUNT(*) DESC LIMIT 5')
        top_ips = dict(c.fetchall())
        
        conn.close()
        return jsonify({
            "distribution": distribution,
            "trend": trend,
            "top_ips": top_ips
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@socketio.on('toggle_monitoring')
def handle_toggle(data):
    global monitoring_active, simulation_thread
    active = data.get('active', False)
    
    if active and not monitoring_active:
        monitoring_active = True
        simulation_thread = threading.Thread(target=run_simulation)
        simulation_thread.daemon = True
        simulation_thread.start()
        print("Monitoring started.")
        emit('status_update', {'status': 'active', 'message': 'Real-time monitoring started.'})
    else:
        monitoring_active = False
        print("Monitoring stopped.")
        emit('status_update', {'status': 'inactive', 'message': 'Real-time monitoring stopped.'})


if __name__ == "__main__":
    socketio.run(app, debug=True, use_reloader=False, port=5005, allow_unsafe_werkzeug=True)