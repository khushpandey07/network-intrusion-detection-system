# Network Intrusion Detection System

I built this project to detect cyberattacks in network traffic using 
machine learning. The idea came from wanting to understand how 
companies like CrowdStrike and Palo Alto actually detect threats 
at the network level.

# What it does

Takes raw network traffic data (CSV format) and classifies each 
connection as either normal traffic or a specific type of attack.
Built a live dashboard where you can upload traffic data and get 
instant threat analysis.

# Why two models?

I used two different approaches on purpose:

**Isolation Forest** — doesn't need to know what attacks look like 
beforehand. It just learns normal traffic patterns and flags anything 
that looks different. Good for catching unknown attacks.

**Random Forest** — trained on labeled examples of known attacks. 
100 decision trees vote on each connection and the majority wins. 
Good for identifying exactly what type of attack is happening.

# Dataset

Used the CICIDS-2017 dataset from the Canadian Institute for 
Cybersecurity. It contains real network traffic captured over 
a full week including actual attack scenarios.

- 529,481 network flow records
- 78 features per connection (packet size, flow duration, port numbers etc.)
- Attack types captured: DoS, DDoS, PortScan, BruteForce

# Results

- Trained on 423,584 samples, tested on 105,897
- Isolation Forest flagged 52,948 anomalies
- Random Forest hit 100% accuracy on Monday's dataset
- Note: Monday contains only BENIGN traffic. Full attack 
  classification requires Tuesday-Friday data from the same dataset.

# Stack

Python, scikit-learn, pandas, numpy, streamlit, matplotlib, seaborn

# Run it yourself

You'll need the CICIDS-2017 dataset from:
https://www.unb.ca/cic/datasets/ids-2017.html

Download MachineLearningCSV.zip, extract Monday-WorkingHours.pcap_ISCX.csv 
into the data/ folder.

Then:
pip install -r requirement.txt
python anomaly_detector.py
streamlit run dashboard.py

# What I learned

Before this I had never trained an ML model from scratch. 
I understood what Random Forest and Isolation Forest do 
conceptually but had never implemented them on real data. 
Working with 529K rows of actual network traffic taught me 
a lot about data cleaning, feature scaling, and why the 
scaler.transform() step is critical during inference.
