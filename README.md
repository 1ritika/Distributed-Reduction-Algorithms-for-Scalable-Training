# 🔗 Distributed Reduction Algorithms for Scalable Training

This project implements and compares **All-Reduce** and **Ring-Reduce** algorithms for distributed gradient aggregation in deep learning training, focusing on communication efficiency and scalability.

---

## 🚀 Overview
- Implemented **All-Reduce** and **Ring-Reduce** operations for distributed gradient synchronization.  
- Simulated data-parallel training to analyze **communication overhead**, **latency**, and **scaling behavior** with increasing node count.  
- Evaluated trade-offs between **bandwidth utilization** and **synchronization time** across communication topologies.  

---

## 🧠 Key Insights
- **All-Reduce** achieves lower latency for small cluster sizes but scales poorly with increasing nodes.  
- **Ring-Reduce** provides better bandwidth utilization and linear scalability at the cost of higher per-step latency.  
- Demonstrated the impact of communication architecture on distributed model convergence efficiency.

---

## 📈 Results Summary
| Algorithm | Nodes | Bandwidth Utilization | Communication Overhead | Scalability |
|------------|--------|-----------------------|-------------------------|--------------|
| All-Reduce | 4 | Moderate | Low | ⚠️ Limited |
| Ring-Reduce | 4 | **High** | Moderate | ✅ Scalable |

---

## 🛠️ Requirements
```bash
pip install numpy matplotlib
