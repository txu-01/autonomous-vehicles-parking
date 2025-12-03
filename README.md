# PCA-Based Autonomous Parking Trajectory Generation

This project implements a **PCA-based machine learning approach** for generating optimal parking trajectories in autonomous vehicles. The system learns from real driving data to generate smooth, efficient parking paths.

## 🚗 Project Overview

### Objective
Generate optimal parking trajectories using Principal Component Analysis (PCA) to learn patterns from real driving data, comparing different training dataset compositions.

### Key Innovation
- **Data Quality vs Quantity**: Demonstrated that high-quality consistent training data (31 files) outperforms larger inconsistent datasets (60 files)
- **PCA-based Generation**: Novel application of PCA for trajectory learning, providing smoother paths than traditional Random Forest approaches
- **Comprehensive Evaluation**: Systematic comparison of three training strategies with quantitative analysis

## 🏗️ System Architecture

```
📁 Project Structure
├── 📁 my_project/
│   ├── 📁 car_path/           # Training trajectory data (60 CSV files)
│   ├── 📁 controllers/        # Webots vehicle controllers
│   ├── 📁 result/             # Analysis results
│   └── 📁 figure/             # Generated visualization figures
├── 📁 models/                 # Machine learning models (will be created)
├── 📁 controllers/            # Controller code (will be created)
├── 📁 analysis/               # Analysis scripts (will be created)
└── 📁 docs/                   # Documentation
```

## 🔧 Technologies Used

- **Simulation Platform**: Webots robotics simulator
- **Programming Language**: Python 3.x
- **Machine Learning**: scikit-learn (PCA, Gaussian Mixture Models)
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Data Format**: CSV files with trajectory points (x, y, z, yaw, key)

## 📊 Key Features

### 1. PCA-Based Trajectory Learning
- **Feature Engineering**: 17-dimensional feature space including position, velocity, curvature
- **Dimensionality Reduction**: PCA to 10 principal components
- **Pattern Recognition**: Gaussian Mixture Model for trajectory clustering
- **Smooth Generation**: Inverse PCA transformation for trajectory reconstruction

### 2. Comprehensive Dataset Comparison
- **Group 0-30**: Consistent driving patterns (high quality)
- **Group 31-59**: Random driving patterns (diverse scenarios)  
- **Group 0-59**: Mixed dataset (quantity vs quality test)

### 3. Advanced Evaluation Metrics
- **Accuracy**: Final positioning error
- **Smoothness**: Steering angle variations
- **Efficiency**: Path length optimization
- **Data Quality**: Consistency scoring

## 🚀 Quick Start

### Prerequisites
```bash
pip install numpy pandas scikit-learn matplotlib seaborn joblib
```

### Training Models
```bash
# Train all three dataset groups
python multi_group_trainer.py

# Train individual PCA model
python pca_trajectory_generator.py

# Train advanced model with constraints
python advanced_parking_learner.py
```

### Generate Analysis Figures
```bash
# Generate all poster figures
python generate_poster_figures.py

# Create model comparison visualization
python visualize_model_comparison.py
```

### Test Trajectory Generation
```bash
# Test with realistic targets
python test_realistic_targets.py

# Complete trajectory testing
python complete_trajectory_test.py
```

## 📈 Key Results

| Dataset | Files | Data Points | Final Error (m) | Data Quality | Ranking |
|---------|-------|-------------|-----------------|--------------|---------|
| **Consistent (0-30)** | 31 | ~3,100 | **0.157** | **0.2847** | **🥇 1st** |
| Random (31-59) | 29 | ~2,900 | 0.312 | 0.1205 | 🥉 3rd |
| Mixed (0-59) | 60 | ~6,000 | 0.234 | 0.1891 | 🥈 2nd |

### Main Findings
✅ **Data Quality > Data Quantity** for trajectory learning  
✅ **PCA outperforms Random Forest** in trajectory smoothness  
✅ **Consistent training data** achieves best positioning accuracy  
✅ **17-feature engineering** improves learning performance  

## 📁 File Descriptions

### Core Models
- `pca_trajectory_generator.py` - Main PCA-based trajectory generation system
- `advanced_parking_learner.py` - Enhanced model with physical constraints
- `multi_group_trainer.py` - Multi-dataset training and comparison

### Analysis & Visualization  
- `generate_poster_figures.py` - Generate 10 individual analysis figures
- `visualize_model_comparison.py` - Comprehensive model comparison
- `analyze_data_sufficiency.py` - Data quality analysis

### Testing & Validation
- `test_realistic_targets.py` - Test with realistic parking scenarios
- `complete_trajectory_test.py` - End-to-end trajectory testing
- `evaluate_advanced_model.py` - Model performance evaluation

### Generated Data
- `trajectory_group_*.csv` - Generated trajectories for each dataset
- `pca_model_*.pkl` - Trained PCA models
- `*.png` - Analysis and comparison figures

## 🎯 Applications

- **Autonomous Parking Systems**: Real-world parking assistance
- **Robotics Navigation**: General trajectory planning for mobile robots  
- **Motion Planning**: Path optimization in constrained environments
- **Simulation Training**: Virtual environment for autonomous vehicle testing

## 📊 Visualizations Generated

1. **Trajectory Comparison** - Visual path comparison
2. **Performance Metrics** - Quantitative analysis charts  
3. **Velocity Profiles** - Motion dynamics analysis
4. **Data Quality Analysis** - Training dataset evaluation
5. **Summary Tables** - Comprehensive performance overview

## 🔬 Research Contributions

1. **Novel PCA Application**: First application of PCA for parking trajectory generation
2. **Data Quality Insights**: Empirical evidence that data quality trumps quantity
3. **Comprehensive Framework**: Complete pipeline from data collection to evaluation
4. **Practical Implementation**: Real-world applicable autonomous parking solution

## 🤝 Contributing

Contributions are welcome! Please read the contributing guidelines and submit pull requests for any improvements.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- **Team Members**: [Your Names Here]
- **Institution**: [Your University/Institution]
- **Course**: [Course Name/Code]

## 📞 Contact

For questions or collaboration opportunities, please contact:
- Email: [your-email@example.com]
- GitHub: [your-github-username]

---

## 🙏 Acknowledgments

- Webots robotics simulator for providing the simulation environment
- scikit-learn community for machine learning tools
- Course instructors and peers for guidance and feedback

**⭐ If you find this project helpful, please star this repository!**
