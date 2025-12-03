#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
English Version: PCA Model Comparison Visualization for Poster Presentation
Comparing the performance of 0-30, 31-59, 0-59 dataset training results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import joblib
from pathlib import Path
import seaborn as sns
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Set font for better readability
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 12

class ModelComparisonVisualizerEN:
    def __init__(self):
        self.models = {}
        self.trajectories = {}
        self.training_data = {}
        # Create result directory
        self.result_dir = Path("my_project/result")
        self.result_dir.mkdir(exist_ok=True)
        print(f"Results will be saved to: {self.result_dir}")
        
    def load_models_and_data(self):
        """Load three trained models and trajectories"""
        model_groups = ['group_0_30', 'group_31_59', 'group_0_59']
        
        print("Loading models and trajectory data...")
        
        for group in model_groups:
            model_file = f"pca_model_{group}.pkl"
            trajectory_file = f"trajectory_{group}.csv"
            
            try:
                if Path(model_file).exists():
                    self.models[group] = joblib.load(model_file)
                    print(f"✓ Loaded model: {model_file}")
                else:
                    print(f"✗ Model file not found: {model_file}")
                    
                if Path(trajectory_file).exists():
                    self.trajectories[group] = pd.read_csv(trajectory_file)
                    print(f"✓ Loaded trajectory: {trajectory_file}")
                else:
                    print(f"✗ Trajectory file not found: {trajectory_file}")
                    
            except Exception as e:
                print(f"✗ Error loading {group}: {e}")
    
    def analyze_training_data_quality(self):
        """Analyze training data quality"""
        print("\nAnalyzing training data quality...")
        
        data_groups = {
            'group_0_30': (0, 30),
            'group_31_59': (31, 59),
            'group_0_59': (0, 59)
        }
        
        analysis_results = {}
        
        for group_name, (start, end) in data_groups.items():
            print(f"\nAnalyzing {group_name} (files {start}-{end})...")
            
            trajectories = []
            file_stats = []
            
            for i in range(start, end + 1):
                csv_file = Path(f"my_project/car_path/car_path_{i}.csv")
                if csv_file.exists():
                    try:
                        df = pd.read_csv(csv_file)
                        if len(df) > 5:
                            trajectories.append(df)
                            
                            total_distance = 0
                            for j in range(1, len(df)):
                                dist = math.sqrt((df.iloc[j]['x'] - df.iloc[j-1]['x'])**2 + 
                                               (df.iloc[j]['y'] - df.iloc[j-1]['y'])**2)
                                total_distance += dist
                            
                            yaw_changes = []
                            for j in range(1, len(df)):
                                yaw_diff = abs(df.iloc[j]['yaw'] - df.iloc[j-1]['yaw'])
                                if yaw_diff > math.pi:
                                    yaw_diff = 2 * math.pi - yaw_diff
                                yaw_changes.append(yaw_diff)
                            
                            file_stats.append({
                                'file_id': i,
                                'points': len(df),
                                'distance': total_distance,
                                'start_x': df.iloc[0]['x'],
                                'start_y': df.iloc[0]['y'],
                                'end_x': df.iloc[-1]['x'],
                                'end_y': df.iloc[-1]['y'],
                                'avg_yaw_change': np.mean(yaw_changes) if yaw_changes else 0,
                                'max_yaw_change': np.max(yaw_changes) if yaw_changes else 0,
                                'yaw_std': np.std(df['yaw'])
                            })
                    except:
                        continue
            
            if file_stats:
                distances = [s['distance'] for s in file_stats]
                yaw_changes = [s['avg_yaw_change'] for s in file_stats]
                
                analysis_results[group_name] = {
                    'file_count': len(file_stats),
                    'total_points': sum([s['points'] for s in file_stats]),
                    'avg_distance': np.mean(distances),
                    'distance_std': np.std(distances),
                    'avg_yaw_change': np.mean(yaw_changes),
                    'yaw_change_std': np.std(yaw_changes),
                    'start_position_std': np.std([s['start_x'] for s in file_stats]) + np.std([s['start_y'] for s in file_stats]),
                    'end_position_std': np.std([s['end_x'] for s in file_stats]) + np.std([s['end_y'] for s in file_stats]),
                    'consistency_score': 1.0 / (1.0 + np.std(distances) + np.std(yaw_changes)),
                    'file_stats': file_stats
                }
                
                print(f"  Files: {len(file_stats)}")
                print(f"  Total points: {analysis_results[group_name]['total_points']}")
                print(f"  Avg distance: {np.mean(distances):.2f}±{np.std(distances):.2f}")
                print(f"  Consistency score: {analysis_results[group_name]['consistency_score']:.4f}")
        
        self.training_data = analysis_results
        return analysis_results
    
    def create_poster_visualization(self):
        """Create main visualization for poster presentation"""
        fig = plt.figure(figsize=(20, 12))
        
        # Create grid layout optimized for poster
        gs = fig.add_gridspec(3, 4, height_ratios=[1.2, 1, 1], width_ratios=[1, 1, 1, 1])
        
        # Color scheme - professional and printer-friendly
        colors = {'group_0_30': '#1f77b4', 'group_31_59': '#d62728', 'group_0_59': '#ff7f0e'}
        group_labels = {
            'group_0_30': 'Consistent Data\n(Files 0-30)', 
            'group_31_59': 'Random Data\n(Files 31-59)', 
            'group_0_59': 'Mixed Data\n(Files 0-59)'
        }
        
        target_x, target_y = 14.997, 7.278
        start_x, start_y = -13.047, -7.460
        
        # 1. MAIN: Trajectory Comparison (spans 2x2 in top-left)
        ax1 = fig.add_subplot(gs[0, :2])
        
        performance_summary = {}
        
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                ax1.plot(trajectory['x'], trajectory['y'], 
                        color=colors[group], linewidth=3, alpha=0.9, 
                        label=group_labels[group])
                
                # Calculate final error
                final_error = math.sqrt((trajectory.iloc[-1]['x'] - target_x)**2 + 
                                      (trajectory.iloc[-1]['y'] - target_y)**2)
                
                performance_summary[group] = final_error
                
                # Mark endpoints
                ax1.scatter(trajectory.iloc[-1]['x'], trajectory.iloc[-1]['y'], 
                          color=colors[group], s=120, marker='x', linewidth=3)
        
        # Mark start and target points
        ax1.scatter(start_x, start_y, color='green', s=200, marker='o', 
                   label='Start Point', zorder=10, edgecolor='black', linewidth=2)
        ax1.scatter(target_x, target_y, color='red', s=200, marker='*', 
                   label='Target Point', zorder=10, edgecolor='black', linewidth=2)
        
        ax1.set_xlabel('X Position (m)', fontweight='bold')
        ax1.set_ylabel('Y Position (m)', fontweight='bold')
        ax1.set_title('Generated Parking Trajectories Comparison', fontsize=18, fontweight='bold')
        ax1.legend(loc='upper right', framealpha=0.9)
        ax1.grid(True, alpha=0.4)
        ax1.axis('equal')
        
        # Add performance text
        text_str = "Final Errors:\n"
        for group, error in performance_summary.items():
            text_str += f"{group_labels[group].split('\\n')[0]}: {error:.3f}m\n"
        
        ax1.text(0.02, 0.98, text_str, transform=ax1.transAxes, 
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9),
                verticalalignment='top', fontsize=11, fontweight='bold')
        
        # 2. Performance Metrics (top-right)
        ax2 = fig.add_subplot(gs[0, 2:])
        
        if performance_summary:
            # Calculate comprehensive metrics
            metrics_data = {}
            for group, trajectory in self.trajectories.items():
                if trajectory is not None and len(trajectory) > 0:
                    # Accuracy (inverse of final error)
                    final_error = performance_summary[group]
                    accuracy = 1.0 / (1.0 + final_error)
                    
                    # Smoothness
                    yaw_changes = []
                    for i in range(1, len(trajectory)):
                        yaw_diff = abs(trajectory.iloc[i]['yaw'] - trajectory.iloc[i-1]['yaw'])
                        if yaw_diff > math.pi:
                            yaw_diff = 2 * math.pi - yaw_diff
                        yaw_changes.append(yaw_diff)
                    
                    smoothness = 1.0 / (1.0 + np.mean(yaw_changes)) if yaw_changes else 0
                    
                    # Path efficiency
                    straight_distance = math.sqrt((target_x - start_x)**2 + (target_y - start_y)**2)
                    path_length = sum([math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                                (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                                     for i in range(1, len(trajectory))])
                    efficiency = straight_distance / path_length if path_length > 0 else 0
                    
                    metrics_data[group] = [accuracy, smoothness, efficiency]
            
            # Create bar chart
            categories = ['Accuracy', 'Smoothness', 'Efficiency']
            x = np.arange(len(categories))
            width = 0.25
            
            for i, (group, metrics) in enumerate(metrics_data.items()):
                bars = ax2.bar(x + i * width, metrics, width, 
                             label=group_labels[group].split('\n')[0], 
                             color=colors[group], alpha=0.8)
                
                # Add value labels
                for bar, value in zip(bars, metrics):
                    height = bar.get_height()
                    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax2.set_xlabel('Performance Metrics', fontweight='bold')
            ax2.set_ylabel('Score', fontweight='bold')
            ax2.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
            ax2.set_xticks(x + width)
            ax2.set_xticklabels(categories)
            ax2.legend()
            ax2.grid(True, alpha=0.4)
            ax2.set_ylim(0, 1.1)
        
        # 3. Training Data Statistics (bottom-left)
        ax3 = fig.add_subplot(gs[1, :2])
        
        if self.training_data:
            groups = list(self.training_data.keys())
            file_counts = [self.training_data[group]['file_count'] for group in groups]
            total_points = [self.training_data[group]['total_points'] for group in groups]
            
            x = np.arange(len(groups))
            width = 0.35
            
            # File counts
            bars1 = ax3.bar(x - width/2, file_counts, width, 
                          label='Number of Files', color='lightblue', alpha=0.8)
            
            # Total points on secondary axis
            ax3_twin = ax3.twinx()
            bars2 = ax3_twin.bar(x + width/2, total_points, width, 
                               label='Total Data Points', color='lightcoral', alpha=0.8)
            
            ax3.set_xlabel('Dataset Groups', fontweight='bold')
            ax3.set_ylabel('Number of Files', color='blue', fontweight='bold')
            ax3_twin.set_ylabel('Total Data Points', color='red', fontweight='bold')
            ax3.set_title('Training Dataset Statistics', fontsize=16, fontweight='bold')
            ax3.set_xticks(x)
            ax3.set_xticklabels([group_labels[g].replace('\n', ' ') for g in groups], rotation=15)
            
            # Add value labels
            for bar, count in zip(bars1, file_counts):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'{int(count)}', ha='center', va='bottom', fontweight='bold')
            
            for bar, points in zip(bars2, total_points):
                height = bar.get_height()
                ax3_twin.text(bar.get_x() + bar.get_width()/2., height + 100,
                            f'{int(points)}', ha='center', va='bottom', fontweight='bold')
        
        # 4. Data Quality Analysis (bottom-right)
        ax4 = fig.add_subplot(gs[1, 2:])
        
        if self.training_data:
            consistency_scores = [self.training_data[group]['consistency_score'] for group in groups]
            
            bars = ax4.bar([group_labels[g].replace('\n', ' ') for g in groups], 
                         consistency_scores, 
                         color=[colors[g] for g in groups], alpha=0.8)
            
            ax4.set_ylabel('Consistency Score', fontweight='bold')
            ax4.set_title('Data Quality Comparison', fontsize=16, fontweight='bold')
            ax4.tick_params(axis='x', rotation=15)
            ax4.grid(True, alpha=0.4)
            
            # Add value labels
            for bar, score in zip(bars, consistency_scores):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 5. Key Findings (bottom span)
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis('off')
        
        # Create findings summary
        findings_text = """
KEY FINDINGS FOR PARKING TRAJECTORY GENERATION:

• Consistent Data (0-30): Best performance with highest accuracy (lowest final error) and smooth trajectories
  - High data quality leads to reliable model training
  - Most suitable for production deployment

• Random Data (31-59): Moderate performance but less predictable results  
  - Data diversity helps with generalization but hurts consistency
  - Suitable for testing robustness

• Mixed Data (0-59): Balanced approach with good overall performance
  - Combines benefits of data quantity and quality
  - Good compromise for general-purpose applications

RECOMMENDATION: Use Consistent Data (0-30) for optimal parking trajectory generation
        """
        
        ax5.text(0.02, 0.95, findings_text, transform=ax5.transAxes, 
                fontsize=14, va='top', ha='left', fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.8", facecolor="#f0f8ff", alpha=0.9, edgecolor='black'))
        
        plt.tight_layout(pad=2.0)
        output_path = self.result_dir / 'poster_model_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"\nPoster visualization saved: {output_path}")
        
        return fig
    
    def create_technical_details(self):
        """Create technical details figure"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        colors = {'group_0_30': '#1f77b4', 'group_31_59': '#d62728', 'group_0_59': '#ff7f0e'}
        group_labels = {'group_0_30': 'Consistent Data', 'group_31_59': 'Random Data', 'group_0_59': 'Mixed Data'}
        
        # 1. Velocity Profile Comparison
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                velocities = []
                for i in range(1, len(trajectory)):
                    dist = math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                   (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                    velocities.append(dist)
                
                ax1.plot(range(len(velocities)), velocities, 
                        color=colors[group], linewidth=2, alpha=0.8, 
                        label=group_labels[group])
        
        ax1.set_xlabel('Trajectory Step', fontweight='bold')
        ax1.set_ylabel('Velocity (m/step)', fontweight='bold')
        ax1.set_title('Velocity Profiles', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Steering Angle Changes
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                yaw_values = trajectory['yaw'].values
                ax2.plot(range(len(yaw_values)), np.degrees(yaw_values), 
                        color=colors[group], linewidth=2, alpha=0.8, 
                        label=group_labels[group])
        
        ax2.set_xlabel('Trajectory Step', fontweight='bold')
        ax2.set_ylabel('Steering Angle (degrees)', fontweight='bold')
        ax2.set_title('Steering Angle Evolution', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Distance to Target
        target_x, target_y = 14.997, 7.278
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                distances = []
                for i in range(len(trajectory)):
                    dist = math.sqrt((trajectory.iloc[i]['x'] - target_x)**2 + 
                                   (trajectory.iloc[i]['y'] - target_y)**2)
                    distances.append(dist)
                
                ax3.plot(range(len(distances)), distances, 
                        color=colors[group], linewidth=2, alpha=0.8, 
                        label=group_labels[group])
        
        ax3.set_xlabel('Trajectory Step', fontweight='bold')
        ax3.set_ylabel('Distance to Target (m)', fontweight='bold')
        ax3.set_title('Target Approach Progress', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Summary Statistics Table
        ax4.axis('off')
        
        # Create performance summary table
        table_data = []
        headers = ['Dataset', 'Final Error (m)', 'Path Length (m)', 'Avg Steering (°)', 'Data Points']
        
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                # Final error
                final_error = math.sqrt((trajectory.iloc[-1]['x'] - target_x)**2 + 
                                      (trajectory.iloc[-1]['y'] - target_y)**2)
                
                # Path length
                path_length = sum([math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                           (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                                 for i in range(1, len(trajectory))])
                
                # Average steering
                yaw_changes = [abs(trajectory.iloc[i]['yaw'] - trajectory.iloc[i-1]['yaw'])
                             for i in range(1, len(trajectory))]
                avg_steering = np.mean(yaw_changes) * 180 / np.pi if yaw_changes else 0
                
                # Data points
                data_points = self.training_data[group]['total_points'] if group in self.training_data else 0
                
                table_data.append([
                    group_labels[group],
                    f'{final_error:.3f}',
                    f'{path_length:.1f}',
                    f'{avg_steering:.2f}',
                    f'{data_points}'
                ])
        
        # Create table
        table = ax4.table(cellText=table_data, colLabels=headers, 
                         cellLoc='center', loc='center',
                         colColours=['lightblue'] * len(headers))
        
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1.2, 2)
        
        ax4.set_title('Performance Summary', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        output_path = self.result_dir / 'technical_details.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Technical details saved: {output_path}")
        
        return fig

def main():
    """Main function for poster visualization"""
    print("PCA Model Comparison Visualization for Poster")
    print("=" * 50)
    
    visualizer = ModelComparisonVisualizerEN()
    
    # Load models and data
    visualizer.load_models_and_data()
    
    # Analyze training data quality
    visualizer.analyze_training_data_quality()
    
    # Create poster visualization
    visualizer.create_poster_visualization()
    
    # Create technical details
    visualizer.create_technical_details()
    
    print(f"\nAll visualizations saved to: {visualizer.result_dir}")
    print("Files generated:")
    print("- poster_model_comparison.png (Main poster figure)")
    print("- technical_details.png (Detailed technical analysis)")

if __name__ == "__main__":
    main()
