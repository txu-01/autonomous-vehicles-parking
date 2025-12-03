#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Individual Figure Generator for Poster Presentation
Generates 10 separate figures for detailed analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import joblib
from pathlib import Path
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set professional styling
plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 14
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['legend.fontsize'] = 14
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

class IndividualFigureGenerator:
    def __init__(self):
        self.models = {}
        self.trajectories = {}
        self.training_data = {}
        
        # Create figure directory
        self.figure_dir = Path("my_project/figure")
        self.figure_dir.mkdir(exist_ok=True)
        print(f"Figures will be saved to: {self.figure_dir}")
        
        # Color scheme and labels
        self.colors = {'group_0_30': '#1f77b4', 'group_31_59': '#d62728', 'group_0_59': '#ff7f0e'}
        self.group_labels = {
            'group_0_30': 'Consistent Data (0-30)', 
            'group_31_59': 'Random Data (31-59)', 
            'group_0_59': 'Mixed Data (0-59)'
        }
        
        self.target_x, self.target_y = 14.997, 7.278
        self.start_x, self.start_y = -13.047, -7.460
        
    def load_all_data(self):
        """Load models, trajectories, and analyze training data"""
        # Load models and trajectories
        model_groups = ['group_0_30', 'group_31_59', 'group_0_59']
        
        for group in model_groups:
            model_file = f"pca_model_{group}.pkl"
            trajectory_file = f"trajectory_{group}.csv"
            
            try:
                if Path(model_file).exists():
                    self.models[group] = joblib.load(model_file)
                if Path(trajectory_file).exists():
                    self.trajectories[group] = pd.read_csv(trajectory_file)
            except Exception as e:
                print(f"Error loading {group}: {e}")
        
        # Analyze training data
        self.analyze_training_data()
    
    def analyze_training_data(self):
        """Analyze training data quality"""
        data_groups = {
            'group_0_30': (0, 30),
            'group_31_59': (31, 59),
            'group_0_59': (0, 59)
        }
        
        for group_name, (start, end) in data_groups.items():
            file_stats = []
            
            for i in range(start, end + 1):
                csv_file = Path(f"my_project/car_path/car_path_{i}.csv")
                if csv_file.exists():
                    try:
                        df = pd.read_csv(csv_file)
                        if len(df) > 5:
                            total_distance = sum([
                                math.sqrt((df.iloc[j]['x'] - df.iloc[j-1]['x'])**2 + 
                                         (df.iloc[j]['y'] - df.iloc[j-1]['y'])**2)
                                for j in range(1, len(df))
                            ])
                            
                            yaw_changes = [
                                abs(df.iloc[j]['yaw'] - df.iloc[j-1]['yaw'])
                                for j in range(1, len(df))
                            ]
                            
                            file_stats.append({
                                'file_id': i,
                                'points': len(df),
                                'distance': total_distance,
                                'start_x': df.iloc[0]['x'],
                                'start_y': df.iloc[0]['y'],
                                'end_x': df.iloc[-1]['x'],
                                'end_y': df.iloc[-1]['y'],
                                'avg_yaw_change': np.mean(yaw_changes) if yaw_changes else 0
                            })
                    except:
                        continue
            
            if file_stats:
                distances = [s['distance'] for s in file_stats]
                yaw_changes = [s['avg_yaw_change'] for s in file_stats]
                
                self.training_data[group_name] = {
                    'file_count': len(file_stats),
                    'total_points': sum([s['points'] for s in file_stats]),
                    'avg_distance': np.mean(distances),
                    'distance_std': np.std(distances),
                    'avg_yaw_change': np.mean(yaw_changes),
                    'yaw_change_std': np.std(yaw_changes),
                    'consistency_score': 1.0 / (1.0 + np.std(distances) + np.std(yaw_changes)),
                    'file_stats': file_stats
                }
    
    def figure_01_trajectory_comparison(self):
        """Figure 1: Main trajectory comparison"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        performance_summary = {}
        
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                ax.plot(trajectory['x'], trajectory['y'], 
                       color=self.colors[group], linewidth=4, alpha=0.9, 
                       label=self.group_labels[group])
                
                final_error = math.sqrt((trajectory.iloc[-1]['x'] - self.target_x)**2 + 
                                      (trajectory.iloc[-1]['y'] - self.target_y)**2)
                performance_summary[group] = final_error
                
                # Mark endpoint
                ax.scatter(trajectory.iloc[-1]['x'], trajectory.iloc[-1]['y'], 
                          color=self.colors[group], s=150, marker='x', linewidth=4)
        
        # Mark start and target
        ax.scatter(self.start_x, self.start_y, color='green', s=250, marker='o', 
                  label='Start Point', zorder=10, edgecolor='black', linewidth=2)
        ax.scatter(self.target_x, self.target_y, color='red', s=250, marker='*', 
                  label='Target Point', zorder=10, edgecolor='black', linewidth=2)
        
        ax.set_xlabel('X Position (m)', fontweight='bold')
        ax.set_ylabel('Y Position (m)', fontweight='bold')
        ax.set_title('Generated Parking Trajectories Comparison', fontweight='bold')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.4)
        ax.axis('equal')
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '01_trajectory_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 1: Trajectory comparison saved")
    
    def figure_02_performance_metrics(self):
        """Figure 2: Performance metrics bar chart"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        metrics_data = {}
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                # Calculate metrics
                final_error = math.sqrt((trajectory.iloc[-1]['x'] - self.target_x)**2 + 
                                      (trajectory.iloc[-1]['y'] - self.target_y)**2)
                accuracy = 1.0 / (1.0 + final_error)
                
                yaw_changes = [abs(trajectory.iloc[i]['yaw'] - trajectory.iloc[i-1]['yaw'])
                             for i in range(1, len(trajectory))]
                smoothness = 1.0 / (1.0 + np.mean(yaw_changes)) if yaw_changes else 0
                
                straight_distance = math.sqrt((self.target_x - self.start_x)**2 + (self.target_y - self.start_y)**2)
                path_length = sum([math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                           (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                                 for i in range(1, len(trajectory))])
                efficiency = straight_distance / path_length if path_length > 0 else 0
                
                metrics_data[group] = [accuracy, smoothness, efficiency]
        
        # Create grouped bar chart
        categories = ['Accuracy', 'Smoothness', 'Path Efficiency']
        x = np.arange(len(categories))
        width = 0.25
        
        for i, (group, metrics) in enumerate(metrics_data.items()):
            bars = ax.bar(x + i * width, metrics, width, 
                         label=self.group_labels[group], 
                         color=self.colors[group], alpha=0.8)
            
            # Add value labels
            for bar, value in zip(bars, metrics):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_xlabel('Performance Metrics', fontweight='bold')
        ax.set_ylabel('Score (0-1)', fontweight='bold')
        ax.set_title('Model Performance Comparison', fontweight='bold')
        ax.set_xticks(x + width)
        ax.set_xticklabels(categories)
        ax.legend()
        ax.grid(True, alpha=0.4)
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '02_performance_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 2: Performance metrics saved")
    
    def figure_03_velocity_profiles(self):
        """Figure 3: Velocity profiles comparison"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                velocities = []
                for i in range(1, len(trajectory)):
                    dist = math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                   (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                    velocities.append(dist)
                
                ax.plot(range(len(velocities)), velocities, 
                       color=self.colors[group], linewidth=3, alpha=0.8, 
                       label=self.group_labels[group])
        
        ax.set_xlabel('Trajectory Step', fontweight='bold')
        ax.set_ylabel('Velocity (m/step)', fontweight='bold')
        ax.set_title('Velocity Profiles Comparison', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.4)
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '03_velocity_profiles.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 3: Velocity profiles saved")
    
    def figure_04_steering_angles(self):
        """Figure 4: Steering angle evolution"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                yaw_values = trajectory['yaw'].values
                ax.plot(range(len(yaw_values)), np.degrees(yaw_values), 
                       color=self.colors[group], linewidth=3, alpha=0.8, 
                       label=self.group_labels[group])
        
        ax.set_xlabel('Trajectory Step', fontweight='bold')
        ax.set_ylabel('Steering Angle (degrees)', fontweight='bold')
        ax.set_title('Steering Angle Evolution', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.4)
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '04_steering_angles.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 4: Steering angles saved")
    
    def figure_05_distance_to_target(self):
        """Figure 5: Distance to target over time"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                distances = []
                for i in range(len(trajectory)):
                    dist = math.sqrt((trajectory.iloc[i]['x'] - self.target_x)**2 + 
                                   (trajectory.iloc[i]['y'] - self.target_y)**2)
                    distances.append(dist)
                
                ax.plot(range(len(distances)), distances, 
                       color=self.colors[group], linewidth=3, alpha=0.8, 
                       label=self.group_labels[group])
        
        ax.set_xlabel('Trajectory Step', fontweight='bold')
        ax.set_ylabel('Distance to Target (m)', fontweight='bold')
        ax.set_title('Target Approach Progress', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.4)
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '05_distance_to_target.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 5: Distance to target saved")
    
    def figure_06_training_data_stats(self):
        """Figure 6: Training data statistics"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        if self.training_data:
            groups = list(self.training_data.keys())
            file_counts = [self.training_data[group]['file_count'] for group in groups]
            total_points = [self.training_data[group]['total_points'] for group in groups]
            
            # File counts
            bars1 = ax1.bar([self.group_labels[g] for g in groups], file_counts, 
                          color=[self.colors[g] for g in groups], alpha=0.8)
            
            ax1.set_ylabel('Number of Files', fontweight='bold')
            ax1.set_title('Training Files per Dataset', fontweight='bold')
            ax1.grid(True, alpha=0.4)
            
            for bar, count in zip(bars1, file_counts):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'{int(count)}', ha='center', va='bottom', fontweight='bold')
            
            # Total points
            bars2 = ax2.bar([self.group_labels[g] for g in groups], total_points, 
                          color=[self.colors[g] for g in groups], alpha=0.8)
            
            ax2.set_ylabel('Total Data Points', fontweight='bold')
            ax2.set_title('Total Training Data Points', fontweight='bold')
            ax2.grid(True, alpha=0.4)
            
            for bar, points in zip(bars2, total_points):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 100,
                        f'{int(points)}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '06_training_data_stats.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 6: Training data statistics saved")
    
    def figure_07_data_quality(self):
        """Figure 7: Data quality comparison"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        if self.training_data:
            groups = list(self.training_data.keys())
            consistency_scores = [self.training_data[group]['consistency_score'] for group in groups]
            
            bars = ax.bar([self.group_labels[g] for g in groups], consistency_scores, 
                         color=[self.colors[g] for g in groups], alpha=0.8)
            
            ax.set_ylabel('Data Consistency Score', fontweight='bold')
            ax.set_title('Training Data Quality Comparison', fontweight='bold')
            ax.grid(True, alpha=0.4)
            ax.set_ylim(0, max(consistency_scores) * 1.2)
            
            for bar, score in zip(bars, consistency_scores):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                       f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '07_data_quality.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 7: Data quality comparison saved")
    
    def figure_08_final_errors(self):
        """Figure 8: Final positioning errors"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        final_errors = {}
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                final_error = math.sqrt((trajectory.iloc[-1]['x'] - self.target_x)**2 + 
                                      (trajectory.iloc[-1]['y'] - self.target_y)**2)
                final_errors[group] = final_error
        
        if final_errors:
            groups = list(final_errors.keys())
            errors = list(final_errors.values())
            
            bars = ax.bar([self.group_labels[g] for g in groups], errors, 
                         color=[self.colors[g] for g in groups], alpha=0.8)
            
            ax.set_ylabel('Final Positioning Error (m)', fontweight='bold')
            ax.set_title('Final Positioning Accuracy Comparison', fontweight='bold')
            ax.grid(True, alpha=0.4)
            
            for bar, error in zip(bars, errors):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{error:.3f}m', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '08_final_errors.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 8: Final errors saved")
    
    def figure_09_path_efficiency(self):
        """Figure 9: Path efficiency analysis"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        path_data = {}
        straight_distance = math.sqrt((self.target_x - self.start_x)**2 + (self.target_y - self.start_y)**2)
        
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                path_length = sum([math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                           (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                                 for i in range(1, len(trajectory))])
                
                efficiency = straight_distance / path_length if path_length > 0 else 0
                path_data[group] = {
                    'path_length': path_length,
                    'efficiency': efficiency
                }
        
        if path_data:
            groups = list(path_data.keys())
            efficiencies = [path_data[g]['efficiency'] for g in groups]
            path_lengths = [path_data[g]['path_length'] for g in groups]
            
            # Create dual-axis plot
            ax2 = ax.twinx()
            
            bars1 = ax.bar([self.group_labels[g] for g in groups], efficiencies, 
                          color=[self.colors[g] for g in groups], alpha=0.7, 
                          label='Path Efficiency')
            
            line1 = ax2.plot([self.group_labels[g] for g in groups], path_lengths, 
                           'ro-', linewidth=3, markersize=10, label='Path Length')
            
            ax.set_ylabel('Path Efficiency', color='blue', fontweight='bold')
            ax2.set_ylabel('Path Length (m)', color='red', fontweight='bold')
            ax.set_title('Path Efficiency Analysis', fontweight='bold')
            ax.grid(True, alpha=0.4)
            
            # Add efficiency labels
            for bar, eff in zip(bars1, efficiencies):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{eff:.3f}', ha='center', va='bottom', fontweight='bold')
            
            # Add straight-line reference
            ax2.axhline(y=straight_distance, color='green', linestyle='--', 
                       linewidth=2, label=f'Straight Line ({straight_distance:.1f}m)')
            
            # Combine legends
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '09_path_efficiency.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 9: Path efficiency saved")
    
    def figure_10_summary_table(self):
        """Figure 10: Comprehensive summary table"""
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis('off')
        
        # Prepare table data
        table_data = []
        headers = ['Dataset', 'Files', 'Data Points', 'Final Error (m)', 
                  'Path Length (m)', 'Avg Steering (°)', 'Data Quality', 'Ranking']
        
        summary_scores = {}
        
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                # Final error
                final_error = math.sqrt((trajectory.iloc[-1]['x'] - self.target_x)**2 + 
                                      (trajectory.iloc[-1]['y'] - self.target_y)**2)
                
                # Path length
                path_length = sum([math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                           (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                                 for i in range(1, len(trajectory))])
                
                # Average steering
                yaw_changes = [abs(trajectory.iloc[i]['yaw'] - trajectory.iloc[i-1]['yaw'])
                             for i in range(1, len(trajectory))]
                avg_steering = np.mean(yaw_changes) * 180 / np.pi if yaw_changes else 0
                
                # Data info
                files = self.training_data[group]['file_count'] if group in self.training_data else 0
                data_points = self.training_data[group]['total_points'] if group in self.training_data else 0
                quality = self.training_data[group]['consistency_score'] if group in self.training_data else 0
                
                # Calculate overall score
                accuracy_score = 1.0 / (1.0 + final_error)
                efficiency_score = 1.0 / (1.0 + path_length / 30.0)  # Normalized
                quality_score = quality
                overall_score = (accuracy_score * 0.4 + efficiency_score * 0.3 + quality_score * 0.3)
                
                summary_scores[group] = overall_score
                
                table_data.append([
                    self.group_labels[group],
                    f'{files}',
                    f'{data_points}',
                    f'{final_error:.3f}',
                    f'{path_length:.1f}',
                    f'{avg_steering:.2f}',
                    f'{quality:.4f}',
                    ''  # Will fill ranking after sorting
                ])
        
        # Add rankings
        sorted_groups = sorted(summary_scores.items(), key=lambda x: x[1], reverse=True)
        rankings = {group: i+1 for i, (group, _) in enumerate(sorted_groups)}
        
        for row in table_data:
            group_name = row[0]
            for group, label in self.group_labels.items():
                if label == group_name:
                    row[7] = f'{rankings[group]}'
                    break
        
        # Create table
        table = ax.table(cellText=table_data, colLabels=headers, 
                        cellLoc='center', loc='center')
        
        table.auto_set_font_size(False)
        table.set_fontsize(14)
        table.scale(1.3, 2.5)
        
        # Color code the ranking column
        for i, row in enumerate(table_data):
            ranking = int(row[7])
            if ranking == 1:
                table[(i+1, 7)].set_facecolor('#90EE90')  # Light green for best
            elif ranking == 2:
                table[(i+1, 7)].set_facecolor('#FFE4B5')  # Light orange for second
            else:
                table[(i+1, 7)].set_facecolor('#FFB6C1')  # Light red for third
        
        # Style headers
        for j in range(len(headers)):
            table[(0, j)].set_facecolor('#4472C4')
            table[(0, j)].set_text_props(weight='bold', color='white')
        
        ax.set_title('Comprehensive Performance Summary', fontsize=20, fontweight='bold', pad=30)
        
        # Add legend for rankings
        legend_text = "Rankings based on combined accuracy (40%), efficiency (30%), and data quality (30%)"
        ax.text(0.5, 0.05, legend_text, transform=ax.transAxes, ha='center', 
               fontsize=12, style='italic')
        
        plt.tight_layout()
        plt.savefig(self.figure_dir / '10_summary_table.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Figure 10: Summary table saved")
    
    def generate_all_figures(self):
        """Generate all 10 figures"""
        print("Generating 10 individual figures for poster presentation...")
        print("=" * 60)
        
        self.load_all_data()
        
        self.figure_01_trajectory_comparison()
        self.figure_02_performance_metrics()
        self.figure_03_velocity_profiles()
        self.figure_04_steering_angles()
        self.figure_05_distance_to_target()
        self.figure_06_training_data_stats()
        self.figure_07_data_quality()
        self.figure_08_final_errors()
        self.figure_09_path_efficiency()
        self.figure_10_summary_table()
        
        print("=" * 60)
        print(f"All 10 figures saved to: {self.figure_dir}")
        print("\\nFigure descriptions:")
        print("01_trajectory_comparison.png - Main trajectory paths comparison")
        print("02_performance_metrics.png - Accuracy, smoothness, efficiency metrics")
        print("03_velocity_profiles.png - Velocity changes along trajectories")
        print("04_steering_angles.png - Steering angle evolution")
        print("05_distance_to_target.png - Target approach progress")
        print("06_training_data_stats.png - Training dataset statistics")
        print("07_data_quality.png - Data consistency comparison")
        print("08_final_errors.png - Final positioning accuracy")
        print("09_path_efficiency.png - Path efficiency analysis")
        print("10_summary_table.png - Comprehensive performance summary")

def main():
    generator = IndividualFigureGenerator()
    generator.generate_all_figures()

if __name__ == "__main__":
    main()
