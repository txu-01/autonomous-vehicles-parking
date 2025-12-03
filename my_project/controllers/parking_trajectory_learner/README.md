# 停车轨迹学习器

基于机器学习的停车轨迹生成系统，可以从现有的CSV轨迹数据中学习最佳停车策略。

## 功能特性

- 从多个CSV文件中学习车辆轨迹模式
- 基于随机森林算法生成最优停车轨迹  
- 支持自定义起点和目标停车位
- 自动处理轨迹数据预处理和特征工程
- 生成符合Webots仿真格式的CSV轨迹文件

## 文件结构

```
parking_trajectory_learner/
├── parking_trajectory_learner.py  # 主要的学习器类
├── demo.py                        # 使用演示和交互式界面
├── requirements.txt               # Python依赖包
└── README.md                      # 说明文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 基本使用

```python
from parking_trajectory_learner import ParkingTrajectoryLearner

# 创建学习器
start_point = (-13.0, -7.5, 0.0)  # 起点坐标 (x, y, yaw)
learner = ParkingTrajectoryLearner(start_point)

# 训练模型
csv_folder = r"path/to/your/csv/files"
learner.train_model(csv_folder)

# 生成轨迹
target_spot = (2.8, 6.0, 1.57)  # 目标停车位 (x, y, yaw)
trajectory = learner.generate_optimal_trajectory(target_spot)

# 保存结果
learner.save_trajectory_to_csv(trajectory, "optimal_parking.csv")
```

### 2. 交互式演示

```bash
python demo.py
```

选择选项进行：
- 快速演示训练和轨迹生成
- 自定义目标停车位  
- 分析现有轨迹数据

## 输入数据格式

CSV文件需要包含以下列：
- `x`: X坐标位置
- `y`: Y坐标位置  
- `z`: Z坐标位置（高度）
- `yaw`: 车辆朝向角（弧度）
- `key`: 控制键（UP/DOWN/LEFT/RIGHT/NONE）

示例：
```csv
x,y,z,yaw,key
-13.0472,-7.45975,0.1705552,0,NONE
-12.99355287,-7.459843281,0.158207136,0.030302458,UP
...
```

## 输出数据格式

生成的轨迹文件包含：
- `x,y,z`: 位置坐标
- `yaw`: 朝向角
- `velocity`: 建议速度
- `key`: 控制指令（通常为NONE）

## 算法原理

### 特征提取
- 相对位置（相对于起点）
- 当前朝向和速度
- 到目标的距离和角度
- 目标相对角度

### 训练目标  
- 下一时刻的速度
- 下一时刻的转向角变化

### 模型架构
- 随机森林回归器
- 200个决策树
- 支持多输出回归

## 参数调整

### 学习器参数
```python
learner = ParkingTrajectoryLearner(start_point)
```

### 轨迹生成参数
```python
trajectory = learner.generate_optimal_trajectory(
    target_parking_spot=(x, y, yaw),
    max_steps=200  # 最大生成步数
)
```

## 注意事项

1. **起点设置**: 确保起点坐标与实际车辆初始位置一致
2. **坐标系**: 使用与Webots仿真环境相同的坐标系
3. **数据质量**: 输入的CSV轨迹数据应该是有效的停车轨迹
4. **目标位置**: 目标停车位应该是可达到的合理位置

## 故障排除

### 常见问题

1. **"没有有效的训练数据"**
   - 检查CSV文件路径是否正确
   - 确认CSV文件包含必要的列
   - 检查数据格式是否正确

2. **"轨迹发散"**
   - 调整目标停车位到更合理的位置
   - 检查起点设置是否正确
   - 增加训练数据的多样性

3. **"模型得分过低"**
   - 增加更多训练数据
   - 检查数据质量，移除异常值
   - 调整模型参数

## 扩展功能

可以通过以下方式扩展系统：

1. **添加更多特征**: 如障碍物距离、道路曲率等
2. **改进模型**: 尝试神经网络或其他算法
3. **多目标优化**: 同时优化时间、燃油消耗等指标
4. **实时学习**: 在仿真过程中持续学习和改进

## 联系方式

如有问题或建议，请联系开发者。
