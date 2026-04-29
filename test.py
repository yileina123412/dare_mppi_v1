import zarr
import matplotlib.pyplot as plt
import numpy as np
import random
import os

# 1. 替换为你实际生成的数据集路径！
# 例如: dataset_path = 'dataset/ground_truth_map_H32_L64_train_4000/data.zarr'
dataset_path = '/home/furina/code_learnning/DARE/dataset/ground_truth_map_H32_L64_train_10/data.zarr' 

if not os.path.exists(dataset_path):
    print(f"找不到数据集: {dataset_path}，请检查路径是否正确！")
    exit()

# 2. 读取 Zarr 数据
z = zarr.open(dataset_path, mode='r')
maps = z['data/local_map']
goals = z['data/local_goal']
actions = z['data/action']

total_samples = maps.shape[0]
print("="*40)
print(f"🎉 验货成功！你的数据集里总共有 {total_samples} 条独立数据！")
print(f"📦 局部地图 Shape: {maps.shape}  (应为 [N, 1, 64, 64])")
print(f"🎯 局部目标 Shape: {goals.shape}  (应为 [N, 2])")
print(f"🚗 未来轨迹 Shape: {actions.shape}  (应为 [N, 32, 2])")
print("="*40)

# 3. 随机抽取 3 个样本画图看看
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
for i in range(3):
    idx = random.randint(0, total_samples - 1)
    
    # 提取单条数据
    img = maps[idx][0]  # 去掉 channel 维度，变成 64x64
    goal = goals[idx]
    traj = actions[idx]
    
    # 画局部地图底图
    axs[i].imshow(img, cmap='gray', origin='upper')
    
    # 💥 核心逻辑：因为机器人永远在 64x64 图像的正中心 (32, 32)
    # 而轨迹 action 和目标 goal 是“相对坐标”，所以要在图上画出来，必须加上中心点偏移量！
    center_x, center_y = 32, 32 
    
    # 转换轨迹坐标
    traj_x_plot = traj[:, 0] + center_x
    traj_y_plot = traj[:, 1] + center_y
    
    # 转换目标坐标
    goal_x_plot = goal[0] + center_x
    goal_y_plot = goal[1] + center_y
    
    # 画轨迹 (蓝色线)
    axs[i].plot(traj_x_plot, traj_y_plot, 'b.-', linewidth=2, label='32-Step Action')
    # 画起点 (绿色原点，即中心)
    axs[i].plot(center_x, center_y, 'go', markersize=8, label='Robot (Center)')
    # 画目标点 (红色X)
    axs[i].plot(goal_x_plot, goal_y_plot, 'rx', markersize=10, markeredgewidth=3, label='Local Goal')
    
    axs[i].set_title(f"Sample #{idx}")
    axs[i].legend()

plt.tight_layout()
# 保存图片供你查看
plt.savefig("zarr_validation_plot.png")
print("✅ 已生成可视化图片 'zarr_validation_plot.png'，快去看看吧！")