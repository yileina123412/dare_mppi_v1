import zarr
import numpy as np

# 打开转换后的 zarr
z = zarr.open('dataset/ground_truth_map_H32_L64_train_200/train_ready.zarr', mode='r')

# 1. 打印整体结构树
print(z.tree())

# 2. 检查关键字段的形状和数据类型
print("img shape & type:", z['data/img'].shape, z['data/img'].dtype)
print("state shape:", z['data/state'].shape)
print("action shape:", z['data/action'].shape)
print("episode_ends shape:", z['meta/episode_ends'].shape)