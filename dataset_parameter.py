## Dataset Options
DATASET_METHOD = 'ground_truth'  # 'tare', 'ground_truth', 'ground_truth_no_replan'
DATA_TYPE = 'map'  # 'map', 'node'
USE_TEST_DATASET = False  # False for train dataset, True for test dataset
USE_DELTA_POSITION = True # False for absolute position, True for delta position
TEST_N_AGENTS = 1 # SINGLE AGENT keep it 1

## Environment Runner Options
USE_GPU = False  # do you want to use GPUS?
NUM_GPU = 0  # the number of GPUs
NUM_META_AGENT = 24  # the number of processes

NUM_EPISODES = 200 # number of episodes
NUM_RUN = 1
SAVE_GIFS = True  # do you want to save GIFs

## Name and Path
DESCRIPTION = ''

# ------------------------------
# Local navigation dataset knobs
# ------------------------------
# 扩散模型预测的未来轨迹步数
HORIZON = 32
# 局部占据栅格地图的大小 (LOCAL_MAP_SIZE x LOCAL_MAP_SIZE)
LOCAL_MAP_SIZE = 64

# ------------------------------
# A* planning knobs (dataset generation)
# ------------------------------
# 对障碍进行膨胀的半径（单位：cell）。>0 会让路径更远离墙面。
# 注意：只影响规划用地图，不改变保存到数据集里的 local_map（图像不变）。
ASTAR_OBSTACLE_INFLATION_RADIUS = 5

# 起点/终点周围撤销“额外膨胀”的半径（单位：cell）。
# 该区域内的规划地图会恢复为原始 occ_map（保留真实障碍，只去掉膨胀带来的新增障碍）。
ASTAR_START_GOAL_CLEAR_RADIUS = 3

# 为避免膨胀后频繁无路可走，最多尝试采样起终点次数
ASTAR_MAX_SAMPLE_TRIES = 80

dataset_path = (
	f'dataset/{DATASET_METHOD}_{DATA_TYPE}_H{HORIZON}_L{LOCAL_MAP_SIZE}_'
	f'{"test" if USE_TEST_DATASET else "train"}_{NUM_EPISODES}'
	f'{"_" + DESCRIPTION if DESCRIPTION else ""}'
)
gifs_path = f'{dataset_path}/gifs'