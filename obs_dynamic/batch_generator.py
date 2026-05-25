#!/usr/bin/env python3
import argparse
import os
import subprocess
import time
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="DARE 专家训练数据批量一键生成脚本 (带20s强行超时)"
    )
    parser.add_argument("start_id", type=int, help="起始地图编号 (例如 6)")
    parser.add_argument("end_id", type=int, help="结束地图编号 (例如 100)")
    parser.add_argument(
        "--timeout", type=float, default=20.0, help="规划器最大容忍时间(秒)"
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default="obs_dynamic_maps_test/expert_data",
        help="报告保存路径",
    )
    args = parser.parse_args()

    # 确保报告目录存在
    os.makedirs(args.report_dir, exist_ok=True)
    report_path = os.path.join(args.report_dir, "generation_report.csv")

    # 如果已有报表，读取以便追加或恢复；没有则新建
    if os.path.exists(report_path):
        print(f"📈 发现已有统计表，将在原表基础上追加/更新: {report_path}")
        df_report = pd.read_csv(report_path, index_col="Map_ID")
    else:
        df_report = pd.DataFrame(
            columns=[
                "Env_Generation",
                "Planner_Status",
                "Planner_Time_Cost(s)",
                "Error_Log",
            ]
        )
        df_report.index.name = "Map_ID"

    print("=" * 60)
    print(f"🚀 开始批量生产专家数据! 范围: Map {args.start_id} -> {args.end_id}")
    print(f"⏱️  规划器单张地图最大超时硬限制: {args.timeout} 秒")
    print("=" * 60)

    # 遍历指定的数字范围
    for map_id in range(args.start_id, args.end_id + 1):
        print(f"\n🎬 [Map {map_id}] 正在处理...")

        # --------------------------------------------------
        # 步骤 1: 生成动态障碍物环境 (带 --no-gui 静默运行)
        # --------------------------------------------------
        env_cmd = [
            "python3",
            "obs_dynamic/dynamic_env_generator.py",
            str(map_id),
            "--no-gui",
        ]
        try:
            # 环境生成一般极快且稳定，不需要设置太短超时
            res_env = subprocess.run(
                env_cmd, capture_output=True, text=True, timeout=30
            )
            if res_env.returncode == 0:
                env_status = "SUCCESS"
                print(f"  └─ 🌍 环境生成: SUCCESS")
            else:
                env_status = "FAILED"
                print(f"  └─ ❌ 环境生成: FAILED (返回值非0)")
        except subprocess.TimeoutExpired:
            env_status = "TIMEOUT"
            print(f"  └─ ❌ 环境生成: TIMEOUT")
        except Exception as e:
            env_status = f"ERROR: {type(e).__name__}"
            print(f"  └─ ❌ 环境生成出局异常: {e}")

        # 如果环境生成失败，规划必然无法进行，直接跳过当前ID
        if env_status != "SUCCESS":
            df_report.loc[map_id] = [env_status, "SKIPPED", 0.0, "Env failed"]
            df_report.to_csv(report_path)  # 实时保存表格
            continue

        # --------------------------------------------------
        # 步骤 2: 空间时空规划器 (带 20s 严格超时硬拦截)
        # --------------------------------------------------
        planner_cmd = [
            "python3",
            "obs_dynamic/space_time_expert_planner.py",
            str(map_id),
        ]

        # 提示：由于原脚本中末尾有 plt.show()，我们通过设置环境变量让 matplotlib 不弹出 GUI 窗口
        current_env = os.environ.copy()
        current_env["MPLBACKEND"] = (
            "Agg"  # 强制 Matplotlib 走非交互后端，不画图、不弹窗
        )

        t_start = time.time()
        try:
            res_plan = subprocess.run(
                planner_cmd,
                capture_output=True,
                text=True,
                env=current_env,
                timeout=args.timeout,  # 核心逻辑：超过 20s 强行终止子进程并抛出异常
            )
            t_cost = time.time() - t_start

            if res_plan.returncode == 0:
                plan_status = "SUCCESS"
                err_log = "None"
                print(f"  └─ 🧭 路径规划: SUCCESS (耗时: {t_cost:.3f} s)")
            else:
                plan_status = "FAILED"
                # 从标准错误中提取最后一行报错信息
                err_log = (
                    res_plan.stderr.strip().split("\n")[-1]
                    if res_plan.stderr
                    else "Unknown Exit Code"
                )
                print(f"  └─ ❌ 路径规划: FAILED! 原因: {err_log}")

        except subprocess.TimeoutExpired as e:
            t_cost = time.time() - t_start
            plan_status = "TIMEOUT"
            err_log = f"Exceeded limit of {args.timeout}s"
            print(f"  └─ ⏱️  路径规划: TIMEOUT! 已强行终断 (耗时: {t_cost:.3f} s)")

        except Exception as e:
            t_cost = time.time() - t_start
            plan_status = "ERROR"
            err_log = type(e).__name__
            print(f"  └─ ❌ 路径规划发生未知错误: {e}")

        # --------------------------------------------------
        # 实时写入/更新表格，防止程序意外中断导致数据丢失
        # --------------------------------------------------
        df_report.loc[map_id] = [
            env_status,
            plan_status,
            round(t_cost, 3),
            err_log,
        ]
        df_report.to_csv(report_path)

    print("\n" + "=" * 60)
    print(f"🎉 批量任务运行完毕！")
    print(f"📊 最终统计报表已实时保存至: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
