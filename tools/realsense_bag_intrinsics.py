'''FileHeader
: @Author: Royfan
: @Date: 2025/12/21 16:58:28
: @LastEditors: Royfan
: @LastEditTime: 2026/1/13 16:39:52
: @Description: 获取拍摄内参，并保存为 JSON 文件
: @Copyright: Copyright (©)}) 2026 Royfan. All rights reserved.
: @Email: xxx@xxx.com
'''
import pyrealsense2 as rs
import argparse
import glob
import os
import json


def get_intrinsics_and_save(bag_folder, output_json_path):
    # 自动找第一个 bag 文件
    bag_files = sorted(glob.glob(os.path.join(bag_folder, "*.bag")))

    if not bag_files:
        print("未找到 bag 文件")
        return

    bag_file_path = bag_files[0]
    print(f"读取内参参考文件: {bag_file_path}")

    pipeline = rs.pipeline()
    config = rs.config()
    rs.config.enable_device_from_file(config, bag_file_path, repeat_playback=False)

    try:
        profile = pipeline.start(config)
        color_stream = profile.get_stream(rs.stream.color)
        intr = color_stream.as_video_stream_profile().get_intrinsics()
        # 构建字典
        intrinsics_dict = {
            'fx': intr.fx,
            'fy': intr.fy,
            'cx': intr.ppx,
            'cy': intr.ppy,
            'depth_scale': 0.001
        }

        # --- 关键修改：保存为 JSON 文件 ---
        with open(output_json_path, 'w') as f:
            json.dump(intrinsics_dict, f, indent=4)

        print(f"内参已自动保存至: {output_json_path}")
        print(intrinsics_dict)

    finally:
        pipeline.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2: Get Intrinsics")
    parser.add_argument('--input', type=str, required=True, help="BAG 文件夹路径")
    parser.add_argument('--save_to', type=str, required=True, help="保存 json 的路径")

    args = parser.parse_args()
    get_intrinsics_and_save(args.input, args.save_to)