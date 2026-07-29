# -*- coding:utf-8 -*-
"""
writter:wwr
date:2024.12.10
"""
# # 定义输入文件和输出文件路径
# input_file = "E:/test/vox/voxconverse-master/syst.scp"  # 替换为你的输入文件路径
# output_file = "E:/test/vox/voxconverse-master/output.scp"  # 替换为你的输出文件路径
#
# # 打开输入文件并处理内容
# with open(input_file, "r") as infile, open(output_file, "w") as outfile:
#     for line in infile:
#         # 拆分行内容为列，保留前两列
#         columns = line.strip().split()
#         if len(columns) >= 2:
#             # 将前两列写入输出文件
#             outfile.write(f"{columns[0]} {columns[1]}\n")
#
# print(f"处理完成！结果已保存到 {output_file}")


# from collections import defaultdict
#
# # 定义输入文件和输出文件路径
# input_file = "E:/test/vox/voxconverse-master/syst.scp"  # 替换为你的输入文件路径
# output_file = "E:/test/vox/voxconverse-master/spk2utt.scp"  # 替换为你的输出文件路径
#
# # 创建一个字典来存储第二列相同的第一列数据
# grouped_data = defaultdict(list)
#
# # 读取文件并将数据根据第二列进行分组
# with open(input_file, "r") as infile:
#     for line in infile:
#         columns = line.strip().split()  # 分割每行的列
#         if len(columns) >= 2:
#             # 调换第一列和第二列位置，按照第二列作为键，第一列作为值进行分组
#             grouped_data[columns[1]].append(columns[0])
#
# # 将结果写入输出文件
# with open(output_file, "w") as outfile:
#     for key, values in grouped_data.items():
#         # 将每组的第一列内容按空格拼接在一起，并将第二列（原本的第二列）放在最前面
#         outfile.write(f"{key} {' '.join(values)}\n")
#
# print(f"处理完成！结果已保存到 {output_file}")

from pydub.utils import mediainfo

# 定义输入和输出文件路径
input_scp_file = "E:/test/vox/voxconverse-master/wav.scp"  # 你的 wav.scp 文件路径
output_file = "E:/test/vox/voxconverse-master/reco2dur"  # 输出文件路径

# 打开输入文件读取音频路径和标签
with open(input_scp_file, "r") as infile, open(output_file, "w") as outfile:
    for line in infile:
        parts = line.strip().split()
        if len(parts) != 2:
            continue

        label, wav_path = parts  # 分别获取标签和音频文件路径

        # 使用 pydub 读取音频文件并计算时长
        try:
            audio_info = mediainfo(wav_path)
            duration = float(audio_info['duration'])  # 获取音频的时长（秒）
            outfile.write(f"{label} {duration:.3f}\n")  # 按格式写入输出文件
        except Exception as e:
            print(f"Error processing {wav_path}: {e}")
            outfile.write(f"{label} 0.000\n")  # 如果出现错误，时长为 0
        print(f"Processed {label}: {duration:.3f} seconds")

print(f"完成！时长已保存到 {output_file}")