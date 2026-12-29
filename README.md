# 竹山吊运仿真

本仓库用于在 Windows 独立运行和改进竹山吊运驾驶舱。main 保留 16 号机 V2.6 的原版首页，增加本地环境适配。dev 用于界面开发。服务只监听本机 127.0.0.1 的 18795 端口，运行时无需连服务器。

## 启动

在已经配置好的本机目录运行「启动吊运仿真.cmd」，等待服务启动后打开 http://127.0.0.1:18795/ 。如已有服务运行，直接打开地址。在另一终端运行以下命令验证健康接口、场景数量和两个山场的连续物理帧。

    .venv\Scripts\python.exe -X utf8 smoke.py

## 新环境恢复

使用 Python 3.10 的独立虚拟环境。将授权的本地数据包 pilot.tgz 和 support.tgz 放入 local 文件夹。数据包只在本机保存，GitHub 不包含地形影像、遥测、权重和原始快照。

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -X utf8 prepare_assets.py
    .venv\Scripts\python.exe -X utf8 launch.py

prepare_assets.py 校验数据包摘要并还原运行资产。移动工作目录后重新运行此脚本，以更新本地场景路径。MuJoCo 使用内存文件系统读取网格，支持中文目录。服务按服务器版的物理与控制逻辑运行。机型和地形数据用于仿真研究，不能用于实机操作决策。

## 范围

已配置驾驶舱的 20 个标准山场和 4 个区域场景。V2.7 和 V2.7 opt 的代码单独保留，默认服务不使用它们。选址、离线规划包、区域分析、训练工具及历史实验可能依赖其他数据和 Linux 环境，未全部移植。local 中的项目归档与运行资产分开保存，归档下载中产生的 .part 文件不属于可使用的完整备份。
