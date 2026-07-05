import os
import time
import subprocess


def get_gpu_temp():
    try:
        res = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=2
        )
        return int(res.decode().strip())
    except Exception as e:
        print(f"\n读取温度失败: {e}")
        return 999


def set_fan(speed, mode=1):
    find_auth = "ps wwaux | grep -v grep | grep -o ' -auth [^ ]*' | head -n 1 | cut -d ' ' -f 3"
    auth_path = os.popen(find_auth).read().strip()

    if not auth_path:
        auth_path = "/run/lightdm/root/:0"

    x_cmd_base = f'export DISPLAY=:0; export XAUTHORITY={auth_path}; nvidia-settings -t'

    if mode == 1:
        cmd = f'{x_cmd_base} -a "[gpu:0]/GPUFanControlState=1" -a "[fan:0]/GPUTargetFanSpeed={speed}" > /dev/null 2>&1'
    else:
        cmd = f'{x_cmd_base} -a "[gpu:0]/GPUFanControlState=0" > /dev/null 2>&1'

    os.system(cmd)


def apply_gpu_limits():
    """启动时锁定 GPU 频率和功耗上限"""
    print("正在锁定 GPU 频率 (2400 MHz) ...")
    ret1 = subprocess.call(["sudo", "nvidia-smi", "-lgc", "2400,2400"])
    if ret1 != 0:
        print("  ⚠  锁定频率失败，请确认 sudo 权限")

    print("正在设置功耗限制 (230 W) ...")
    ret2 = subprocess.call(["sudo", "nvidia-smi", "-pl", "300"])
    if ret2 != 0:
        print("  ⚠  设置功耗限制失败，请确认 sudo 权限")

    if ret1 == 0 and ret2 == 0:
        print("GPU 频率与功耗限制已生效 ✓")


def reset_gpu_clocks():
    """退出时解锁 GPU 频率"""
    print("\n正在解锁 GPU 频率...")
    ret = subprocess.call(["sudo", "nvidia-smi", "-rgc"])
    if ret == 0:
        print("GPU 频率已恢复默认 ✓")
    else:
        print("  ⚠  解锁频率失败，请手动运行: sudo nvidia-smi -rgc")


# --- 参数设置 ---
TARGET_SPEED = 70
SAFE_TEMP_LIMIT = 75
CHECK_INTERVAL = 5

# 启动时应用 GPU 频率 & 功耗限制
# apply_gpu_limits()

print(f"\n启动监控...")
print(f"设定: 目标转速 {TARGET_SPEED}%, 安全红线 {SAFE_TEMP_LIMIT}°C")

try:
    while True:
        current_temp = get_gpu_temp()

        if current_temp >= SAFE_TEMP_LIMIT:
            print(f"\n[警报] 温度达到 {current_temp}°C，紧急恢复自动温控！")
            set_fan(0, mode=0)
            break
        else:
            set_fan(TARGET_SPEED, mode=1)
            print(f"实时监测 -> 温度: {current_temp}°C | 风扇: {TARGET_SPEED}%", end='\r', flush=True)

        time.sleep(CHECK_INTERVAL)

except KeyboardInterrupt:
    print("\n用户中断，恢复自动温控...")
    set_fan(0, mode=0)
    # reset_gpu_clocks()   # ← 仅用户中断时解锁频率

finally:
    print("监控程序结束。")