from pathlib import Path
p = Path("data") / "2026" / "report.csv"   # 相对路径
cwd = Path.cwd()                           # 当前工作目录
home = Path.home()                         # 用户主目录（替代 os.path.expanduser("~")）
script_path = Path(__file__).resolve()
script_dir = script_path.parent  # 当前脚本所在目录

print(cwd, home, script_dir, p)

print(Path(__file__).resolve())