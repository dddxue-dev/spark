#!/usr/bin/env bash
# 一键运行：下载数据 → 预处理 → 统计 → 模型 → 图表
#
#   bash run_all.sh              全流程
#   bash run_all.sh 1 2 3        只跑指定步骤（0=下载 1=预处理 2=统计 3=模型 3b=网格搜索 4=流 5=图表）
#   SKIP_DOWNLOAD=1 bash run_all.sh   数据已手动下载时跳过
set -euo pipefail

cd "$(dirname "$0")"

# ---------- 选 Python 解释器 ----------
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x ".tools/py311/tools/python.exe" ]; then
  PY=".tools/py311/tools/python.exe"      # 项目内置便携 Python（3.13 不兼容 PySpark 3.5 时用）
elif [ -x ".venv/Scripts/python.exe" ]; then
  PY=".venv/Scripts/python.exe"
elif [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="python"
fi
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

echo "Python: $PY  ($($PY -V 2>&1))"

STEPS=("$@")
if [ ${#STEPS[@]} -eq 0 ]; then
  STEPS=(0 1 2 3 3b 5)
fi

want() {
  for s in "${STEPS[@]}"; do [ "$s" = "$1" ] && return 0; done
  return 1
}

T0=$(date +%s)
run() {
  local name="$1"; shift
  echo ""
  echo "############################################################"
  echo "#  $name"
  echo "############################################################"
  local t=$(date +%s)
  "$@"
  echo "--> $name 完成，耗时 $(( $(date +%s) - t ))s"
}

if want 0 && [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
  run "步骤 0  下载 MovieLens" "$PY" src/00_download.py
fi
want 0 && run "环境自检" "$PY" src/00_check_env.py || true
want 1 && run "步骤 1  数据预处理" "$PY" src/01_preprocess.py
want 2 && run "步骤 2  离线多维统计" "$PY" src/02_batch_stats.py
want 3 && run "步骤 3  ALS 推荐模型" "$PY" src/03_recommend_als.py
want 3b && run "步骤 3b 超参网格搜索" "$PY" src/03_grid_search.py
want 4 && run "步骤 4  实时流（需另开终端跑 producer）" "$PY" src/04_stream_job.py --query-seconds 120
want 5 && run "步骤 5  生成图表" "$PY" src/05_visualize.py

echo ""
echo "============================================================"
echo "  全部完成，总耗时 $(( $(date +%s) - T0 ))s"
echo "  统计结果：output/stat/   模型：output/model/   图表：output/figures/"
echo "  单用户推荐：$PY src/infer.py --user 1 --explain"
echo "============================================================"
