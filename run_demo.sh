#!/bin/bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$PROJECT_DIR"
export MPLCONFIGDIR="$PROJECT_DIR/.cache/matplotlib"
export PYTHONUNBUFFERED=1
if [[ ! -x "$PROJECT_DIR/venv/bin/python" ]]; then
  echo 'Missing venv. See README.md for installation instructions.'; exit 1
fi
case "${1:-app}" in
  app) exec "$PROJECT_DIR/venv/bin/python" -m streamlit run demo_app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false ;;
  webcam) shift; exec "$PROJECT_DIR/venv/bin/python" live_cam_demo.py "$@" ;;
  check) exec "$PROJECT_DIR/venv/bin/python" -m unittest discover -s tests -v ;;
  audit) exec "$PROJECT_DIR/venv/bin/python" dataset_tools.py ;;
  *) echo 'Usage: ./run_demo.sh [app|webcam|check|audit]'; exit 1 ;;
esac
