#!/bin/bash
cd -- "$(dirname -- "$0")"
clear
echo "Starting Expression in Motion..."
echo "Keep this Terminal window open while using the demo."
echo "Open http://127.0.0.1:8501 if the browser does not open automatically."
echo
./run_demo.sh app
STATUS=$?
echo
echo "The demo stopped with status $STATUS. Press Return to close this window."
read -r
