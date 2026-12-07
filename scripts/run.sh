#!/bin/bash
# Temporary red-team job (restored from git at the end of the audit).
set -uo pipefail
cd /home/user
bash redteam/common/run_all.sh
