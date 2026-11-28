#!/bin/zsh
cd -- "${0:A:h}/.." || exit 1
if [[ -n "$CHIMERA_PYTHON" ]]; then
 "$CHIMERA_PYTHON" tools/launch_demo.py --open
elif [[ -x .venv/bin/python ]]; then
 .venv/bin/python tools/launch_demo.py --open
else
 python3 tools/launch_demo.py --open
fi
result=$?
if [[ $result -ne 0 ]]; then
 read '?Demo could not start. Read the message above; press Enter to close.'
fi
exit $result
