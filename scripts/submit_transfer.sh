#!/bin/bash
# Usage: submit_transfer.sh <label> <batchfile>
G=~/.venvs/globus/bin/globus
SRC=e0eae0aa-5bca-11ea-9683-0e56c063f437   # Quijote_simulations2
DST=cd46a5fa-e737-11f1-9460-02ffe3faed53   # ryu-ubuntu (local GCP)
$G transfer $SRC $DST --batch "$2" --label "$1" --sync-level size --notify failed
