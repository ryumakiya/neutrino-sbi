#!/bin/bash
# Usage: make_globus_batch.sh <set> <first> <last>  -> batch lines for globus transfer --batch
# Transfers z=0 FoF halo catalogs (groups_004) from Quijote to /mnt/d_drive/quijote_data
set=$1; a=$2; b=$3
for i in $(seq $a $b); do
  echo "--recursive /Halos/FoF/$set/$i/groups_004/ /mnt/d_drive/quijote_data/Halos/FoF/$set/$i/groups_004/"
done
