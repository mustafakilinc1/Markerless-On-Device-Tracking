#!/bin/bash
#SBATCH --job-name=archive_pkg
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=archive_pkg_%j.log
#SBATCH --error=archive_pkg_%j.err

# Copy a packages/<id>/ tar bundle to durable /projects storage and verify it there.
# /scratch purges files not accessed in 30 days; the tar volumes are the durable
# source a dataset can always be re-extracted from.
# Usage: sbatch cluster/archive_package.sbatch v005

set -euo pipefail

PACKAGE_ID=${1:?usage: sbatch cluster/archive_package.sbatch <package-id>}
PROJECT_ROOT="${SLURM_SUBMIT_DIR:?submit from the repository root}"
SRC="$PROJECT_ROOT/packages/$PACKAGE_ID"
DEST_ROOT="${RKT_ARCHIVE_ROOT:-/projects/<group>/anonuser/RobotKeypointTraining/packages}"
DEST="$DEST_ROOT/$PACKAGE_ID"

[[ -f "$SRC/$PACKAGE_ID.volumes.sha256" ]] || { echo "missing $SRC/$PACKAGE_ID.volumes.sha256" >&2; exit 1; }
mkdir -p "$DEST"

echo "[archive] copying $SRC -> $DEST"
rsync -a --info=progress2 "$SRC/" "$DEST/"

echo "[archive] verifying checksums at destination"
cd "$DEST"
sha256sum -c "$PACKAGE_ID.volumes.sha256"
echo "[archive] OK: $DEST"
