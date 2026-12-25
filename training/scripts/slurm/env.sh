# Interactive shell setup for THIS code folder:  source scripts/slurm/env.sh
# (site.env = your cluster values; package.env = which study this folder runs; then the Python env)
_gda_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_gda_here/site.env" && source "$_gda_here/package.env" && source "$GDA_VENV/bin/activate" \
  && echo "gda: study $GDA_STUDY, code $GDA_REPO"
unset _gda_here
