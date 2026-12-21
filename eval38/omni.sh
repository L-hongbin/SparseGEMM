#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FONTCONFIG_FILE=/tmp/odbin38/fonts.conf PATH=/tmp/odbin38:/tmp/ve38/bin:$PATH
m=$1
output=$PWD
cd /tmp/od1538
if [ "$m" = smoke ];then
 python - <<'PY'
from metrics.cdm_metric import CDM
print(CDM().evaluate('x^2+y^2=z^2','x^2+y^2=z^2','check'))
PY
 exit
fi
sed -e 's/- CDM_plain /- CDM /' -e 's|./demo_data/omnidocbench_demo/OmniDocBench_demo.json|/tmp/q38/od15.json|' -e "s|./demo_data/end2end|/tmp/q38/md/$m|" configs/end2end.yaml > "/tmp/$m.yaml"
runner=pdf_validation.py
if [[ $m == *_xhigh_extra ]]; then
  runner="$output/omni_html.py"
fi
python "$runner" -c "/tmp/$m.yaml"
cp result/"${m}_quick_match_metric_result.json" "$output/$m.metrics.json"
