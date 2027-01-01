#!/bin/sh
# After the 42M run and the teacher measurements: the teacher translates the dialogue data, then the small students train.
#   a9_kd   8.9M, teacher translations + real dialogue + some general text
#   a9_real 8.9M, the same without the teacher's translations (what distillation adds)
#   a18_kd  18M, the same data as a9_kd (what size adds)
cd ~/mt
export LD_LIBRARY_PATH=$HOME/mt/cu12libs/nvidia/cublas/lib:$LD_LIBRARY_PATH     # CTranslate2's GPU build wants cuBLAS 12
P=/opt/ai/venv/bin/python
until [ -f after_teach.done ]; do sleep 60; done
$P kd_gen.py envit5 envi > kd_envi.log 2>&1
$P kd_gen.py envit5 vien > kd_vien.log 2>&1
$P build_student_data.py 8k envit5 > build_8k.log 2>&1
DATA="--data $HOME/mt/student/v8k_envit5 --max_steps 45000 --hours 4 --compile 1"
SMALL="--d 256 --heads 4 --ff 1024 --enc 6 --dec 2"
$P train_student.py --name a9_kd $DATA $SMALL --parts kd_envi:1,kd_vien:1,real_envi:1,real_vien:1,gen_envi:1,gen_vien:1 > a9_kd.log 2>&1
$P train_student.py --name a9_real $DATA $SMALL --parts real_envi:1,real_vien:1,gen_envi:1,gen_vien:1 > a9_real.log 2>&1
$P train_student.py --name a18_kd $DATA --d 384 --heads 6 --ff 1536 --enc 6 --dec 2 --parts kd_envi:1,kd_vien:1,real_envi:1,real_vien:1,gen_envi:1,gen_vien:1 > a18_kd.log 2>&1
echo CHAIN_DONE > after_kd.done
