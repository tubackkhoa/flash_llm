#!/bin/sh
# Replaces after_kd.sh from the point it had reached: only the 8.9M student with distillation is trained (a9_kd).
# The run without the teacher (a9_real) and the 18M student (a18_kd) are dropped.
cd ~/mt
export LD_LIBRARY_PATH=$HOME/mt/cu12libs/nvidia/cublas/lib:$LD_LIBRARY_PATH     # CTranslate2 on the GPU wants cuBLAS 12
P=/opt/ai/venv/bin/python
while kill -0 82196 2>/dev/null; do sleep 20; done                               # the en-vi teacher pass that is already running
$P kd_gen.py envit5 envi > kd_envi2.log 2>&1                                     # resumable: finishes at once if that pass was complete
$P kd_gen.py envit5 vien > kd_vien.log 2>&1
$P build_student_data.py 8k envit5 > build_8k.log 2>&1
$P train_student.py --name a9_kd --data $HOME/mt/student/v8k_envit5 --max_steps 45000 --hours 4 --compile 1 --d 256 --heads 4 --ff 1024 --enc 6 --dec 2 --parts kd_envi:1,kd_vien:1,real_envi:1,real_vien:1,gen_envi:1,gen_vien:1 > a9_kd.log 2>&1
echo CHAIN_DONE > after_kd.done
